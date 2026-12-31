"""Optional CPU-only launch with a sampled NVIDIA process audit.

Use on a workstation with nvidia-smi and psutil already available. This checks
our own process tree and never stops a user process or changes driver settings.
The per-render CPU checks also apply without this launcher.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from stages import environment, save

HIDDEN=getattr(subprocess,"CREATE_NO_WINDOW",0)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def query(smi):
    output=subprocess.run([smi,"--query-compute-apps=pid","--format=csv,noheader,nounits"],
                          capture_output=True,text=True,check=True,timeout=10,creationflags=HIDDEN)
    return {int(s) for s in output.stdout.splitlines() if s.strip().isdigit()}


def wrapped_args(argv):
    command=list(argv)
    if command[:1]==["--"]:
        command.pop(0)
    if not command or command[0] not in ("build","inspect"):
        raise ValueError("Use build or inspect after --")
    if any(k=="--device" or k.startswith("--device=") for k in command):
        raise ValueError("This launcher always adds --device cpu. Omit --device from the wrapped command.")
    return [sys.executable,"-B","-u",str(Path(__file__).with_name("photo3d.py")),*command,"--device","cpu"]


def monitor(command,record):
    import psutil
    exe=shutil.which("nvidia-smi")
    if not exe:
        raise RuntimeError("NVIDIA process list unavailable. The monitored job has not started.")
    query(exe)
    data=dict(start=now(),polls=0,matches=[],observed={},
              scope="Sampled NVIDIA compute PIDs for this job only. Not a continuous record of GPU activity.")
    with record.open("x",encoding="utf8") as f:
        json.dump(data,f)
    proc=psutil.Popen(command,env=environment("cpu",3),stdin=subprocess.DEVNULL,
                      stdout=sys.stdout,stderr=sys.stderr,creationflags=HIDDEN)
    def stop():
        if proc.poll() is not None:
            return
        try:
            spawned=proc.children(recursive=True)
        except psutil.NoSuchProcess:
            return
        for child in [*reversed(spawned),proc]:
            try:
                if child.is_running():
                    child.terminate()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(spawned,timeout=5)
    try:
        while proc.poll() is None:
            tasks=[proc,*proc.children(recursive=True)]
            active=query(exe)
            data["polls"]+=1
            for task in tasks:
                try:
                    key=str(task.pid)
                    if key not in data["observed"]:
                        stage=next((Path(x).name for x in task.cmdline() if x.endswith(".py")),"other")
                        data["observed"][key]=dict(executable=task.name(),start=now(),stage=stage,checks=0)
                    data["observed"][key]["checks"]+=1
                    if task.pid in active and task.is_running():
                        data["matches"].append(dict(pid=task.pid,executable=task.name(),at=now()))
                except psutil.NoSuchProcess:
                    continue
            if data["matches"]:
                stop()
                break
            if data["polls"]%5==1:
                save(record,data)
            try:
                proc.wait(timeout=.82)
            except psutil.TimeoutExpired:
                pass
    except psutil.NoSuchProcess:
        if proc.poll() is None:
            stop()
            raise
    except BaseException as exc:
        data["interrupted"]=type(exc).__name__
        stop()
        raise
    finally:
        data.update(end=now(),returncode=proc.wait())
        save(record,data)
    if data["matches"]:
        raise RuntimeError("A job process appeared in the NVIDIA compute list and the job was stopped.")
    return data["returncode"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",required=True,type=Path)
    parser.add_argument("command",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    sys.exit(monitor(wrapped_args(args.command),args.record))

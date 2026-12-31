"""Replay the bundled survey with the packaged skill and existing local tools, offline on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def checked(base, name):
    path = (base / name).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(base):
        raise ValueError("Input file outside the case folder")
    return path


def inputs(base, manifest):
    expected = read(manifest)
    if not isinstance(expected, dict) or "capture-list.json" not in expected:
        raise ValueError("Missing case inventory")
    for name, digest in expected.items():
        f = checked(base, name)
        with f.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed case input: " + name)
    print(f"Verified {len(expected)} files", flush=True)
    return read(base / "capture-list.json")


def cpu_environment():
    return dict(os.environ, PHOTO3D_CPU_ONLY="1", OIDN_DEFAULT_DEVICE="CPU",
                CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
                OPENCV_OPENCL_RUNTIME="disabled", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="3",
                PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")


def commands(base, out, data):
    scripts = base / "photo-to-realistic-3d/scripts"
    def command(name, *args):
        return [sys.executable, "-B", "-u", str(checked(base, str(scripts / name))), *map(str, args)]
    files = [data["reference"], *data["fit"], *data["holdout"]]
    if not data["holdout"] or len(files) != len(set(files)):
        raise ValueError("Use disjoint fit and verification photographs")
    for f in files:
        if Path(f).name != f or f.startswith("-"):
            raise ValueError("Expected a photo filename")
        checked(base, "photos/" + f)
    cap = out / "capture"
    photo = cap / "input.png"
    masks = data["mask_binding"].copy()
    main = checked(base, masks.pop("input.png"))
    boxes = checked(base, masks.pop("boxes"))
    remaining = {f"view-{i:02d}.png": f"shot-{i:02d}" for i in range(1, len(data["fit"]) + 1)}
    combined = ["combine", "--photo", photo, "--capture", cap / "survey.json", "--masks", main]
    for k, f in masks.items():
        if k not in remaining:
            raise ValueError("A mask is attached to an unknown or held-out photograph")
        combined.extend(["--fit-masks", remaining[k], checked(base, f)])
    survey=cap/"grouped.json"
    extra=[]
    if "revisits" in data:
        manifest=checked(base,data["revisits"])
        groups=read(manifest)["sets"]
        triples=[g["names"] if isinstance(g,dict) else g for g in groups]
        if not 1<=len(triples)<=12 or any(len(g)!=3 for g in triples):
            raise ValueError("Expected groups of three original photographs")
        additional=[name for group in triples for name in group]
        if len(set(files+additional))!=len(files)+len(additional):
            raise ValueError("A revisit must be distinct from every fit, holdout and prior revisit")
        for name in additional:
            if Path(name).name!=name or name.startswith("-"):
                raise ValueError("Unexpected revisit path")
            checked(base,manifest.parent/name)
        resolution=data.get("revisit_side",2048)
        if type(resolution) is not int or not 1200<=resolution<=3072:
            raise ValueError("Unsupported revisit resolution")
        survey=cap/"enriched.json"
        extra.append(("revisits",command("capture_revisits.py","--capture",cap/"capture.json",
            "--survey",cap/"grouped.json","--directory",manifest.parent,"--manifest",manifest,
            "--cameras",base/"cameras.txt","--images",base/"images.txt","--side",resolution,"--out",survey)))
    return [
        ("calibration", command("calibrated.py", "--directory", base / "photos",
          "--cameras", base / "cameras.txt", "--images", base / "images.txt",
          "--reference", data["reference"], "--fit", *data["fit"], "--holdout", *data["holdout"],
          "--provenance", "photo", "--max-side", 1536, "--out", cap)),
        ("combine", command("photo3d.py", *combined, "--out", cap / "combined.json")),
        ("grouping", command("roof_groups.py", "--photo", photo, "--survey", cap / "combined.json",
                            "--out", cap / "grouped.json")),
        *extra,
        ("doctor", command("photo3d.py", "doctor", "--photo", photo)),
        ("build", command("cpu_run.py", "--record", out / "cpu-audit.json", "--", "build",
                          "--photo", photo, "--survey", survey, "--observations", boxes,
                          "--pbr", base / "materials", "--expect", "cars", "trees",
                          "--quality", "multiview", "--stereo-detail", "required",
                          "--threads", 3, "--width", 960, "--samples", 6, "--max-repairs", 2,
                          "--out", out / "run")),
        ("check", command("photo3d.py", "check", "--run", out / "run")),
    ]


def main():
    root = Path(__file__).resolve().parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", type=Path, default=root / "case")
    cli.add_argument("--manifest", type=Path, default=root / "case-files.json")
    cli.add_argument("--out", type=Path, default=root / "result")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", help="Check inputs and print commands without building")
    group.add_argument("--prepare-only", action="store_true", help="Stop after calibration, masks, grouping and doctor")
    args = cli.parse_args()
    base = args.case.resolve(strict=True)
    out = args.out.resolve()
    data = inputs(base, args.manifest)
    plan = commands(base, out, data)
    if args.verify_only:
        for stage, cmd in plan:
            print(stage, subprocess.list2cmdline(cmd))
        return
    if out.is_relative_to(base):
        raise ValueError("Keep reconstruction output separate from the blind case")
    out.mkdir(parents=True, exist_ok=False)
    (out / "commands.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    for stage, command in plan:
        if stage == "build" and args.prepare_only:
            print("Inputs prepared; no model was built.")
            return
        dest = out / ("check-output.json" if stage == "check" else stage + ".log")
        print(stage, dest, flush=True)
        with dest.open("xb") as log, (out / (stage + ".stderr.log")).open("xb") as err:
            result = subprocess.run(command, env=cpu_environment(), cwd=base,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=err)
        if result.returncode:
            raise SystemExit(f"{stage} failed ({result.returncode}); see {dest} and stderr log")
    audit = read(out / "cpu-audit.json")
    job = read(out / "run/run.json")
    report = read(out / "check-output.json")
    if (audit["matches"] or audit["returncode"] != 0 or audit["polls"] < 1 or
            report.get("status") != "pass" or job.get("status") != "pass" or not job["selected"]):
        raise SystemExit("Inspect the recorded errors. No verified result.")
    print("Automatic checks passed; visual review remains open.")
    print(out / "run" / job["selected"] / "index.html")


if __name__ == "__main__":
    main()

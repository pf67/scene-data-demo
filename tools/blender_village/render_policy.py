"""Apply one explicit CPU policy to every Blender render in the photo pipeline."""
from __future__ import annotations

import json
import os


def cpu_only():
    return os.environ.get("PHOTO3D_CPU_ONLY")=="1"


def configure_cpu(scene,samples,*,denoise=True):
    render=scene.render
    render.engine="CYCLES"
    cycles=scene.cycles
    cycles.device="CPU"
    cycles.samples=int(samples)
    cycles.seed=7
    cycles.use_animated_seed=False
    cycles.use_adaptive_sampling=False
    cycles.use_denoising=denoise
    cycles.denoiser="OPENIMAGEDENOISE"
    for key in ("denoising_use_gpu","preview_denoising_use_gpu"):
        if hasattr(cycles,key):
            setattr(cycles,key,False)
    cycles.max_bounces=5
    cycles.transparent_max_bounces=12
    render.threads_mode="FIXED"
    render.threads=min(64,max(1,int(os.environ.get("PHOTO3D_CPU_THREADS",
                                        os.environ.get("OMP_NUM_THREADS","3")))))
    render.use_persistent_data=True
    render.use_compositing=False
    render.use_sequencer=False
    if hasattr(render,"compositor_device"):
        render.compositor_device="CPU"
    return require_cpu(scene)


def require_cpu(scene):
    """Stop before rendering on the wrong backend, even after loading another .blend."""
    r=scene.render
    c=scene.cycles
    if (r.engine!="CYCLES" or c.device!="CPU" or r.use_compositing or r.use_sequencer or
            getattr(c,"denoising_use_gpu",False) or getattr(c,"preview_denoising_use_gpu",False) or
            (c.use_denoising and c.denoiser!="OPENIMAGEDENOISE")):
        raise RuntimeError("CPU render policy failed before frame submission")
    return dict(engine=r.engine,device=c.device,denoise=c.denoiser if c.use_denoising else "OFF",
                gpu_denoising=False,compositing=False,threads=r.threads,samples=c.samples)


def still(scene,stage,*,strict=False):
    import bpy
    record=None
    if cpu_only() or strict:
        record=require_cpu(scene)
        print("PHOTO3D_CPU",json.dumps(dict(stage=stage,pid=os.getpid(),**record)),flush=True)
    bpy.ops.render.render(write_still=True)
    return record

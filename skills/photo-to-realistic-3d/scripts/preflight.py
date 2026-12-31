"""Find an installed standalone kit or this project's runtime without touching credentials."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SKILL = Path(__file__).resolve().parents[1]
REQUIRED = ("numpy", "PIL", "cv2", "shapely", "requests", "torch", "transformers",
            "depth_anything_3", "huggingface_hub", "scipy")
MODEL = "depth-anything/DA3-LARGE-1.1"


def runtime():
    for root in (SKILL / "runtime", SKILL.parent.parent):
        if (root / "tools/blender_village/reconstruct_from_photo.py").is_file():
            return root
    raise FileNotFoundError("Use the portable skill ZIP, or keep skills/photo-to-realistic-3d inside the source checkout")


def engine():
    root = runtime()
    sys.path.insert(0, str(root / "tools/blender_bridge"))
    from bridge_client import find_blender_binary
    return find_blender_binary().resolve()


def gpu_free():
    if (os.getenv("PHOTO3D_CPU_ONLY")=="1" or os.getenv("CUDA_VISIBLE_DEVICES") in ("", "-1")
            or not shutil.which("nvidia-smi")):
        return 0
    try:
        result = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                          "--format=csv,noheader,nounits"], timeout=5, text=True)
        return int(result.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0


def diagnose(photo=None, detector=None, pbr=None):
    problems = []
    result = dict(python=sys.version.split()[0], problems=problems, skill=str(SKILL),
                  gpu_free_mib=gpu_free(), modules_missing=[m for m in REQUIRED if not importlib.util.find_spec(m)])
    if sys.version_info < (3, 10):
        problems.append("Python >= 3.10 required")
    if result["modules_missing"]:
        problems.append("Missing Python packages. See references/environment.md")
    if not result["modules_missing"]:
        import shapely
        from importlib.metadata import version
        if not hasattr(shapely, "STRtree") or shapely.geos_version < (3, 10, 0):
            problems.append("Photo3D requires Shapely 2 and GEOS >= 3.10")
        if tuple(int(s) for s in version("scipy").split(".")[:2]) < (1, 9):
            problems.append("Photo3D needs scipy.optimize.milp (SciPy >= 1.9)")
    if (SKILL / "runtime").is_dir():
        from photo3d_geometry import sha
        archive_manifest = SKILL / "manifest.json"
        try:
            digests = json.loads(archive_manifest.read_text("utf-8"))
            if not isinstance(digests, dict) or not {"SKILL.md", "scripts/photo3d.py"} <= set(digests):
                raise ValueError("Invalid portable kit manifest")
            result["package_sha256"] = sha(archive_manifest)
            result["package_files"] = len(digests)
            for rel, digest in digests.items():
                source = (SKILL / rel).resolve()
                if not source.is_relative_to(SKILL) or not source.is_file() or sha(source) != digest:
                    problems.append(f"Missing or modified kit file: {rel}")
        except (OSError, ValueError, TypeError) as exc:
            problems.append(f"Portable kit manifest could not be verified: {exc}")
    try:
        result["runtime"] = str(runtime())
        exe = engine()
        result["blender"] = str(exe)
        version = subprocess.check_output([str(exe), "--version"], text=True, errors="replace", timeout=20)
        result["blender_version"] = version.splitlines()[0]
        if not version.startswith("Blender 4.5"):
            result["version_note"] = "This workflow was validated with Blender 4.5 LTS"
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        problems.append(str(exc))
    if "huggingface_hub" not in result["modules_missing"]:
        from huggingface_hub import try_to_load_from_cache
        weights = [try_to_load_from_cache(MODEL, f) for f in ("config.json", "model.safetensors")]
        if not all(isinstance(f, str) and Path(f).is_file() for f in weights):
            problems.append("Missing offline cache for " + MODEL)
        else:
            result["da3_revision"] = Path(weights[1]).parent.name
    if photo is not None and "PIL" not in result["modules_missing"]:
        from PIL import Image
        try:
            with Image.open(photo) as image:
                result["input_size"] = list(image.size)
                if min(image.size) < 128:
                    problems.append("Image too small for a neighbourhood")
                image.verify()
        except Exception as exc:
            problems.append("Unreadable input: " + str(exc))
    if detector:
        result["vehicle_detector"] = str(detector)
        if not all((Path(detector) / f).is_file() for f in ("config.json", "preprocessor_config.json",
                                                            "tokenizer.json", "model.safetensors")):
            problems.append("Incomplete local GroundingDINO directory")
    if pbr and not Path(pbr).is_dir():
        problems.append("Material cache is not a directory")
    result["pbr_jpeg_maps"] = len(list(Path(pbr).glob("*/*.jpg"))) if pbr else 0
    result["ok"] = not problems
    return result


if __name__ == "__main__":
    result = diagnose()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ok"] else 2)

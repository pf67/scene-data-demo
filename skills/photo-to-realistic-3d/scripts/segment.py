"""Offline image-only survey for an existing EfficientSAM3 installation. No Blender or project files."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys

LABELS = {"roof": "roof", "window": "window", "door": "door", "solar_panel": "solar panel",
          "wall": "building facade", "tree": "tree", "road": "road", "sign": "shop sign",
          "car": "car", "shutter": "garage door", "pole": "utility pole"}


def tiles(width, height, divisions):
    """Whole image first. Reject masks cut by an internal tile boundary."""
    yield 0, 0, width, height
    if divisions == 1:
        return
    dx, dy = width / divisions, height / divisions
    for j in range(divisions):
        for i in range(divisions):
            yield (round(max(0, dx*(i-.22))), round(max(0, dy*(j-.22))),
                   round(min(width, dx*(i+1.22))), round(min(height, dy*(j+1.22))))


def candidates(state, kind, region, size, threshold):
    if state.get("masks") is None or state.get("scores") is None:
        return
    scores = state["scores"].detach().float().cpu().reshape(-1).tolist()
    masks = state["masks"]
    for index, score in enumerate(scores):
        if not threshold <= score <= 1.:
            continue
        mask = masks[index].detach().float().cpu().numpy().squeeze()
        yield from contours_for_mask(mask,score,kind,region,size)


def simple_ring(points):
    """Check the simplified exterior on a worker that need not have Shapely."""
    ring = [tuple(map(int, p)) for p in points]
    if len(set(ring)) != len(ring):
        return False
    edges = list(zip(ring, ring[1:] + ring[:1]))

    def side(a, b, c):
        return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])

    for i, (a, b) in enumerate(edges):
        previous = edges[i-1][0]
        if (not side(previous, a, b) and
                sum((previous[k]-a[k])*(b[k]-a[k]) for k in (0, 1)) > 0):
            return False
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c, d = edges[j]
            if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k])
                   for k in (0, 1)):
                continue
            if side(a, b, c)*side(a, b, d) <= 0 and side(c, d, a)*side(c, d, b) <= 0:
                return False
    return True


def contours_for_mask(mask,score,kind,region,size):
    import cv2
    import numpy as np
    left,top,right,bottom=region
    w,h=size
    if mask.ndim != 2:
        return
    if mask.shape != (bottom-top, right-left):
        mask = cv2.resize(mask, (right-left, bottom-top))
    binary = np.ascontiguousarray(mask > (.5 if mask.min() >= 0 else 0.), dtype=np.uint8)
    contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return
    ring = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(ring)
    x, y, dx, dy = cv2.boundingRect(ring)
    if ((x < 2 and left) or (y < 2 and top) or (x+dx > right-left-2 and right < w)
            or (y+dy > bottom-top-2 and bottom < h)):
        return
    if area < (max(72, .00006*w*h) if kind == 'roof' else 10):
        return
    if kind == "roof" and (area > .62*w*h or min(dx, dy) < 7 or area < .26*dx*dy):
        return
    if kind != "road" and area < .42 * np.count_nonzero(binary):
        return
    length = cv2.arcLength(ring, True)
    eps = max(.85, length * (.008 if kind == "roof" else .006))
    poly = cv2.approxPolyDP(ring, eps, True).reshape(-1, 2)
    if len(poly) < 3 or len(poly) > 96:
        return
    if not cv2.isContourConvex(poly) and kind == "roof":
        hull = cv2.convexHull(poly)
        if cv2.contourArea(hull) < 1.13 * area:
            poly = hull.reshape(-1, 2)
    if cv2.contourArea(poly) < (12 if kind == "roof" else 1) or not simple_ring(poly):
        return
    yield dict(kind=kind, polygon=(poly+[left, top]).tolist(), score=round(score, 5),
               tile=region, area=area)


def suppress(items):
    import cv2
    import numpy as np
    accepted = []
    hulls = []
    for row in sorted(items, key=lambda q: -q['score']):
        ring = cv2.convexHull(np.asarray(row['polygon'], dtype=np.float32))
        area = cv2.contourArea(ring)
        if area <= 1:
            continue
        for other, other_area in hulls:
            overlap, _ = cv2.intersectConvexConvex(ring, other)
            if overlap > .48*(area+other_area-overlap) or overlap > .84*min(area, other_area):
                break
        else:
            hulls.append((ring, area))
            accepted.append(dict(id=f"{row['kind']}-{len(accepted)+1:04}", kind=row['kind'],
                                 polygon=row['polygon'], score=row['score']))
    return accepted


def segment(photo, model, device, prompts, threshold, divisions, max_side=768):
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    digest = hashlib.sha256(photo.read_bytes()).hexdigest()
    with Image.open(photo) as src:
        image = src.convert("RGB")
    processor = Sam3Processor(model, device=device, confidence_threshold=threshold)
    grouped = {name: [] for name in prompts}
    cast = (torch.autocast("cuda", dtype=torch.bfloat16)
            if device == "cuda" and torch.cuda.is_bf16_supported() else nullcontext())
    with torch.inference_mode(), cast:
        for step,region in enumerate(tiles(*image.size, divisions)):
            tile = image.crop(region)
            # Bound the memory used by SAM's full-resolution per-instance masks.
            # candidates() restores original pixel coordinates before any geometry is fitted.
            tile.thumbnail((max_side,max_side), Image.Resampling.LANCZOS)
            print("Processing tile",step+1,"pixels",tile.size,flush=True)
            state = processor.set_image(tile)
            for name, text in prompts.items():
                processor.reset_all_prompts(state)
                pred = processor.set_text_prompt(state=state, prompt=text)
                grouped[name].extend(candidates(pred, name, region, image.size, threshold))
                print("Found",name,len(grouped[name]),"raw regions so far",flush=True)
                del pred
            del state
    return survey_from_masks(grouped,image.size,photo,digest)


def survey_from_masks(grouped,size,photo,digest):
    if digest != hashlib.sha256(photo.read_bytes()).hexdigest():
        raise ValueError("Source changed during inference")
    roofs, regions = [], []
    for name, rows in grouped.items():
        for item in suppress(rows):
            if name == "roof":
                item.pop("kind")
                roofs.append(item)
            else:
                regions.append(item)
    return dict(format="photo3d-survey/1", source_sha256=digest, size=list(size),
                source="machine", roofs=roofs, regions=regions)


def service_rows(session, base, image, text, threshold):
    """EfficientSAM3 /sam3/predict. Its RLE is row-major and starts with a zero run."""
    from io import BytesIO
    import base64
    data = BytesIO()
    image.save(data,format="PNG")
    source = "data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")
    response = session.post(base+"/sam3/predict",
                            json=dict(image=source,prompt=text,score_threshold=threshold,mask_threshold=.5,
                                      max_candidates=180,return_masks=True),timeout=(8,180),allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError(f"Detector returned HTTP {response.status_code}")
    result=response.json()
    if (result.get("width"),result.get("height")) != image.size:
        raise ValueError("Segmenter returned a different image size")
    if not isinstance(result.get("predictions"),list) or len(result["predictions"])>180:
        raise ValueError("Invalid mask count")
    for item in result["predictions"]:
        yield float(item["score"]),decode_rle(item["mask_rle"],image.size)


def decode_rle(record,size):
    import numpy as np
    w,h=size
    counts=record["counts"]
    if (record["size"]!=[h,w] or not isinstance(counts,list) or len(counts)>w*h+1 or
            any(type(v) is not int or v<0 for v in counts) or sum(counts)!=h*w):
        raise ValueError("Invalid row-major mask")
    return np.repeat(np.arange(len(counts),dtype=np.uint8)%2,counts).reshape(h,w)


def service_segment(photo,base,prompts,threshold,divisions,max_side):
    from urllib.parse import urlsplit
    import requests
    from PIL import Image
    # Keep credentials and photos on the inference worker. Never follow a redirect.
    base=base.rstrip("/")
    url=urlsplit(base)
    if (url.scheme not in ("http","https") or url.hostname not in ("127.0.0.1","localhost","::1")
            or url.username or url.password or url.query or url.fragment or url.path):
        raise ValueError("Use the worker's loopback service URL without credentials or path")
    digest=hashlib.sha256(photo.read_bytes()).hexdigest()
    with Image.open(photo) as src:
        image=src.convert("RGB")
    regions={name:[] for name in prompts}
    with requests.Session() as session:
        session.trust_env=False
        if os.environ.get("PHOTO3D_SAM_KEY"):
            session.headers["X-API-Key"]=os.environ["PHOTO3D_SAM_KEY"]
        for region in tiles(*image.size,divisions):
            tile=image.crop(region)
            tile.thumbnail((max_side,max_side), Image.Resampling.LANCZOS)
            for name,text in prompts.items():
                for score,mask in service_rows(session,base,tile,text,threshold):
                    if threshold<=score<=1:
                        regions[name].extend(contours_for_mask(mask,score,name,region,image.size))
                print(name,len(regions[name]),"raw regions",flush=True)
    return survey_from_masks(regions,image.size,photo,digest)


def boxes_from_regions(survey):
    """Generate an optional car/tree handoff bound to this photograph."""
    boxes = dict(size=survey["size"], source_sha256=survey["source_sha256"], cars=[], trees=[])
    for region in survey["regions"]:
        if region["kind"] not in ("car", "tree"):
            continue
        x, y = zip(*region["polygon"])
        boxes[region["kind"]+"s"].append([min(x),min(y),max(x),max(y),region["score"]])
    return boxes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photo", type=Path, required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--repo", type=Path, help="Existing directory containing sam3/")
    mode.add_argument("--service", help="Worker-local EfficientSAM3 base URL")
    p.add_argument("--weights", type=Path, help="Trusted local EfficientSAM3 checkpoint")
    p.add_argument("--variant", choices=("efficientvit", "tinyvit"), default="efficientvit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boxes-out", type=Path, help="Optional photo-bound observations from car/tree masks")
    p.add_argument("--tiles", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--classes", nargs="+", choices=LABELS, default=["roof", "window", "door", "solar_panel"])
    p.add_argument("--roof-prompt", default=LABELS["roof"])
    p.add_argument("--threshold", type=float, default=.28)
    p.add_argument("--max-side", type=int, default=768, help="Maximum inference tile size, 256 to 1280")
    p.add_argument("--device", choices=("auto","cpu"), default="auto")
    args = p.parse_args()
    if (args.out.exists() or args.boxes_out and (args.boxes_out.exists() or args.boxes_out.resolve()==args.out.resolve())
            or not .05<=args.threshold<=.99 or not 256<=args.max_side<=1280
            or (args.repo and not (args.weights and args.weights.is_file())) or (args.service and args.weights)):
        p.error("Use an unused output file, existing checkpoint and valid threshold")
    prompts = {k: (args.roof_prompt if k == "roof" else LABELS[k]) for k in args.classes}
    if args.service:
        data=service_segment(args.photo,args.service,prompts,args.threshold,args.tiles,args.max_side)
    else:
        data=direct_segment(args,prompts)
    data["detector"] = dict(name="EfficientSAM3", variant="worker-service" if args.service else args.variant,
                            tiles=args.tiles,prompts=prompts,threshold=args.threshold,max_side=args.max_side)
    if not data["roofs"] and not data["regions"]:
        raise ValueError("No usable regions")
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(data,out,ensure_ascii=False,allow_nan=False)
    if args.boxes_out:
        with args.boxes_out.open("x", encoding="utf8") as out:
            json.dump(boxes_from_regions(data), out, allow_nan=False)
    print("SURVEY",len(data["roofs"]),"roofs",len(data["regions"]),"regions",flush=True)


def direct_segment(args,prompts):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.device == "cpu":
        # Some SAM3 helpers independently choose CUDA when a GPU is visible.
        # Scope the override to this standalone inference process.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo / "sam3"), str(repo)]
    import torch
    from sam3.model_builder import build_efficientsam3_image_model
    device = "cuda" if args.device!="cpu" and torch.cuda.is_available() else "cpu"
    if device=="cuda":
        free,total=torch.cuda.mem_get_info()
        print("Free GPU MiB",free//1048576,flush=True)
        if free < 2400*1048576:
            raise RuntimeError("Insufficient GPU headroom for a separate segmenter. Use an idle worker or the existing model service.")
        torch.cuda.set_per_process_memory_fraction(min(.72,(free-1024*1048576)/total))
    model = build_efficientsam3_image_model(
        bpe_path=str(repo / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        checkpoint_path=str(args.weights.resolve()), backbone_type=args.variant,
        model_name="b1" if args.variant == "efficientvit" else "11m",
        text_encoder_type="MobileCLIP-S0", text_encoder_context_length=16,
        enable_segmentation=True, enable_inst_interactivity=False, load_from_HF=False,
        device=device, compile=False)
    model.eval()
    return segment(args.photo,model,device,prompts,args.threshold,args.tiles,args.max_side)


if __name__ == "__main__":
    main()

"""Optional isolated detector. Use only on the machine with an existing detector."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket


def infer(image, directory, with_trees=False):
    """Run on a detector-only host, without Blender, OpenCV, DA3 or accelerate."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    device = "cuda" if os.getenv("PHOTO3D_CPU_ONLY")!="1" and torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(str(directory), local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(directory), local_files_only=True).eval().to(device)
    result = {"cars": boxes(image, model, proc, device, "car . van .", .22, .20, .04)}
    if with_trees:
        result["trees"] = boxes(image, model, proc, device, "tree .", .20, .18, .18)
    return result


def boxes(image, model, proc, device, prompt, score, text_score, max_area):
    import torch
    from torchvision.ops import nms
    w, h = image.size
    inputs = proc(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        prediction = model(**inputs)
    answer = proc.post_process_grounded_object_detection(
        prediction, inputs.input_ids, threshold=score, text_threshold=text_score, target_sizes=[(h, w)])[0]
    boxes = answer["boxes"].detach().float().cpu()
    scores = answer["scores"].detach().float().cpu()
    boxes[:, 0::2].clamp_(0, w)
    boxes[:, 1::2].clamp_(0, h)
    rows = []
    for index in nms(boxes, scores, .5).tolist():
        left, top, right, bottom = boxes[index].tolist()
        if 64 <= (right - left) * (bottom - top) <= max_area * w * h:
            rows.append([round(v, 3) for v in [left, top, right, bottom, float(scores[index])]])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trees", action="store_true", help="Include a separate single-class tree detection pass")
    args = parser.parse_args()
    if args.out.exists() or not args.model.is_dir():
        parser.error("Choose a new output path and an existing model directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from PIL import Image
    digest = hashlib.sha256(args.photo.read_bytes()).hexdigest()
    with Image.open(args.photo) as image:
        w, h = image.size
        observations = infer(image.convert("RGB"), args.model.resolve(), args.trees)
    if not any(observations.values()):
        parser.error("No detections. Check model loading and inspect the photo before transferring evidence.")
    if hashlib.sha256(args.photo.read_bytes()).hexdigest() != digest:
        parser.error("Input changed during inference")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(model=args.model.name, machine=socket.gethostname(), source_sha256=digest,
                       size=[w, h], **observations), f, allow_nan=False)
    print(f"Recorded {len(observations['cars'])} vehicles and {len(observations.get('trees', []))} trees in {args.out}")


if __name__ == "__main__":
    main()

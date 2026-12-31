"""Export the calibrated fit-only stereo observations before roofs, trees or materials are inferred."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from photo3d_geometry import sha
from stereo_capture import measure
from survey import prepare


def packed_points(xyz, rgb, *, blender=False):
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or xyz.shape!=rgb.shape or not np.isfinite(xyz).all()
            or rgb.dtype!=np.uint8 or len(xyz)==0):
        raise ValueError("Expected measured XYZ coordinates and RGB bytes")
    # One interleaved 16-byte record. The fourth colour component is always opaque.
    buffer = np.empty((len(xyz),16),dtype=np.uint8)
    position = xyz[:,[0,2,1]]*np.array([1.,-1.,1.]) if blender else xyz
    buffer[:,:12] = np.ascontiguousarray(position,dtype="<f4").view(np.uint8).reshape(-1,12)
    buffer[:,12:15] = rgb
    buffer[:,15] = 255
    return buffer.tobytes()


def write_ply(path,xyz,rgb):
    header = "\n".join(["ply","format binary_little_endian 1.0","comment metric coordinates x,-z,y for Blender",
                      f"element vertex {len(xyz)}","property float x","property float y","property float z",
                      "property uchar red","property uchar green","property uchar blue","property uchar alpha",
                      "end_header",""])
    with path.open("xb") as fp:
        fp.write(header.encode("ascii"))
        fp.write(packed_points(xyz,rgb,blender=True))


def sample_coverage(points, view, width=640):
    """Single-pixel hits at the stated resolution. No dilation and no depth filling."""
    h = round(width*view["size"][1]/view["size"][0])
    cal = view["calibration"]
    xyz = points@np.asarray(cal["rotation"]).T+cal["translation"]
    xyz = xyz[xyz[:,2]>.1]
    fx,fy,cx,cy = cal["intrinsics"]
    uv = xyz[:,:2]/xyz[:,2:] * [fx,fy] + [cx,cy]
    x,y = np.floor(uv/[view["size"][0],view["size"][1]]*[width,h]).astype(np.int64).T
    good = (x>=0)&(x<width)&(y>=0)&(y<h)
    count = np.unique(y[good]*width+x[good]).size
    return dict(width=width,height=h,pixels=int(count),fraction=round(float(count)/(width*h),5))


def export(photo, survey, out, credit=""):
    cv2.setNumThreads(3)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        data = prepare(survey,photo,folder)
        if "calibration" not in data:
            raise ValueError("Provide a calibrated.py capture with stereo overlap")
        shutil.copyfile(photo,folder/"ref_clean.png")
        _, points, colors, pairs = measure(folder,data)
    if not pairs:
        raise ValueError("No supported fit pairs")
    rows = []
    for i,v in enumerate([data]+data["views"]):
        rows.append(dict(id=v.get("id","reference"),role=v.get("role","reference"),size=v["size"],
                         sha256=v.get("sha256",data["source_sha256"]),provenance=v.get("provenance","input"),
                         coverage=sample_coverage(points,v),
                         calibration={k:v["calibration"][k] for k in ("rotation","translation","intrinsics")}))
    if any(rows[i]["role"]=="holdout" for row in pairs for i in row["pair"]):
        raise ValueError("A held-out camera was used in the point cloud")
    out.mkdir(parents=True)
    write_ply(out/"measured.ply",points,colors)
    manifest = dict(points=len(points),pairs=pairs,views=rows,credit=credit,
                    ply_sha256=sha(out/"measured.ply"),survey_sha256=sha(survey),
                    note="Triangulated samples. Unobserved or disputed surfaces remain empty. Pixel hits are not a fidelity metric.")
    page = Path(__file__).resolve().parents[1]/"assets/point-viewer.html"
    markup = page.read_text("utf8")
    payload = json.dumps(manifest,ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    encoded = base64.b64encode(packed_points(points,colors)).decode("ascii")
    processed = markup.replace("@POINTS@",encoded).replace("@CAPTURE@",payload)
    (out/"index.html").write_text(processed,encoding="utf8")
    (out/"measurement.json").write_text(json.dumps(manifest,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    print(out/"index.html",len(points),"measured samples from",len(pairs),"fit pairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("photo","survey","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--credit",default="",help="Source and attribution for the capture, as plain text")
    args=p.parse_args()
    export(args.photo.resolve(),args.survey.resolve(),args.out.resolve(),args.credit)


if __name__ == "__main__":
    main()

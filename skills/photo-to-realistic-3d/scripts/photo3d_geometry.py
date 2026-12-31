"""Validate Photo3D's binary output independently of Blender's pre-export audit."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_glb(path: Path):
    data = path.read_bytes()
    if len(data) < 28 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Expected a complete GLB v2 file")
    size, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON" or size % 4 or size + 28 > len(data):
        raise ValueError("Invalid GLB JSON chunk")
    doc = json.loads(data[20:20 + size])
    n, kind = struct.unpack_from("<I4s", data, 20 + size)
    buffer = memoryview(data)[28 + size:]
    if kind != b"BIN\0" or n != len(buffer):
        raise ValueError("Invalid GLB binary chunk")
    if len(doc["buffers"]) != 1 or not 0 <= n - doc["buffers"][0]["byteLength"] <= 3:
        raise ValueError("Invalid GLB buffer length")
    if any("uri" in x for x in doc["buffers"] + doc.get("images", [])):
        raise ValueError("External files are not allowed in a self-contained inspection")
    return doc, buffer


def accessor(doc, binary, index, position=False):
    import numpy as np
    a = doc["accessors"][index]
    if "sparse" in a or a["type"] != ("VEC3" if position else "SCALAR"):
        raise ValueError("Unexpected glTF accessor")
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype({5126: "<f4"}[a["componentType"]] if position else
                     {5121: "u1", 5123: "<u2", 5125: "<u4"}[a["componentType"]])
    width = 3 if position else 1
    count = a["count"]
    stride = view.get("byteStride", dtype.itemsize * width)
    offset = a.get("byteOffset", 0)
    start = view.get("byteOffset", 0)
    if (min(start, offset) < 0 or count < 1 or view.get("buffer", 0) != 0
            or stride < width * dtype.itemsize or stride > 252
            or offset + stride * (count - 1) + width * dtype.itemsize > view["byteLength"]
            or start + view["byteLength"] > len(binary)):
        raise ValueError("GLB accessor out of bounds")
    return np.ndarray((count, width), dtype, binary, start + offset, (stride, dtype.itemsize))


def active_nodes(doc, scene):
    import numpy as np
    seen = set()
    stack = [(i, np.eye(4)) for i in scene["nodes"]]
    while stack:
        i, inherited = stack.pop()
        if i in seen or not 0 <= i < len(doc["nodes"]):
            raise ValueError("Duplicate or invalid scene node")
        seen.add(i)
        node = doc["nodes"][i]
        if "matrix" in node:
            local = np.array(node["matrix"], float).reshape(4, 4).T
        else:
            local = np.eye(4)
            x,y,z,w = node.get("rotation", [0.,0.,0.,1.])
            if not np.isclose(x*x+y*y+z*z+w*w, 1., atol=1e-4):
                raise ValueError("Invalid node rotation")
            local[:3, :3] = np.array([
                [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
            ]) * np.asarray(node.get("scale", [1.,1.,1.]), float).reshape(3)
            local[:3, 3] = np.asarray(node.get("translation", [0.,0.,0.]), float).reshape(3)
        matrix = inherited @ local
        if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0,0,0,1]):
            raise ValueError("Invalid node transform")
        scale = np.linalg.svd(matrix[:3, :3], compute_uv=False)
        if min(scale) < 1e-5 or min(scale) < max(scale) * 1e-5:
            raise ValueError("Collapsed scene geometry")
        stack.extend((j, matrix) for j in node.get("children", []))
        if "mesh" in node:
            yield node, doc["meshes"][node["mesh"]], matrix


def jamb_spans(pos, pairs, jamb):
    """Find complete vertical sides of recessed windows in the welded shell."""
    import numpy as np
    # Both ends of a short return must lead vertically to the same second
    # return. Two isolated short edges at one level do not identify an opening.
    mates = {}
    for a, b in pairs[jamb]:
        mates.setdefault(a, []).append(b)
        mates.setdefault(b, []).append(a)
    delta = np.abs(pos[pairs[:, 1]] - pos[pairs[:, 0]])
    upright = (delta[:, 1] >= .349) & (delta[:, [0, 2]].max(axis=1) < .001)
    vertical = {tuple(edge) for edge in pairs[upright]}
    for a, b in vertical:
        for c in mates.get(a, ()):
            for d in mates.get(b, ()):
                edge = (min(c, d), max(c, d))
                if (a, b) < edge and edge in vertical and abs(pos[a, 1] - pos[c, 1]) < .001:
                    yield tuple(sorted((round(float(pos[a, 1]), 3), round(float(pos[b, 1]), 3))))


def count_window_rows(spans):
    """A storey can have different sill and lintel heights sharing one horizontal band."""
    rows, top = 0, -float("inf")
    for low, high in sorted(spans, key=lambda p: p[1]):
        if low >= top - .001:
            rows += 1
            top = high
    return rows


def shell_metrics(points, faces, *, opening_heights=None):
    """Weld matching UV splits. Each edge must occur twice in opposite directions."""
    import numpy as np
    pos, inverse = np.unique(np.round(points.astype(np.float64), 5), axis=0, return_inverse=True)
    tri = inverse.reshape(-1)[faces]
    sides = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    pairs, inv, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True, return_inverse=True)
    directed = np.bincount(inv.reshape(-1), weights=np.sign(sides[:, 0] - sides[:, 1]))
    bad = int(np.count_nonzero((counts != 2) | (directed != 0)))
    a, b, c = pos[tri].transpose(1, 0, 2)
    volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    degenerate = int((np.linalg.norm(np.cross(b-a, c-a), axis=1) < 1e-9).sum())
    # A real jamb has a short, level return edge between wall and recessed panel.
    delta = pos[pairs[:, 1]] - pos[pairs[:, 0]]
    lengths = np.linalg.norm(delta, axis=1)
    jamb = (np.abs(delta[:, 1]) < .001) & (np.abs(lengths - .145) < .002)
    returns = int(jamb.sum())
    if opening_heights is not None:
        opening_heights.extend(jamb_spans(pos, pairs, jamb))
    return bad, degenerate, float(volume), returns


def component_groups(points, faces):
    """Yield triangle indices after welding coincident positions across normal and UV seams."""
    import numpy as np
    pos, inverse = np.unique(np.round(points.astype(float), 5), axis=0, return_inverse=True)
    tri = inverse.reshape(-1)[faces]
    labels = np.arange(len(pos))
    for _ in range(len(pos)):
        root = labels[tri]
        lo = root.min(axis=1)
        if np.all(root == lo[:, None]):
            break
        np.minimum.at(labels, root.ravel(), np.repeat(lo, 3))
        labels = labels[labels]
    labels = labels[tri[:, 0]]
    order = labels.argsort()
    for group in np.split(order, 1 + np.flatnonzero(np.diff(labels[order]))):
        yield group


def components(points, faces):
    import numpy as np
    for group in component_groups(points, faces):
        t = faces[group]
        used = points[np.unique(t)]
        corners = points[t].astype(float) - used.mean(axis=0, dtype=float)
        a, b, c = corners.transpose(1, 0, 2)
        volume = abs(float(np.einsum("ij,ij->", a, np.cross(b, c)))) / 6
        yield len(t), np.ptp(used, axis=0), float(used[:, 1].min()), volume


def count_solids(name, points, faces, counts):
    """A batch of flat cards can span a city. Measure each piece on its own."""
    for triangles, spans, bottom, volume in components(points, faces):
        if min(spans) < .05:
            continue
        if name.startswith("Village_Crown_Volumes"):
            # Shrub crowns reach the ground. Tree crowns begin above the trunk.
            if bottom > .15 and volume > .05 and spans[1] > .4:
                counts["tree_crowns"] += 1
        elif name == "Parked_Cars_Glass":
            if volume > .3 and spans[1] > .25:
                counts["cabins"] += 1
        elif name == "Parked_Cars_Wheels":
            # Ignore shared trim/chassis geometry batched with the tyres.
            if triangles >= 24 and .4 < spans[1] < 1.0 and abs(bottom) < .09 and volume > .01:
                counts["tyres"] += 1
        elif name.startswith("Parked_Cars_") and spans[1] > .35 and volume > 1.5:
            counts["bodies"] += 1


def minimum_span(points):
    """Check thickness after scale, including an oblique slab with a large axis-aligned box."""
    import numpy as np
    axes = np.linalg.eigh(np.cov(points.T))[1]
    return float(np.ptp(points @ axes, axis=0).min())


def check_model(path: Path, *, expected=(), require_clearance=False, shells_for_views=None, mesh_output=None):
    import numpy as np
    from roof_clearance import roof_contacts
    doc, binary = read_glb(path)
    scene = doc["scenes"][doc.get("scene", 0)]
    extras = scene.get("extras", {})
    objects = extras.get("modeled_objects", {})
    errors = []
    warnings = []
    shells = []
    building_triangles = {}
    rims = []
    windows = Counter()
    window_rows = {}
    measured = {}
    solids = Counter(bodies=0, cabins=0, tyres=0, tree_crowns=0)
    names = set()
    triangles = 0
    returns = 0
    pbr = 0
    flat = []
    projection = False
    for part in [doc, scene, *doc["nodes"], *doc["meshes"], *doc.get("materials", [])]:
        if "photo_projectors" in part.get("extras", {}):
            projection = True
    if projection:
        errors.append("whole_image_projection")
    missing_recesses = []
    for node, mesh, matrix in active_nodes(doc, scene):
        name = node.get("name", mesh.get("name", "?"))
        names.add(name)
        extra = node.get("extras", {})
        positions, indices = [], []
        count = 0
        atlas = False
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError(f"Non-triangle primitive: {name}")
            pos = accessor(doc, binary, prim["attributes"]["POSITION"], True)
            idx = (accessor(doc, binary, prim["indices"]).reshape(-1).astype(np.int64)
                   if "indices" in prim else np.arange(len(pos)))
            if len(idx) < 3 or len(idx) % 3 or idx.max() >= len(pos) or not np.isfinite(pos).all():
                raise ValueError(f"Invalid coordinates or indices: {name}")
            positions.append(pos)
            indices.append(idx.reshape(-1, 3) + count)
            count += len(pos)
            triangles += len(idx) // 3
            if "material" in prim:
                material = doc["materials"][prim["material"]]
                base = material.get("pbrMetallicRoughness", {})
                atlas |= ("baseColorTexture" in base and "normalTexture" in material and
                          "metallicRoughnessTexture" in base and "TEXCOORD_0" in prim["attributes"])
        if not positions:
            raise ValueError("Empty mesh")
        points, faces = np.concatenate(positions), np.concatenate(indices)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        if mesh_output is not None and (name.startswith("Measured_") or name in (
                "Detail_Solar_Collectors","Detail_ShopSign_Red","Detail_Entry_Approaches","village_ground",
                "Detail_Garage_Panels","Detail_Garage_Seals","Detail_Recess_Limits","Detail_Window_LightPanes")):
            mesh_output[name] = points[faces]
        if extra.get("closed_building"):
            building_triangles[name] = points[faces]
            if shells_for_views is not None:
                shells_for_views.append(np.unique(points[np.unique(faces)], axis=0))
            heights = []
            bad, degenerate, volume, reveal = shell_metrics(points, faces, opening_heights=heights)
            window_rows[name] = count_window_rows(heights)
            width = minimum_span(points[np.unique(faces)])
            openings = extra.get("inferred_openings", {})
            shells.append(dict(name=name, bad_edges=bad, degenerate=degenerate,
                               signed_volume=round(volume, 4), min_span=round(width, 4), window_returns=reveal))
            windows.update(openings)
            if reveal < 4 * openings.get("window", 0) or len(heights) < 2 * openings.get("window", 0):
                missing_recesses.append(name)
            returns += reveal
            pbr += int(atlas)
        if name.startswith("Detail_Roof_"):
            for group in component_groups(points, faces):
                # Two U-shaped projecting rims share a ridge. A shed has a single closed ring.
                # Exclude the smaller ridge beams and shop canopies.
                if len(group) >= 28:
                    rims.append(points[faces[group]])
        if name.startswith(("Parked_Cars_", "Village_Crown_Volumes", "Detail_Window_")):
            spans = np.ptp(points[faces.ravel()], axis=0)
            if min(spans) < .01:
                flat.append(name)
            measured[name] = [round(float(x), 3) for x in spans]
            if not name.startswith("Detail_Window_"):
                count_solids(name, points, faces, solids)
    if mesh_output is not None:
        mesh_output.update(building_triangles)
    if not shells or len(shells) != extras.get("building_count"):
        errors.append("building_count")
    invalid = [s for s in shells if s["bad_edges"] or s["degenerate"]
               or s["signed_volume"] <= .001 or s["min_span"] < .5]
    if invalid:
        errors.append("open_or_invalid_shell")
    clearance = roof_contacts(building_triangles, rims)
    if clearance["pairs"]:
        (errors if require_clearance else warnings).append("intersecting_roof_rims")
    if clearance["unmatched_parts"]:
        (errors if require_clearance else warnings).append("unknown_roof_owner")
    if not doc.get("images") or pbr != len(shells):
        errors.append("missing_pbr")
    if windows.get("window"):
        if ("Detail_Window_Frame" not in names or missing_recesses or
                not {"Detail_Window_Glass", "Detail_Window_LightPanes"}.intersection(names)):
            errors.append("missing_window_depth")
    else:
        warnings.append("no_window_evidence")
    if flat:
        errors.append("flat_detail_mesh")
    cars = objects.get("parked_cars", 0)
    if cars and (solids["cabins"] != cars or solids["bodies"] != cars or solids["tyres"] != 4 * cars):
        errors.append("missing_vehicle_geometry")
    if objects.get("trees", 0) and solids["tree_crowns"] != objects["trees"]:
        errors.append("missing_tree_volume")
    for kind in expected:
        if not objects.get(kind, 0):
            errors.append("unresolved_" + kind)
    return dict(sha256=sha(path), buildings=len(shells), closed=len(shells)-len(invalid),
                invalid_shells=invalid, min_building_span_m=min((s["min_span"] for s in shells), default=None),
                missing_recesses=missing_recesses, triangles=triangles, objects=objects, openings=dict(windows),
                window_return_edges=returns, window_rows=window_rows,
                pbr_buildings=pbr, embedded_images=len(doc.get("images", [])),
                detail_spans=measured, solids=dict(solids), projection=projection, roof_clearance=clearance,
                errors=errors, warnings=warnings)

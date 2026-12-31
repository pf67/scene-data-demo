"""Plan disjoint stereoscopic revisits for walls with incomplete surface measurements."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np

from calibrated import camera_table, extrinsics
from photo3d_geometry import sha
from stereo_envelope import frame


def probes(spec, surfaces, orbit):
    """Use all missing faces, including large walls above the global 5% orbit gate."""
    weights = Counter()
    for view in orbit["views"]:
        weight = 1. / max(.12, view["local"])
        for r in view["targets"]:
            weights[r["building"], r["edge"]] += weight*r["fraction"]
    seen = {(f["building"], f["edge"]):f for f in surfaces if f["surface"] == "facade"}
    walls, points, directions, values = [], [], [], []
    for b in spec["buildings"]:
        for edge,w in enumerate(b["walls"]):
            key = b["id"],edge
            if w.get("role") == "party_wall" or w.get("finish_source") == "reviewed":
                continue
            a,u,n,length = frame(b,edge)
            f = seen.get(key,{})
            if f.get("outcome") == "local" and not f.get("registered_paint"):
                continue
            missing = 1. - f.get("registered_paint",{}).get("full_fraction",0.)
            area = length*b["height_m"]
            points.append([[x,y,z] for t in (.12,.31,.50,.69,.88)
                           for x,z in [a+t*length*u] for y in b["height_m"]*np.array([.30,.55,.79])])
            walls.append(key)
            directions.append(n)
            # Balance the visibly dominant elevation with less prominent side wings.
            values.append(missing*(1.+np.sqrt(weights[key]))*np.clip(np.sqrt(area/40),.7,1.8))
    return walls,np.asarray(points),np.asarray(directions),np.asarray(values)


def clearance(spec, xyz, eye):
    """Estimate line of sight before fetching photographs. Attenuate uncertain crowns."""
    ray = eye-xyz
    score = np.ones(xyz.shape[:-1])
    for b in spec["buildings"]:
        a,u,n,length = frame(b,0)
        axes = np.stack((u,-n)).T
        src = (xyz[...,::2]-a)@axes
        delta = ray[...,::2]@axes
        span = np.array([length,frame(b,1)[3]])
        inv = np.where(abs(delta)>1.e-8,delta,1.e-8)
        t0,t1 = (.06-src)/inv,(span-.06-src)/inv
        start = np.maximum(.004,np.minimum(t0,t1).max(axis=-1))
        stop = np.minimum(1.,np.maximum(t0,t1).min(axis=-1))
        score[(start<stop)&(xyz[...,1]+start*ray[...,1]<b["height_m"])] = 0.
    norm = np.sum(ray*ray,axis=-1)
    for tree in spec.get("trees",[]):
        h = tree["height_m"]
        center = np.array([tree["xz"][0],h*.72,tree["xz"][1]])
        radius = min(tree["radius_m"],h*.45)
        t = np.clip(np.sum((center-xyz)*ray,axis=-1)/np.maximum(1.,norm),0.,1.)
        delta = center-xyz-t[...,None]*ray
        score[np.sum(delta*delta,axis=-1)<radius**2] *= .22
    return score


def score_poses(spec, probes_, poses, lens, basis, origin, side=2048):
    walls, points, normals, _ = probes_
    if not walls:
        return []
    result=[]
    for name,c in sorted(poses.items()):
        eye = (c["eye"]-origin)@basis
        r = c["r"]@basis
        if eye[1]<3. or c["camera"] not in lens or r[2,1] < -.94:
            continue
        width,height,k,_ = lens[c["camera"]]
        ray = eye-points
        cosine = np.sum(ray[...,::2]*normals[:,None,:],axis=2)/np.maximum(1.,np.linalg.norm(ray,axis=2))
        p = -ray@r.T@k.T
        z = p[...,2]
        uv = p[...,:2]/np.maximum(1.,p[...,2:])/[width,height]
        density = (min(k[0,0],k[1,1])*min(1.,side/max(width,height))
                   *cosine/np.maximum(z,1.))
        keep = (cosine>.36)&(density>4.5)&(z>3.)&((uv>.04)&(uv<.96)).all(axis=2)
        if not (keep.sum(axis=1)>=5).any():
            continue
        q = np.where(keep,np.minimum(1.,density/17.)*cosine,0.)
        q *= clearance(spec,points,eye)
        q[(q>.07).sum(axis=1)<5] = 0.
        if q.max()>.13:
            result.append(dict(name=name,r=r,eye=eye,quality=q,size=(width,height)))
    return result


def select_sets(options, probes_, budget):
    walls, _, _, weights = probes_
    if len(options)<3:
        return []
    candidates={}
    for i,a in enumerate(options):
        neighbours=[]
        for j,b in enumerate(options):
            if i==j or a["size"]!=b["size"] or a["r"][2]@b["r"][2]<.935:
                continue
            delta = b["eye"]-a["eye"]
            gap = np.linalg.norm(delta)
            if (gap<=.04*max(a["eye"][1],b["eye"][1]) or gap>=.43*min(a["eye"][1],b["eye"][1])
                    or max(min(abs(v["r"][axis]@delta) for v in (a,b)) for axis in (0,1)) < .82*gap):
                continue
            neighbours.append((gap,j))
        for (da,j),(db,k) in combinations(sorted(neighbours)[:5],2):
            p = options[j]["eye"]-a["eye"]
            q = options[k]["eye"]-a["eye"]
            if p@q>-.50*da*db:
                continue
            strength = np.minimum.reduce([options[l]["quality"] for l in (i,j,k)])
            if strength.max()<.12:
                continue
            candidates[i,j,k]=strength
    remaining = np.ones((len(walls),15))
    picks=[]
    for _ in range(budget):
        if not candidates:
            break
        def value(ids):
            return float(weights @ (remaining*candidates[ids]).mean(axis=1))
        ids=max(candidates,key=value)
        q = candidates[ids]
        gain=value(ids)
        if gain < .04:
            break
        cover=q.mean(axis=1)
        picks.append(dict(names=[options[i]["name"] for i in ids],weight=round(gain,5),
                          targets=[dict(building=walls[j][0],edge=walls[j][1],potential=round(cover[j],4))
                                   for j in np.argsort(-cover*weights) if cover[j]>.04]))
        remaining *= np.where(q>.12,.14,np.where(q>.025,.55,1.))
        candidates={k:v for k,v in candidates.items() if set(k).isdisjoint(ids)}
    return picks


def recommend(attempt, capture, images, cameras, exclude, sets):
    def read(p):
        return json.loads(p.read_bytes())
    meta=read(capture)
    if sha(images)!=meta['images_sha256'] or sha(cameras)!=meta['cameras_sha256']:
        raise ValueError('Camera tables differ from the original capture')
    report=read(attempt/'report.json')
    spec=read(attempt/'village_spec.json')
    data=read(attempt/'survey.json')
    if report['status']!='pass' or ([(v["role"],v["sha256"])for v in meta['images']] !=
        [('reference',data['source_sha256'])]+[(v['role'],v['sha256'])for v in data['views']]):
        raise ValueError('Expected the matching completed capture')
    taken=set(exclude)|{v["name"]for v in meta["images"]}|{v['name']for v in data.get('revisits',[])}
    rows=iter(images.read_text('utf8').splitlines())
    names=set()
    for line in rows:
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields=line.split(maxsplit=9)
        next(rows,None)
        names.add(fields[-1])
    names-=taken
    if not names:
        return []
    probes_=probes(spec,read(attempt/'surface_evidence.json')['faces'],report['fidelity']['angular'])
    poses=extrinsics(images,names,meta["meters_per_unit"])
    options=score_poses(spec,probes_,poses,camera_table(cameras),np.asarray(meta["basis"]),np.asarray(meta["origin"]))
    return select_sets(options,probes_,sets)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('attempt','capture','images','cameras','out'):
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--exclude',type=Path,help='JSON list of filenames already used for assessment or reserved for later')
    cli.add_argument('--sets',type=int,choices=range(1,13),default=6)
    args=cli.parse_args()
    skip=json.loads(args.exclude.read_bytes()) if args.exclude else []
    if not isinstance(skip,list) or not all(isinstance(v,str)for v in skip):
        cli.error('Use a list of filenames')
    result=recommend(args.attempt,args.capture,args.images,args.cameras,skip,args.sets)
    with args.out.open('x',encoding='utf8')as fd:
        json.dump(dict(scope="planning_only",sets=result),fd,indent=2)
    print("Proposed",len(result),"groups of three. Calibrate and verify actual visibility before use.")


if __name__=="__main__":
    main()

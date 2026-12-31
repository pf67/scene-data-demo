"""Multi-view measurements of low, vegetated ground and dry litter.

No camera image is mapped to the terrain. Each square stores a colour family,
a robust contrast, and the fraction of consistently warm ground returns.
"""
from __future__ import annotations

import cv2
import numpy as np


class Garden:
    def __init__(self,buildings):
        self.eyes={}
        self.rows=[]
        self.keep=None
        points=[np.asarray(b["footprint_xz"]) for b in buildings if "footprint_xz" in b]
        if not points:
            return
        limits=np.vstack(points)
        self.base=np.floor(limits.min(axis=0)).astype(int)-18
        shape=(np.ceil(limits.max(axis=0)).astype(int)+18-self.base)[::-1]
        if max(shape)>900 or min(shape)<10:
            return
        self.keep=np.zeros(shape,np.uint8)
        for p in points:
            cv2.fillConvexPoly(self.keep,np.floor(p-self.base).astype(np.int32),1)
        self.keep=(cv2.distanceTransform(1-self.keep,cv2.DIST_L2,5)<16.5)&(self.keep==0)

    def visit(self,cam,rgb,depth):
        if (self.keep is None or cam.get("holdout") or cam.get("provenance","photo")!="photo"
                or depth is None or cam["cam_key"] in self.eyes):
            return
        h,w=self.keep.shape
        step=max(2,round(depth.shape[1]/710))
        y,x=np.nonzero(depth[::step,::step]>1.)
        y*=step
        x*=step
        z=depth[y,x]
        xyz=(np.column_stack(((x-cam["cx"])*z/cam["fx"],(y-cam["cy"])*z/cam["fy"],z))
             -cam["t_cw"])@cam["r_cw"]
        a,b=np.floor(xyz[:,::2]-self.base).astype(int).T
        use=(a>=0)&(a<w)&(b>=0)&(b<h)&(xyz[:,1]>-1.1)&(xyz[:,1]<2.25)
        ids=np.flatnonzero(use)
        ids=ids[self.keep[b[ids],a[ids]]]
        if len(ids)<96:
            return
        code=a[ids]+w*b[ids]
        count=np.bincount(code,minlength=w*h)
        def average(field):
            return np.bincount(code,weights=field,minlength=w*h)/np.maximum(count,1)
        heights=xyz[ids,1]
        level=average(heights)
        valid=(count>=13)&(average(heights**2)-level**2<.033)
        for axis in (0,2):
            local=xyz[ids,axis]%1.
            valid &= average(local**2)-average(local)**2>.028
        colour=rgb[y[ids],x[ids]].astype(float)
        r,g,blue=colour.T
        warm=((g>blue+12.)&(g>.68*r)&(r<212.)&(g>54.)&(blue>.24*g)&
              (np.maximum(r,g)-blue>21.)&(np.maximum(r,g)-blue<108.))
        density=average(warm)
        valid &= density>.66
        if valid.sum()<6:
            return
        amber=average(warm&(r>g+9.)&(r>1.12*g))/np.maximum(density,.01)
        colors=np.stack([average(channel*warm) for channel in colour.T],axis=-1)/np.maximum(density,.01)[:,None]
        lum=np.mean(colour,axis=1)
        grain=np.sqrt(np.maximum(0.,average(lum**2)-average(lum)**2))
        selected=np.flatnonzero(valid&(colors.mean(axis=1)>57)&(colors.mean(axis=1)<168)&(grain<46))
        cid=cam["cam_key"]
        eye=-np.asarray(cam["r_cw"]).T@cam["t_cw"]
        self.eyes[cid]=eye
        self.rows.append((cid,selected,level[selected],colors[selected],amber[selected],grain[selected]))

    def finish(self):
        from scipy.ndimage import label
        if self.keep is None or len(self.rows)<3:
            return
        votes={}
        eyes=np.asarray([self.eyes[row[0]] for row in self.rows])
        for j,(name,ids,z,rgb,amber,spread) in enumerate(self.rows):
            for idx,h,c,l,s in zip(ids,z,rgb,amber,spread):
                votes.setdefault(int(idx),[]).append([j,h,*c,l,s])
        good=[]
        mask=np.zeros_like(self.keep)
        width=mask.shape[1]
        for idx,readings in sorted(votes.items()):
            if len(readings)<3:
                continue
            a=np.asarray(readings)
            m=np.median(a,axis=0)
            # Drop cast shadows, moving shadows from branches, and patches at a
            # height discontinuity. Keep a common surface seen by separate eyes.
            ok=((abs(a[:,1]-m[1])<.22)&(np.max(abs(a[:,2:5]-m[2:5]),axis=1)<27.)
                &(abs(a[:,5]-m[5])<.32))
            if ok.sum()<max(3,.56*len(a)):
                continue
            ids=a[ok,0].astype(int)
            loc=eyes[ids]
            if np.max(np.ptp(loc,axis=0))<2.:
                continue
            z,r,g,b,l,s=np.median(a[ok,1:],axis=0)
            x,d=idx%width,idx//width
            mask[d,x]=True
            good.append([x,d,round(float(z),2),round(float(r)),round(float(g)),round(float(b)),
                         round(float(l),2),round(float(s),1),ids.tolist()])
        if len(good)<16:
            return
        marked,count=label(mask)
        sizes=np.bincount(marked.ravel())
        kept=[q for q in good if sizes[marked[q[1],q[0]]]>=9]
        if len(kept)<16:
            return
        return dict(base=self.base.tolist(),cell_m=1.,shape=list(mask.shape),
                    cameras=[r[0]for r in self.rows],cells=kept,
                    columns=["x","z","elevation","r","g","b","amber","spread","view_ids"],
                    inferred=["leaf_positions","roughness","shaded_tones","subcell_texture"])


def apply(ground,rough,bounds,record):
    """Synthesize only in repeatedly measured cells. Do not transfer silhouettes."""
    if not record:
        return
    h,w=ground.shape[:2]
    x0,x1,z0,z1=bounds
    base_x,base_z=record["base"]
    field=np.zeros((*record["shape"],6),np.float32)
    for x,d,height,r,g,b,dry,spread,views in record["cells"]:
        rgb=np.array([r,g,b],float)
        # Exposure compensation keeps broad chromatic variation but cannot
        # transfer dark shapes from a shadow in one viewing direction.
        norm=np.clip(104.+.23*(rgb.mean()-104.)+dry*7.5,87.,126.)
        target=rgb/np.mean(rgb)*norm
        field[d,x]=[*(.85*target+.15*np.array([114.,116.,73.])),dry,min(27.,spread),1.]
    gx=x0+(np.arange(w,dtype=np.float32)+.5)*(x1-x0)/w-base_x-.5
    gz=z0+(np.arange(h,dtype=np.float32)+.5)*(z1-z0)/h-base_z-.5
    valid=np.where(field[:,:,5]>0)
    xs=np.flatnonzero((gx>=valid[1].min()-1)&(gx<=valid[1].max()+1))
    zs=np.flatnonzero((gz>=valid[0].min()-1)&(gz<=valid[0].max()+1))
    if not len(xs) or not len(zs):
        return
    rng=np.random.default_rng(17051)
    for block in range(zs[0],zs[-1]+1,180):
        rows=slice(block,min(block+180,zs[-1]+1))
        cols=slice(xs[0],xs[-1]+1)
        xx,zz=np.meshgrid(gx[cols],gz[rows])
        data=cv2.remap(field,xx,zz,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        mask=data[:,:,5]
        vote=data[:,:,:5]/np.maximum(.01,mask[:,:,None])
        dry=vote[:,:,3]
        grain=vote[:,:,4]
        fine=rng.standard_normal(xx.shape,dtype=np.float32)
        tuft=cv2.GaussianBlur(fine,(5,5),.76)
        roughness=cv2.GaussianBlur(fine,(7,7),1.47)
        weight=np.clip((mask-.10)*1.24,0.,1.)*.90
        layer=ground[rows,cols].astype(np.float32)
        # A narrow constructed path can run through a metre of green ground.
        # Retain the original material at genuinely achromatic pavement pixels.
        colour=np.max(layer[:,:,:2],axis=2)-layer[:,:,2]
        weight*=np.clip((colour-4.)/17.,0.,1.)
        crinkle=(.50*fine+1.1*tuft+1.35*roughness)*np.clip(5.+.51*grain,7.,19.)
        detail=vote[:,:,:3]+crinkle[:,:,None]
        spots=rng.random(xx.shape,dtype=np.float32)
        specks=spots<np.maximum(0.,.019*(grain-6.)+.32*dry)
        hue=np.where(specks[:,:,None],np.array([39.,20.,-2.]),np.array([-3.,-.7,1.]))
        detail+=hue
        ground[rows,cols]=np.clip(layer+weight[:,:,None]*(detail-layer),0.,255.).astype(np.uint8)
        old=rough[rows,cols].astype(float)
        rough[rows,cols]=np.clip(old+weight*(227.-12.*dry+8.*tuft-old),128.,249.).astype(np.uint8)

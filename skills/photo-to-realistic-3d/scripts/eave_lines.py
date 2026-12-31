"""Find long, parallel eave edges after rectifying a planar roof to metric coordinates."""
import math

import cv2
import numpy as np
from shapely.geometry import Polygon

from projection import iou, project


def outline_candidates(b,cam,gray):
    from layout_fit import rectangle, plan_params
    if b['ridge_rise']>.05:
        return []
    old=np.array(b['footprint_xz'])
    center,extents,t0=plan_params(old)
    # Orthorectify an enlarged boundary neighbourhood and move only edges with sustained support.
    y=b["points_3d"][0][1]
    observations=[]
    for turn in (0.,-6.,6.,-12.,12.,-18.,18.):
        theta=t0+math.radians(turn)
        planes=rectangle(center,extents,theta)
        pix,z=project(np.column_stack([planes[:,0],np.full(4,y),planes[:,1]]),cam)
        scale=min(10.,np.linalg.norm(pix[1]-pix[0])/extents[0],np.linalg.norm(pix[2]-pix[1])/extents[1])
        if (scale<1.8 or z.min()<=1 or pix[:,0].min()<0 or pix[:,1].min()<0 or
                pix[:,0].max()>=gray.shape[1] or pix[:,1].max()>=gray.shape[0]):
            continue
        spans=np.rint(extents*scale).astype(int)
        pad=np.maximum(4,np.rint(np.minimum(extents*.45,4.)*scale).astype(int))
        wh=spans+2*pad
        dst=np.float32([pad,[pad[0]+spans[0],pad[1]],pad+spans,[pad[0],pad[1]+spans[1]]])
        mat=cv2.getPerspectiveTransform(pix.astype('float32'),dst)
        im=cv2.warpPerspective(gray,mat,tuple(wh),borderMode=cv2.BORDER_REFLECT101)
        sm=cv2.GaussianBlur(im,(3,3),.7)
        dx=cv2.Sobel(sm,cv2.CV_32F,1,0)
        dy=cv2.Sobel(sm,cv2.CV_32F,0,1)
        norm=np.maximum(np.hypot(dx,dy),52.)
        all_scores=[]; found=[]
        for j,grad in enumerate([dx,dy]):
            aligned=(grad/norm)**4
            view=aligned if j==0 else aligned.T
            m=pad[1-j]+round(.14*spans[1-j])
            band=cv2.dilate(view,np.ones((1,3),np.uint8))[m:view.shape[0]-m]
            axis=band.mean(axis=0)
            picks=[]
            for lo,hi,target in [(0,pad[j]+int(.19*spans[j]),pad[j]),(pad[j]+int(.81*spans[j]),wh[j]-1,pad[j]+spans[j])]:
                selection=axis[lo:hi]-.10*np.abs(np.arange(lo,hi)-target)/pad[j]
                if not len(selection):break
                best=selection.argmax()+lo
                all_scores.append(float(selection[best-lo]))
                if axis[best] < .40:best=target
                picks.append((best-target)/scale)
            if len(picks)<2:break
            found.append(picks)
        if len(found)!=2:continue
        basis=np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
        found=np.array(found)
        shift=found.mean(axis=1)@basis
        dims=extents+found[:,1]-found[:,0]
        if np.min(dims)<3.1:continue
        p=rectangle(center+shift,dims,theta)
        coverage=np.mean(all_scores)
        score=coverage-.0018*abs(turn)-.2*(1.-iou(Polygon(old),Polygon(p)))
        if sum(g>.44 for g in all_scores)>=2:observations.append((score,p))
    return sorted(observations,key=lambda x:-x[0])


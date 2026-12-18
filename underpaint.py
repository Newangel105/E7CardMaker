"""An editable, solid face underpainting anchored to the observed jaw."""
import math
import numpy as np
from fit import GEOM,card,RGB

def blend(color):
    # Find a close opaque palette base plus up to two tints.
    origin=RGB[:,None];diff=RGB[None]-origin
    f=np.round(np.clip(((color-origin)*diff).sum(-1)/((diff*diff).sum(-1)+1e-8),0.,1.),2)
    positions=origin+diff*f[...,None]
    line=RGB[None,None]-positions[:,:,None]
    g=np.round(np.clip(((color-positions[:,:,None])*line).sum(-1)/((line*line).sum(-1)+1e-8),0.,1.),2)
    cost=((color-positions[:,:,None]-line*g[...,None])**2).sum(-1)
    cost+=.00006*((g>0).astype(float)+(f[...,None]>0))
    # Stable tints start near the local color. Complementary, high-contrast
    # mixes can leave a bright colored rim in the antialiased boundary.
    cost+=.003*((RGB[:,None,None]-color)**2).sum(-1)
    cost+=.001*((positions[:,:,None]-color)**2).sum(-1)
    from fit import ALLOWED  # E7_GREY narrows it
    cost=np.where(ALLOWED[:,None,None]&ALLOWED[None,:,None]&ALLOWED[None,None,:],cost,np.inf)
    i,j,k=np.unravel_index(cost.argmin(),cost.shape)
    result=[]
    for ix,a in [(i,1.),(j,f[i,j]),(k,g[i,j,k])]:
        if a>=.995:result=[]
        if a>.005:result.append((card.PALETTE[ix],round(float(a),2)))
    return result

def face_base(plan,search):
    if plan.p is None or min(plan.visibility)<.36:return []
    w=search.w;h=search.h
    pts=plan.p[:,:2]*[w,h]
    mid=pts[11:23].mean(0);chin=pts[2]
    dx,dy=pts[17:23].mean(0)-pts[11:17].mean(0)
    angle=math.atan2(dy,dx)
    a=math.cos(angle);b=math.sin(angle)
    span=math.hypot(dx,dy)
    dist=np.dot(chin-mid,[-b,a])
    if not (.45*span<dist<1.98*span) or span<.10*w:return []
    center=mid+.20*(chin-mid)
    if not (0<center[0]<w and 0<center[1]<h):return []
    y,x=np.mgrid[:h,:w]+.5
    u=(x-center[0])*a+(y-center[1])*b
    v=-(x-center[0])*b+(y-center[1])*a
    sample=((u/(.51*span))**2+((v-.17*dist)/(.235*dist))**2<1)
    if sample.sum()<12:return []
    color=np.median(search.ref[sample],axis=0)
    # Use robust loss so hair strands, eyes and lips can occlude the base later.
    e=np.minimum(.045,((search.ref-color)**2).sum(-1))
    reward=.025-e
    best=0;dims=None
    for rx in (.73,.82,.91,1.02):
        for ry in (.69,.78,.86):
            region=(u/(rx*span))**2+(v/(ry*dist))**2<=1
            score=float(np.sum(reward[region]))
            if score>best:best=score;dims=rx*span,ry*dist
    if not dims:return []
    ew,eh=dims
    layer=dict(type='circle',x=float(center[0]/w),y=float(center[1]/h),
               width=float(np.clip(ew/(2*GEOM[0][2]*w),10/378,680/378)),
               height=float(np.clip(eh/(2*GEOM[0][3]*h),10/558,1004/558)),
               rotation=math.degrees(angle)%360)
    return [dict(layer,color=c,opacity=o) for c,o in blend(color)]

"""Fit visible arcs against a flat exterior color, taking foreground overlap into account."""
import numpy as np
from PIL import Image,ImageFilter
from fit import layer_dict,alpha_tile,RGB,card
from planes import ellipse_rows,paint

def rim(im):
    w,h=210,310
    thumb=im.resize((w,h),Image.Resampling.BOX)
    z=np.asarray(thumb,'f')/255
    base=np.array([z[0,0],z[0,-1],z[-1,0],z[-1,-1]])
    best=None
    for b in base:
        hit=np.linalg.norm(z-b,axis=2)<.028
        border=[hit[0].mean(),hit[-1].mean(),hit[:,0].mean(),hit[:,-1].mean()]
        gain=max(border)/(1.+10*hit.mean())
        if gain<.28 or hit.mean()<.012:continue
        if best is None or best[0]<gain:best=(gain,b,hit)
    if best is None:return
    _,b,hit=best
    # Keep only runs connected directly to the outer edge.
    connected=np.zeros_like(hit)
    for k in (0,1):
        for rev in (False,True):
            a=np.flip(hit,k) if rev else hit
            side=np.logical_and.accumulate(a,axis=k)
            connected|=np.flip(side,k) if rev else side
    edge=np.zeros_like(hit)
    for axis in (0,1):
        for d in (-1,1):
            t=np.roll(connected,d,axis)
            if axis:t[:,0 if d==1 else -1]=False
            else:t[0 if d==1 else -1,:]=False
            edge|=(~connected)&t
    if edge.sum()<.46*w:return
    y,x=np.nonzero(edge)
    # Determine the expected color just inside the contour, clear of the line itself.
    interior=np.asarray(Image.fromarray(np.uint8(connected)*255).filter(ImageFilter.MaxFilter(19)))>0
    inner=np.asarray(Image.fromarray(np.uint8(connected)*255).filter(ImageFilter.MaxFilter(11)))==0
    vals=z[interior&inner]
    if len(vals)<10:return
    color=np.median(vals,axis=0)
    # Choose the material color below the highlight, using a local histogram.
    nearby=(np.linalg.norm(z-color,axis=2)<.3)&~connected
    if nearby.sum()>500:
        v=z[nearby]
        q=np.rint(v*21).astype(int);label=q[:,0]*484+q[:,1]*22+q[:,2]
        color=np.median(v[label==np.bincount(label).argmax()],axis=0)
    if np.linalg.norm(color-b)<.145:return
    return z,connected,edge,b,color

def arcs(im,seed=42):
    data=rim(im)
    if data is None:return [],None
    z,bg,edge,b,color=data
    h,w=bg.shape
    rng=np.random.default_rng(seed)
    y,x=np.nonzero(edge)
    # Add nearby interior observations when they agree with the material of the rim.
    same=np.linalg.norm(z-color,axis=-1)<.16
    def candidates():
        # Triplets remain useful where a short arc gives an ill-conditioned unconstrained conic.
        samples=rng.integers(len(x),size=(12000,3))
        angle=rng.uniform(-np.pi/2,np.pi/2,(len(samples),1))
        aspect=rng.uniform(1,2.4,angle.shape)
        cs=np.cos(angle);sn=np.sin(angle)
        xx=x[samples]+.5;yy=y[samples]+.5
        a=(xx*cs+yy*sn)/aspect;b=(-xx*sn+yy*cs)
        p=a[:,1:]-a[:,:1];q=b[:,1:]-b[:,:1]
        t=.5*((a[:,1:]**2+b[:,1:]**2)-(a[:,:1]**2+b[:,:1]**2))
        d=p[:,0]*q[:,1]-p[:,1]*q[:,0]+1e-12
        u=((t[:,0]*q[:,1]-t[:,1]*q[:,0])/d)[:,None]
        v=((t[:,1]*p[:,0]-t[:,0]*p[:,1])/d)[:,None]
        rr=np.hypot(u-a[:,:1],v-b[:,:1])
        cx=u*aspect*cs-v*sn;cy=u*aspect*sn+v*cs
        valid=(cx>0)&(cx<w)&(cy>0)&(cy<h)&(rr>w*.16)&(rr*aspect<w*.89)
        for i in np.flatnonzero(valid)[:3600]:
            yield [cx[i,0],cy[i,0],2*rr[i,0]*aspect[i,0],2*rr[i,0],angle[i,0],0,0,0,0,0,0]
        for _ in range(5):
            yield from ellipse_rows(edge,~bg,1350,rng)
        for _ in range(4):
            yield from ellipse_rows(same,same,1000,rng)
    rows=np.asarray(list(candidates()))
    if rows.size==0:return [],None
    def distance(xx,yy):
        u=xx[None,:]+.5-rows[:,0,None];v=yy[None,:]+.5-rows[:,1,None]
        c=np.cos(rows[:,4,None]);s=np.sin(rows[:,4,None])
        a=rows[:,2,None]*.5;b=rows[:,3,None]*.5
        p=(u*c+v*s)/a;q=(-u*s+v*c)/b
        return (np.hypot(p,q)-1.)/np.maximum(np.hypot(p/a,q/b),.001)
    # Forbid protrusion over the verified background and favor long supported arcs.
    delta=distance(x,y)
    contact=np.exp(-((delta+.45)/1.4)**2)
    extra=np.maximum(0,-delta-1.6).clip(0,8).sum(1)
    iy,ix=np.nonzero(bg)
    idx=rng.choice(len(ix),size=min(360,len(ix)),replace=False)
    spill=(distance(ix[idx],iy[idx])<-.88).sum(1)*len(ix)/len(idx)
    depth=np.minimum(rows[:,2],rows[:,3])
    covered=np.zeros(len(x),bool)
    ls=paint(dict(type='square',x=.5,y=.5,width=1.04,height=1.04,rotation=0),b,True)
    accepted=0
    pairs=[]
    for _ in range(4):
        value=contact[:,~covered].sum(1)-.50*extra-.76*spill
        value*=np.minimum(1.,depth/(.38*w))
        k=int(np.argmax(value))
        if value[k]<.12*w:break
        covered|=np.abs(delta[k]+.45)<2.1
        layer=layer_dict(rows[k],w,h)
        # Pair a narrow rim with an opaque inset when the reference has a dark edge.
        group=[]
        at=(np.abs(delta[k]+.45)<2.1)
        if at.sum()>8:
            u=x[at];v=y[at]
            shade=np.asarray(im.resize((w,h),Image.Resampling.BOX).convert('L').filter(ImageFilter.MinFilter(5)),'f')/255
            dark=float(np.median(shade[v,u]))
            strength=round(float(np.clip((color.mean()-dark)/max(.05,color.mean()),0,.62)),2)
            if strength>.075:
                group.append(dict(layer,color='#000000',opacity=strength))
                layer.update(width=max(10/378,layer['width']-1.7/w),height=max(10/558,layer['height']-1.7/h))
        group.extend(paint(layer,color,True));accepted+=1
        pairs.append(group)
        if covered.mean()>.98:break
    if not accepted or covered.mean()<.74:return [],None
    # Also protect adjacent interior pixels. The rest can be carved freely by later forms.
    mask=np.asarray(Image.fromarray(edge.astype('uint8')*255).filter(ImageFilter.MaxFilter(13)),'f')/255
    for pair in reversed(pairs):ls.extend(pair)
    return ls,np.maximum(mask,bg.astype('f'))

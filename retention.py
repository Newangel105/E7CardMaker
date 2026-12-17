"""Lightweight learned layer ranking. The native renderer checks all proposals."""
import numpy as np
from pathlib import Path
import json
from functools import lru_cache

MODEL=Path(__file__).parent/'models/layer-retention-v1.json'
def describe(before,delta,region,masks):
    # Residual when present and visible contribution to the composite.
    e=before;d=delta
    strength=np.max(abs(d),axis=2)
    s=float(strength.sum())+1.e-8
    energy=float(np.sum(d*d))+1.e-8
    old=float(np.sum(abs(e)*strength[...,None]))
    new=float(np.sum(abs(e-d)*strength[...,None]))
    total=float(np.sum(d*e))
    feat=[(new-old)/(new+old+1.e-8),np.clip(1.-2*total/energy,-3.,3.),
          np.log1p(energy),np.log1p(s),np.sqrt(energy/s),float(strength.max())]
    for k in ['features','face','structure','edge','contour']:
        feat.append(float((strength*masks[k][region]).sum())/s)
    # Error changes across the visible boundary, including the perimeter of the tile.
    prev=after=power=0.
    for axis in (0,1):
        a=np.diff(d,axis=axis);b=np.diff(e,axis=axis)
        mass=np.max(abs(a),axis=2)
        prev+=float((abs(b).sum(-1)*mass).sum())
        after+=float((abs(b-a).sum(-1)*mass).sum())
        power+=float(mass.sum())
    feat.extend([(after-prev)/(after+prev+1e-8),power/s])
    return feat
@lru_cache(maxsize=1)
def params():
    if not MODEL.is_file():return None
    data=json.loads(MODEL.read_text(encoding='utf-8'))
    return tuple(np.asarray(data[k],dtype='f') for k in ['center','scale','w','b','v','c'])
def infer(arr,weights):
    mu,scale,w,b,v,c=weights
    x=np.clip((np.asarray(arr,'f')-mu)/scale,-5,5)
    z=np.tanh(x@w+b)@v+c
    return 1/(1+np.exp(-np.clip(z,-25.,25.)))
def score(ls,target,plan,training=False):
    from fit import GROUND,alpha_tile
    if not training and params() is None:return None
    buf=[]
    canvas=np.empty_like(target);canvas[:]=GROUND
    for layer in ls:
        r,a,c=alpha_tile(layer,target.shape[1],target.shape[0])
        delta=a[...,None]*(c-canvas[r])
        canvas[r]+=delta;buf.append((r,a,delta))
    err=canvas-target
    m=plan.masks(target.shape[1])
    t=np.ones(target.shape[:2],'f')
    rows=[]
    for r,a,d in reversed(buf):
        delta=t[r][...,None]*d
        rows.append(describe(err[r],delta,r,m))
        t[r]*=1-a
    if training:return np.array(rows[::-1],'f')
    return infer(rows[::-1],params())


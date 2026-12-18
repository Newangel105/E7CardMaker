"""Visible edge cleanup using exact native alpha masks and a joint RGB / edge objective."""
import numpy as np
from fit import KIT,render,alpha_tile,apply,GROUND,RGB,card,ALLOWED

def fields(target,weights,skin=None):
    y,x=target.shape[:2]
    base=np.sqrt(weights/weights.mean()).astype('f')
    terms=[]
    for axis in (0,1):
        for d in (1,4):
            i=(slice(d,None),slice(None)) if axis==0 else (slice(None),slice(d,None))
            j=(slice(None,-d),slice(None)) if axis==0 else (slice(None),slice(None,-d))
            jump=np.linalg.norm(target[i]-target[j],axis=2)
            smooth=np.clip(1.-jump/(.105 if d==1 else .135),0.,1.)**2
            q=np.minimum(base[i],base[j])
            protected=0. if skin is None else np.minimum(skin[i],skin[j])
            w=q*(.45+smooth*((5.8 if d==1 else 2.)+18*protected))
            terms.append((axis,d,w))
    return base,terms

def edge_loss(out,target,field):
    base,terms=field
    err=out-target
    total=(base*(err**2).sum(2)).sum()
    for axis,d,w in terms:
        a,b=(err[d:],err[:-d]) if axis==0 else (err[:,d:],err[:,:-d])
        total+=np.sum(w*((a-b)**2).sum(2))
    return float(total/base.size)

def solve(layers,target,field,frozen=0):
    """Solve all 26 palette options and their opacity against the visible stack.
    Horizontal and vertical differences penalize cutting through an unbroken surface."""
    base,terms=field
    h,w=base.shape
    canvas=np.empty_like(target);canvas[:]=GROUND
    tiles=[];old=[]
    for i,layer in enumerate(layers):
        tile=alpha_tile(layer,w,h)
        r,a,c=tile
        yy,xx=r
        box=(slice(max(0,yy.start-4),min(h,yy.stop+4)),slice(max(0,xx.start-4),min(w,xx.stop+4)))
        old.append(canvas[box].copy())
        tiles.append((box,r,a,c))
        apply(canvas,tile)
    T=np.ones((h,w),'f');acc=np.zeros_like(canvas)
    norm=(RGB*RGB).sum(1)
    result=[]
    for i in reversed(range(len(layers))):
        box,r,a,c=tiles[i]
        layer=layers[i]
        if i>=frozen:
            bg=old[i]
            e=target[box]-acc[box]-T[box][...,None]*bg
            v=np.zeros_like(T[box])
            ay=r[0].start-box[0].start;ax=r[1].start-box[1].start
            v[ay:ay+a.shape[0],ax:ax+a.shape[1]]=a/layer['opacity']
            v*=T[box];b=v[...,None]*bg
            def products(a,b,e,t):
                if not a.size:return np.zeros(26)
                # (a*c-b) is the change for alpha=1 and a palette triplet c.
                t=t.ravel();a=a.ravel();b=b.reshape(-1,3);e=e.reshape(-1,3)
                ta=t*a
                return RGB@(ta@e)-np.sum(t*np.einsum('ij,ij->i',e,b)),(ta@a)*norm-2*(RGB@(ta@b))+np.sum(t*np.einsum('ij,ij->i',b,b))
            num,den=products(v,b,e,base[box])
            for axis,d,weights in terms:
                if v.shape[axis]<=d:continue
                if axis==0:
                    def delta(f):return f[d:]-f[:-d]
                    ww=weights[box[0].start:box[0].stop-d,box[1]]
                else:
                    def delta(f):return f[:,d:]-f[:,:-d]
                    ww=weights[box[0],box[1].start:box[1].stop-d]
                u,z=products(delta(v),delta(b),delta(e),ww)
                num+=u;den+=z
            den=np.maximum(den,1e-6)
            opacity=np.clip(np.round(num/den,2),0.,1.)
            gain=np.where(ALLOWED,opacity*(2*num-opacity*den),-np.inf)  # E7_GREY narrows ALLOWED
            pick=int(gain.argmax())
            if i>0 and gain[pick]<.00012:continue
            if gain[pick]>0 and opacity[pick]>.005:
                op=round(float(opacity[pick]),2)
                a=a*(op/layer['opacity'])
                c=RGB[pick]
                layer=dict(layer,color=card.PALETTE[pick],opacity=op)
        result.append(layer)
        acc[r]+=(T[r]*a)[...,None]*c
        T[r]*=1-a
    return result[::-1]


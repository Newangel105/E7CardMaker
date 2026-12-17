"""Review unwanted boundaries on smooth material while preserving genuine edges."""
import numpy as np
from PIL import Image,ImageFilter
from fit import KIT,render,card,RGB,alpha_tile,GROUND,setup
from polish import solve
from economy import cost

W,H=378,558

def _gradient(z):
    y,x=np.gradient(z,axis=(0,1))
    return np.sqrt(np.einsum('ijk,ijk->ij',x,x)+np.einsum('ijk,ijk->ij',y,y))
def _smooth(z):
    grad=_gradient(z)
    proxy=Image.fromarray(np.uint8(np.clip(grad*720,0,255)))
    band=np.asarray(proxy.filter(ImageFilter.MaxFilter(5)),'f')/255
    return np.exp(-14*band)
def _stack(layers):
    return render.render(layers,KIT/'shapes',(W,H))
def _visible(layers):
    # Color changes in occluded parts can have no impact on the final card.
    T=np.ones((H,W),'f');records=[]
    for i in reversed(range(len(layers))):
        r,a,c=alpha_tile(layers[i],W,H)
        records.append((i,r,T[r]*a,a,c))
        T[r]*=1.-a
    return records[::-1]
def _groups(layers,ref,smooth):
    # Group matching paint only where two overlays touch in the visible image.
    records=_visible(layers)
    candidates={}
    for i,r,v,a,c in records:
        if i==0 or v.sum()<45 or v.sum()>.17*W*H:continue
        if layers[i]['opacity']<.35:continue
        weights=v*smooth[r]
        if weights.sum()<.27*v.sum():continue
        keep=(weights>.18)
        if keep.sum()<20:continue
        tone=np.median(ref[r][keep],axis=0)
        diff=np.max(abs(ref[r]-tone),axis=2)
        if (weights*(diff<.07)).sum()<.68*weights.sum():continue
        candidates[i]=tone
    edges=[]
    for i in candidates:
        _,r,v,a,_=records[i]
        for j in candidates:
            if j<=i or layers[i]['color']!=layers[j]['color']:continue
            if np.linalg.norm(candidates[i]-candidates[j])>.10:continue
            _,p,w,b,_=records[j]
            y0=max(r[0].start,p[0].start);y1=min(r[0].stop,p[0].stop)
            x0=max(r[1].start,p[1].start);x1=min(r[1].stop,p[1].stop)
            if y0>=y1 or x0>=x1:continue
            va=v[y0-r[0].start:y1-r[0].start,x0-r[1].start:x1-r[1].start]
            vb=w[y0-p[0].start:y1-p[0].start,x0-p[1].start:x1-p[1].start]
            overlap=(va*vb*smooth[y0:y1,x0:x1]).sum()
            if overlap>4:edges.append((i,j,float(overlap)))
    sets=[]
    for i,j,amount in edges:
        ids={i,j};score=amount
        for old in sets[:]:
            if old[0]&ids:
                sets.remove(old);ids|=old[0];score+=old[1]
        sets.append((ids,score))
    for ids,gain in sorted(sets,key=lambda q:-q[1])[:12]:
        mask=np.zeros((H,W),'f')
        for k in ids:
            _,r,v,a,_=records[k]
            mask[r]+=v
        y,x=np.where(mask>.05)
        if len(y)<150:continue
        box=max(0,int(y.min())-3),min(H,int(y.max())+4),max(0,int(x.min())-3),min(W,int(x.max())+4)
        if (box[1]-box[0])*(box[3]-box[2])>.125*W*H:continue
        yield sorted(ids),box,mask
def _unify(layers,ids,box,mask,ref,smooth):
    # Composite a common tint over opaque subshapes. The true paint below and
    # all foreground attenuation are included when solving palette and opacity.
    y0,y1,x0,x1=box
    trial=[dict(l,opacity=1.) if i in ids else l for i,l in enumerate(layers)]
    n=ids[-1]+1
    old=_stack(trial[:n]);out=_stack(trial)
    trans=np.ones((H,W),'f')
    for l in trial[n:]:
        r,a,_=alpha_tile(l,W,H)
        trans[r]*=1.-a
    tint=dict(type='square',color='#000000',x=(x0+x1)/(2*W),y=(y0+y1)/(2*H),width=max(x1-x0,10)/W,
        height=max(y1-y0,10)/H,rotation=0.,opacity=1.)
    r,a,_=alpha_tile(tint,W,H)
    weights=2.+smooth[r]*mask[r]*1.5
    dt=ref[r]-out[r]
    t=a*trans[r]
    best=0;winner=None
    for c,code in zip(RGB,card.PALETTE):
        direction=(c-old[r])*t[...,None]
        k=float(np.sum(weights*np.einsum('ijk,ijk->ij',dt,direction)))
        q=float(np.sum(weights*np.einsum('ijk,ijk->ij',direction,direction)))
        op=round(min(.55,max(0.,k/max(q,1e-8))),2)
        gain=op*(2*k-q*op)
        if gain>best:best=gain;winner=dict(tint,color=code,opacity=op)
    if winner is None:return
    return trial[:n]+[winner]+trial[n:]
def _trim(trial,ids,box,ref):
    # Refit the contour of each opaque piece against the actual materials under
    # and over it. In an overlap, only the visible outer edge affects this fit.
    from planes import BlockSearch
    from fit import unpack,layer_dict,apply
    s=BlockSearch(Image.new('RGB',(W,H)),W,None,np.random.default_rng(815),0,None)
    s.img=np.zeros_like(ref)
    y0,y1,x0,x1=box
    window=np.zeros((H,W),bool);window[y0:y1,x0:x1]=True
    tiles=[alpha_tile(l,W,H) for l in trial]
    trial=list(trial)
    for i in reversed(ids):
        under=np.empty_like(ref);under[:]=GROUND
        for t in tiles[:i]:apply(under,t)
        through=np.ones((H,W),'f')
        over=np.zeros_like(ref)
        for t in reversed(tiles[i+1:]):
            r,a,c=t;over[r]+=(through[r]*a)[...,None]*c
            through[r]*=1.-a
        r,a,c=tiles[i]
        direction=(c-under)*through[...,None]
        err=ref-(under*through[...,None]+over)
        den=np.einsum('ijk,ijk->ij',direction,direction)
        dot=np.einsum('ijk,ijk->ij',direction,err)
        def value(t):
            r,a,_=t
            return float(np.sum(a*(2*dot[r]-a*den[r])))
        old=value(tiles[i])
        if old<=0:continue
        desired=np.where(window,np.clip(dot/np.maximum(den,1e-6),0.,1.1),0.)
        s.ref=np.ascontiguousarray(np.repeat(desired[...,None],3,axis=2),'f')
        s.weights=np.ascontiguousarray(den,'f')
        rows=s.candidates()
        if not len(rows):continue
        rows=np.vstack([s.score([unpack(trial[i],W,H)]),rows[np.argsort(-rows[:,8])[:5]]])
        for row in s.refine(rows,14,12,.14):
            candidate=dict(layer_dict(row,W,H),color=trial[i]['color'],opacity=1.)
            t=alpha_tile(candidate,W,H)
            gain=value(t)
            if gain>old*1.001:
                old=gain;trial[i]=candidate;tiles[i]=t
    return trial

def _spare(layers,ref,avoid,sm):
    # Find a slot with negligible impact on the complete render.
    records=_visible(layers)
    base=np.empty_like(ref);base[:]=GROUND
    img=_stack(layers)
    weighted=1.+sm*2.
    costs=[]
    for i,r,v,a,c in records:
        diff=c-base[r]
        if i and i not in avoid:
            residual=img[r]-ref[r]
            d=v[...,None]*diff
            gain=np.sum(weighted[r]*np.einsum('ijk,ijk->ij',d,d-2*residual))
            importance=float(np.max(abs(d)))
            if gain<0 or importance<.15:
                costs.append((float(gain)+.12*importance,i))
        base[r]+=a[...,None]*diff
    return sorted(costs)
def revise(plan,layers):
    ref,_=setup(plan.target,W,None)
    smooth=_smooth(ref)*plan.groups['guide'].clip(.1,1.5)
    objective=cost(ref,plan)
    def score(ls):
        z=_stack(ls)
        e=(z-ref)*255
        patches=float((smooth*np.mean(abs(e),axis=2)).sum()/max(1.,smooth.sum()))
        seams=float((smooth*_gradient(z)*255).sum()/max(1.,smooth.sum()))
        protected=plan.groups['features']
        face=float(np.sum(protected*np.mean(abs(e),axis=2))/max(1.,protected.sum()))
        value=objective(z)
        return dict(material_mae=patches,seam_energy=seams,feature_mae=face,cost=value,
                    joint=value+.003*patches+.0075*seams)
    baseline=score(layers)
    best=baseline
    report=dict(before=baseline,actions=[])
    kept=list(layers)
    def accept(ls,action):
        nonlocal kept,best
        if not ls or len(ls)>len(layers):return False
        measures=score(ls)
        if measures['cost']>baseline['cost']*1.003+1e-7:return False
        if measures['feature_mae']>baseline['feature_mae']+.015:return False
        if measures['material_mae']>best['material_mae']+.001:return False
        if measures['seam_energy']>best['seam_energy']+.001:return False
        if measures['joint']>=best['joint']-1e-7:return False
        kept=ls;best=measures;report['actions'].append(action)
        return True
    for ids,box,mask in _groups(kept,ref,smooth):
        trial=_unify(kept,ids,box,mask,ref,smooth)
        if not trial:continue
        trial=_trim(trial,ids,box,ref)
        candidates=_spare(kept,ref,set(ids),smooth)
        for _,k in candidates[:2]:
            index=k+(k>ids[-1])
            proposed=trial[:index]+trial[index+1:]
            if accept(proposed,dict(operation='unify tint',layers=[i+1 for i in ids],replaced=k+1)):break
        if best!=baseline:break
    report['after']=best
    return kept,report


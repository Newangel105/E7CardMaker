"""Prototype. Heal a visibly overlapped patch of scene paint without adding a layer.

Only considers a confirmed two-square backdrop. A tiny edge glint or an invisible
layer may be replaced by a same-geometry tint that recreates the backdrop in a
gap. Nearby scene patches may move a few pixels. Judge the actual composite
against the source subject and the requested flat scene at two resolutions.
"""
import numpy as np
from PIL import Image,ImageFilter
from fit import GROUND,RGB,alpha_tile,apply,card
from common import native,as_card

W,H=378,558


def _rgb(layer):
    return RGB[card.PALETTE.index(layer['color'].lower())]


def _expand(mask, width):
    return np.asarray(Image.fromarray(np.uint8(mask)).filter(ImageFilter.MaxFilter(width)))>0


def _nominate(ls,tiles,bg,r,protect,aim,locked):
    """Where would a solid scene shape help more than an extra translucent patch?"""
    canvas=np.empty_like(aim)
    canvas[:]=GROUND
    under=[]
    for tile in tiles:
        under.append(canvas[tile[0]].copy())
        apply(canvas,tile)
    T=np.ones_like(r)
    donors=[]
    patches=[]
    for i in reversed(range(locked,len(ls))):
        l=ls[i]
        s,a,c=tiles[i]
        v=a*T[s]
        T[s]*=1.-a
        mass=float(v.sum())
        if a.size>W*H*.35 or l['type']=='glow':
            continue
        change=v[...,None]*(c-under[i])
        if (np.max(abs(change),axis=2)*protect[s]).max()>.02:
            continue
        err=canvas[s]-aim[s]
        if mass<35.:
            # At the outer border, tiny white glints in a coloured scene can
            # masquerade as patches of white sky. Keep interior highlights.
            edge=((s[0].start==0 and v[0].sum()>0) or (s[0].stop==H and v[-1].sum()>0)
                  or (s[1].start==0 and v[:,0].sum()>0) or (s[1].stop==W and v[:,-1].sum()>0))
            if abs(change).max()<.01 or (c.min()>.98 and edge and (v>.08).sum()<=40):
                cost=float((abs(err-change)-abs(err)).sum()/3)
                donors.append((cost,i))
            continue
        if l['opacity']>=.98 or float(np.sum(v*(r[s]<.1)))<.7*mass:
            continue
        # Assess a virtual exact opaque fill first. Its visible contribution
        # includes every other layer through the same transmittance.
        replacement=(v/l['opacity'])[...,None]*(bg-under[i])
        gain=(abs(err)-abs(err-change+replacement)).mean(2)
        benefit=float(np.sum(gain*(1+2*r[s])))
        patches.append((benefit,i))
    return sorted(donors),sorted(patches,reverse=True)


def _search(ls,tiles,k,n,aim,r):
    """Fit the same patch or a close native geometry, including the actual tint."""
    base=np.empty_like(aim)
    base[:]=GROUND
    for tile in tiles[:k]:
        apply(base,tile)
    m=base.copy()
    T=np.ones_like(r)
    for tile in tiles[k+n:]:
        apply(m,tile)
        s,a,_=tile
        T[s]*=1-a
    low=abs(m-aim).mean(2)
    l=ls[k]
    if n==2:
        tint=_rgb(ls[k+1])
        ta=ls[k+1]['opacity']
    tried=0
    def score(p,shape):
        nonlocal tried
        x,y,w,h,ang,op=map(float,p)
        if not (10<=w<=680 and 10<=h<=1004 and 0<=x<=W and 0<=y<=H and 1<=op<=100):
            return -1e20,None
        tried+=1
        prop=dict(l,x=x/W,y=y/H,width=w/W,height=h/H,rotation=ang%360,opacity=1.,type=shape)
        s,a,c=alpha_tile(prop,W,H)
        alpha=a[...,None]
        delta=alpha*(op/100)*(c-base[s])
        if n==2:
            delta+=alpha*ta*(tint-base[s]-delta)
        err=abs(m[s]+delta*T[s][...,None]-aim[s]).mean(2)
        benefit=float(((low[s]-err)*(1+2*r[s])).sum())
        return benefit,dict(prop,opacity=round(op*.01,2))
    seed=np.array([l['x']*W,l['y']*H,l['width']*W,l['height']*H,l['rotation'],l['opacity']*100],dtype='d')
    proposals=[(l['type'],seed)]
    # The pill has large transparent margins vertically. Test alternatives in
    # the same visible extent, never an arbitrary shape somewhere else.
    if l['type']=='pill':
        for shape,scale in [('roundedSquare',.37),('circle',.45),('square',.36)]:
            p=seed.copy()
            p[3]=max(10.,p[3]*scale)
            proposals.append((shape,p))
    best=-1e30
    pick=l
    for shape,p in proposals:
        val,chosen=score(p,shape)
        if chosen is None:
            continue
        for scale in (4.,2.,1.,.5,.25):
            for d in np.eye(6)[:5 if n==2 or scale<1 else 6]:
                for t in (p-scale*d,p+scale*d):
                    x,opt=score(t,shape)
                    if x>val:
                        p,val,chosen=t,x,opt
        if val>best:
            best,pick=val,chosen
    ls[k]=pick
    tiles[k]=alpha_tile(pick,W,H)
    if n==2:
        ls[k+1]=dict(pick,color=ls[k+1]['color'],opacity=ta)
        tiles[k+1]=alpha_tile(ls[k+1],W,H)
    return tried


def _check(ls,trial,target,r,bg,protect,size):
    before=np.asarray(native(ls,size),'f')
    after=np.asarray(native(trial,size),'f')
    src=np.asarray(target.resize(size,Image.Resampling.LANCZOS),'f')
    mask=np.asarray(Image.fromarray(r).resize(size,Image.Resampling.BILINEAR),'f')
    safe=np.asarray(Image.fromarray(np.uint8(protect)).resize(size,Image.Resampling.NEAREST))>0
    core=mask<.1
    old=abs(before-255*bg).mean(2)
    new=abs(after-255*bg).mean(2)
    only=abs(after-src).mean(2)-abs(before-src).mean(2)
    subject=float((only*mask).sum()/max(1.,mask.sum()))
    avg=float((old[core]-new[core]).mean()) if core.any() else 0.
    spill=float(abs(after-before)[safe].max()) if safe.any() else 0.
    return dict(subject_delta=round(subject,5),mean_scene_gain=round(avg,4),protected_max=spill)


def refine(layers,plan,locked=0):
    """Keep the original if pair construction would hurt the character."""
    info=dict(changed=False,tried=0)
    def skip(reason):
        return list(layers),dict(info,reason=reason)
    a=getattr(plan,'character',None) or {}
    if not a.get('uniform_scene') or a.get('R') is None or a.get('P') is None:
        return skip('no flat scene')
    if len(layers)<4 or locked>=len(layers):
        return skip('no mutable scene paint')
    bg=np.asarray(a['bg'],'f')
    r=np.asarray(a['R'],'f')
    if r.shape!=(H,W) or np.ptp(bg)<.15 or (r<.1).mean()<.02:
        return skip('not enough distinct scene')
    # Both backdrop squares must be present in the accepted card.
    u,v=layers[:2]
    if (u['type']!='square' or v['type']!='square' or u['opacity']<1 or v['opacity']>=1
            or any(abs(l['x']-.5)+abs(l['y']-.5)>.001 or min(l['width'],l['height'])<1.01
                   or abs(l['rotation'])>.001 for l in (u,v))
            or abs(_rgb(u)*(1-v['opacity'])+_rgb(v)*v['opacity']-bg).max()>.003):
        return skip('no matching backdrop pair')
    tg=plan.target.convert('RGB')
    ref=np.asarray(tg.resize((W,H),Image.Resampling.LANCZOS),'f')/255
    aim=ref*r[...,None]+bg*(1-r[...,None])
    P=a['P']
    protect=_expand((P[3]+P[4])>.05,5)
    tiles=[alpha_tile(l,W,H) for l in layers]
    donors,patches=_nominate(layers,tiles,bg,r,protect,aim,max(2,locked))
    info.update(donors=len(donors),patches=len(patches))
    if not donors or not patches or patches[0][0]<max(10.,3*donors[0][0]):
        return skip('no economical repair')
    _,donor=donors[0]
    _,k=patches[0]
    # Choose the stronger component as the base to minimise fringe colour.
    first,second,amount=(v,u,1-v['opacity']) if v['opacity']>.5 else (u,v,v['opacity'])
    trial=list(layers)
    trial[k]=dict(layers[k],color=first['color'],opacity=1.)
    trial.insert(k+1,dict(layers[k],color=second['color'],opacity=round(amount,2)))
    trial.pop(donor+int(donor>k))
    index=lambda j:j+int(j>k)-int(j>donor)
    start=index(k)
    patch_mask=np.zeros_like(r,dtype=bool)
    s,alpha,c=tiles[k]
    patch_mask[s]=alpha>.05
    near=_expand(patch_mask,15)
    others=[]
    for _,j in patches[1:]:
        s,alpha,c=tiles[j]
        if np.any((alpha>.05)&near[s]):
            others.append(index(j))
    tiles=[alpha_tile(l,W,H) for l in trial]
    info.update(donor=donor+1,recipient=k+1,neighbours=len(others))
    for j in [start,*others[:3],start]:
        info['tried']+=_search(trial,tiles,j,2 if j==start else 1,aim,r)
    as_card(trial)
    for size in [(W,H),(840,1240)]:
        check=_check(layers,trial,tg,r,bg,protect,size)
        info[str(size[0])]=check
        if check['subject_delta']>.003 or check['mean_scene_gain']<.02 or check['protected_max']>2:
            return skip('protected render')
    return trial,dict(info,changed=True)


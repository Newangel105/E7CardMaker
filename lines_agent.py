"""Evaluate alternate primitive combinations in place, with foreground occlusion."""
from fit import Search,unpack,layer_dict,GEOM,alpha_tile,apply,GROUND,KIT,render
import numpy as np
from PIL import Image
from math import cos,sin,pi
from judging import Judge
from retention import score

def variants(layer,w,h):
    seed=unpack(layer,w,h)
    x,y,a,b,theta=map(float,seed[:5])
    k=int(seed[5])
    ox,oy,sx,sy=GEOM[k]
    cx=x+ox*a*cos(theta)-oy*b*sin(theta)
    cy=y+ox*a*sin(theta)+oy*b*cos(theta)
    yield seed
    for kind in (0,9,10,8,11,3,2):
        u,v,dx,dy=GEOM[kind]
        swap=(sx*a>sy*b)!=(dx>dy)
        ww,hh=(sy*b/dx,sx*a/dy) if swap else (sx*a/dx,sy*b/dy)
        for turn in ([0.,pi] if kind in (9,10,8,3) else [0.]):
            ang=theta+turn+(pi/2 if swap else 0)
            for scale in (.82,1.,1.24):
                W,H=ww*scale,hh*scale
                yield [cx-u*W*cos(ang)+v*H*sin(ang),cy-u*W*sin(ang)-v*H*cos(ang),W,H,ang,kind,0,0,0,0,0]

def revise(plan,ls,judge=None,quality='balanced'):
    if judge is None:judge=Judge(plan)
    w,h=378,558
    target=judge.ref
    groups=plan.groups
    rng=np.random.default_rng(1284)
    s=Search(plan.target,w,None,rng,0,None)
    tiles=[alpha_tile(l,w,h) for l in ls]
    s.load(ls)
    T=np.ones((h,w),'f')
    matches={}
    retained=score(ls,target,plan)
    if retained is None:retained=np.ones(len(ls))*.5
    names=['left','right','brow1','brow2','mouth','nose','hair','contour','fill']
    err=np.linalg.norm(s.img-target,axis=-1)
    for i in reversed(range(len(ls))):
        r,a,c=tiles[i]
        shown=a*T[r];T[r]*=1.-a
        if i==0 or shown.sum()<4 or a.size>.21*w*h or shown.sum()>.085*w*h:continue
        region={k:float((shown*groups[k][r]).sum()/shown.sum()) for k in names[:-1]}
        for k in names[:6]:region[k]*=2.8
        region['contour']*=.53;region['fill']=.33
        name=max(region,key=region.get)
        # Prioritize visible, imperfect parts. The exact test can still keep the original.
        weight=float(((err[r]+.006)*shown).sum()/(shown.sum()**.59))*(1.16-.5*retained[i])
        matches.setdefault(name,[]).append((weight,i))
    items=[];stack=list(ls)
    weights=groups['global_w']*(1.0+.45*groups['structure'])
    s.weights=np.ascontiguousarray(weights,'f')
    def energy(img):
        e=img-target
        color=np.sum(weights*(e*e+.10*np.abs(e)).sum(-1))
        clean=0.
        for axis in (0,1):
            d=np.diff(e,axis=axis)
            clean+=np.sum((d*d+.055*abs(d)).sum(-1)*np.take(weights,range(d.shape[axis]),axis=axis))
        return float(color+1.25*clean),float(clean)
    base_cost,base_lines=energy(s.img)
    used=set()
    # Work in descending stack order so shrinking a group never renumbers lower layers.
    chosen=[]
    for name in names:
        for _,i in sorted(matches.get(name,[]),reverse=True)[:(2 if quality=='fine' else 1)]:
            chosen.append((i,name))
    for i,name in sorted(chosen,reverse=True):
        if i in used or i>=len(stack):continue
        r,a,c=tiles[i];j=i
        # Add an adjacent stroke only when both marks visibly occupy one part.
        if i>1 and i-1 not in used and tiles[i-1][1].size<.2*w*h:
            q,b,_=tiles[i-1]
            dy=min(r[0].stop,q[0].stop)-max(r[0].start,q[0].start)
            dx=min(r[1].stop,q[1].stop)-max(r[1].start,q[1].start)
            if dx>0 and dy>0 and dx*dy>.12*min(a.size,b.size):j=i-1
        under=np.empty_like(target);under[:]=GROUND
        for t in tiles[:j]:apply(under,t)
        through=np.ones((h,w),'f');over=np.zeros_like(target)
        for region,alpha,tint in reversed(tiles[i+1:]):
            over[region]+=(through[region]*alpha)[...,None]*tint
            through[region]*=1.-alpha
        bare=over+under*through[...,None]
        s.prepare(under,target-bare,through)
        rows=s.score([v for l in stack[j:i+1] for v in variants(l,w,h)])
        order=np.argsort(-rows[:,8]);kinds=set();seeds=[]
        for idx in order:
            k=int(rows[idx,5])
            if k in kinds:continue
            kinds.add(k);seeds.append(rows[idx])
            if len(seeds)>=5:break
        elite=s.refine(np.array(seeds),9,11,.10)
        # Compare omission, one optimized curve, alternate shapes and the current group.
        candidates=[[]]+[[layer_dict(row,w,h)] for row in elite[:3] if row[8]>.0001]
        if i>j:candidates.extend([[stack[i]],[stack[j]]])
        best=None;cost=base_cost;edges=base_lines
        for proposal in candidates:
            z=under.copy()
            for l in proposal:apply(z,alpha_tile(l,w,h))
            z=over+through[...,None]*z
            value,lines=energy(z)
            saves=i-j+1-len(proposal)
            if lines>base_lines*(1.0001 if saves else 1.):continue
            if value>base_cost*(1.00005 if saves else 1.):continue
            if abs(value-cost)<.00006*base_cost and best is not None and len(proposal)>=len(best):continue
            if value<cost or (saves and best is None):cost=value;edges=lines;best=proposal
        stats=dict(region=name,first=j+1,last=i+1,proposals=len(candidates)+1,seeds=len(rows),selected='original')
        if best is not None:
            stack[j:i+1]=best;tiles[j:i+1]=[alpha_tile(l,w,h) for l in best]
            used.update([i,j]);base_cost=cost;base_lines=edges
            stats.update(selected=best[0]['type'] if best else 'omit',saved=i-j+1-len(best))
        items.append(stats)
    return stack,dict(comparisons=items,freed=len(ls)-len(stack))


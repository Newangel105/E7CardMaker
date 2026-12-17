"""Preserve boundaries between flat materials and exchange unnecessary shading for structure."""
import numpy as np
from common import native
from materials import uniform_candidates
from fit import Search,RGB,card,render,KIT,setup,infer_wash,alpha_tile,apply
from retention import score
from economy import contributions
from judging import Judge
from critic import hotmap

def donors(plan,ls,target):
    # A model prediction orders tests. A hidden layer has to pass an actual render check.
    learned=score(ls,target,plan)
    if learned is None:learned=np.ones(len(ls))*.5
    rows=contributions(ls,target,plan)
    qualified=[]
    for i,(r,p) in enumerate(zip(rows,learned)):
        l=ls[i]
        if i==0 or (l['width']>=1. and l['height']>=1.):continue
        quality=r['loss_increase']
        if quality>.0018 or r['rms_change']>4.5:continue
        tone=(r['max_change']<34 and r['changed_pixels']>200)
        rank=quality+.00036*(p-.5)+.00003*r['rms_change']-.00014*tone
        qualified.append((float(rank),i,round(float(p),5),bool(tone)))
    return sorted(qualified),learned

def separate(plan,ls,judge,weak):
    # An almost-black material can be distinct from adjacent black linework.
    # Recover that distinction with one solid, low-opacity fill under the foreground.
    if not plan.flat or not weak:return ls,[]
    clean,wash=infer_wash(plan.target)
    if not wash or ls[-len(wash):]!=wash:return ls,[]
    raw=setup(clean,378,None)[0]
    start=judge.measure(ls)
    base=ls[:-len(wash)]
    winners=[]
    current=render.render(base,KIT/'shapes',(378,558))
    for name,color,area,ok in uniform_candidates(raw,plan):
        tone=np.median(raw[area],axis=0)
        origin=np.median(current[area],axis=0)
        difference=np.linalg.norm(tone-origin)
        if not .024<difference<.13 or np.std(current[area],axis=0).mean()>.095:continue
        # Determine the depth of the connected fill from the observed edge.
        vertical=name in ('top','bottom')
        lengths=area.sum(axis=0 if vertical else 1)
        extent=float(np.median(lengths[lengths>0]))/(558 if vertical else 378)
        pos=1.-extent*.5
        diff=RGB-origin
        q=np.round(np.clip(((tone-origin)*diff).sum(-1)/((diff*diff).sum(-1)+1.e-7),0.,1.),2)
        err=((origin+q[:,None]*diff-tone)**2).sum(-1)
        j=err.argmin()
        if err[j]>.30*difference**2 or not .005<q[j]<.24:continue
        donor=weak[0][1]
        layer=dict(type='square',color=card.PALETTE[j],opacity=round(float(q[j]),2),rotation=0.,x=.5,y=.5,width=1.03,height=1.03)
        if vertical:layer.update(y=pos if name=='bottom' else 1.-pos,height=extent+.003)
        else:layer.update(x=pos if name=='right' else 1.-pos,width=extent+.003)
        index=None
        for k,l in enumerate(base):
            if l['type']!='square' or l['opacity']<.96:continue
            r,a,c=alpha_tile(l,378,558)
            if np.linalg.norm(c-origin)<.04 and (a*area[r]).sum()>.79*area.sum():index=k+1
        if index is None:continue
        # Try both a backing tint and a foreground tint. A diagonal stack
        # crossing a smooth material must not become visible through the tint.
        placements=[index,len(base)]
        for idx,l in enumerate(base[index:],index):
            if l['opacity']<.67:continue
            zone,mask,col=alpha_tile(l,378,558)
            if np.linalg.norm(col-origin)<.12 and (mask*area[zone]).sum()>area.sum()*.02:
                placements.append(idx+1)
        for at in sorted(set(placements))[:7]:
            trial=list(ls);trial.insert(at,layer);trial.pop(donor+int(donor>=at))
            after=judge.measure(trial)
            if judge.choose(start,after)[0]:
                painted=render.render(trial,KIT/'shapes',(378,558))
                # Exclude antialiasing and edge pixels from interior variance.
                from PIL import Image,ImageFilter
                interior=np.asarray(Image.fromarray(np.uint8(area)*255).filter(ImageFilter.MinFilter(7)))>0
                if interior.sum()<12:continue
                spread=float(np.std(painted[interior],axis=0).mean()*255)
                changed=painted-render.render(ls,KIT/'shapes',(378,558))
                leak=float(np.sum(np.linalg.norm(changed,axis=-1)*(~area))/area.sum())
                winners.append((after['total']-.13*spread-3*leak,trial,dict(operation='separate two flat materials',side=name,removed=donor+1,placed_after=at)))
    if not winners:return ls,[]
    _,result,detail=max(winners,key=lambda a:a[0])
    # When a tint would also cut through an overlapping solid foreground,
    # try placing that foreground and its own tint together above the fill.
    k=detail['placed_after']-int(detail['removed']<=detail['placed_after'])
    if k>0:
        best=judge.measure(result)
        (ys,xs),a,_=alpha_tile(result[k],378,558)
        band=np.zeros((558,378),'f');band[ys,xs]=a
        for j in reversed(range(k)):
            t=result[j]
            if t['type']!='square' or t['opacity']>.38 or t['width']*t['height']>.18:continue
            zone,mask,col=alpha_tile(t,378,558)
            if np.sum((band[zone]>0)*(mask>0))<30:continue
            window=np.zeros((558,378),'f');window[zone]=mask
            ids={j}
            for i,l in enumerate(result[:j]):
                if l['opacity']<.96:continue
                box,alpha,_=alpha_tile(l,378,558)
                if (alpha*(window[box]>.001)).sum()>.85*alpha.sum():ids.add(i)
            if len(ids)<2:continue
            moved=[v for i,v in enumerate(result[:k+1]) if i not in ids]+[result[i] for i in sorted(ids)]+result[k+1:]
            if judge.choose(best,judge.measure(moved))[0]:
                detail['grouped_foreground']=len(ids);result=moved
                break
    return result,[detail]

def revise(plan,ls,judge=None):
    if judge is None:judge=Judge(plan)
    target=judge.ref
    before=judge.measure(ls)
    weak,retained=donors(plan,ls,target)
    stack,changes=separate(plan,ls,judge,weak)
    if changes:weak,retained=donors(plan,stack,target)
    original=stack
    baseline=best=judge.measure(original)
    # First see whether the appearance can be kept with fewer layers. Test
    # muted shading before stronger highlights and preserve the original order.
    selected=[r for r in weak if r[0]<.00028 and (r[3] or r[2]<.55 or r[0]<0)][:9]
    if not selected:selected=weak[:2]
    attempts=[]
    for count in sorted({len(selected),min(3,len(selected)),min(1,len(selected))},reverse=True):
        if not count:continue
        omit={r[1] for r in selected[:count]}
        reduced=[l for j,l in enumerate(original) if j not in omit]
        if not reduced:continue
        candidate=judge.measure(reduced)
        ok,reason=judge.choose(baseline,candidate)
        attempts.append(dict(removed=[k+1 for k in sorted(omit)],score=candidate['total'],verdict=reason))
        if ok and judge.choose(best,candidate)[0]:
            stack=reduced;best=candidate
        # A saved slot is valuable only when another part visibly benefits.
        s=Search(plan.target,378,None,np.random.default_rng(815+count),0,None)
        s.load(reduced)
        m=plan.groups
        s.weights=np.ascontiguousarray(m['global_w']*(.85+.9*m['structure']),'f')
        s.priority=hotmap(s.ref,s.img,m)*(.32+m['structure']+m['features']+.66*m['contour'])
        new=list(reduced)
        for k in range(count):
            item=s.select()
            if not item:break
            new.append(item)
        tested=judge.measure(new)
        attempts[-1]['reinvested_score']=tested['total']
        if judge.choose(baseline,tested)[0] and judge.choose(best,tested)[0]:
            stack=new;best=tested
    if stack is not original:changes.append(dict(operation='reduce or reassign',freed=len(original)-len(stack)))
    return stack,dict(before=before,after=best,changes=changes,tests=attempts,ranker='layer-retention-v1')

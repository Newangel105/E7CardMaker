"""Visible layer cost and replacement tests on the composited card."""
import numpy as np
from fit import GROUND,RGB,alpha_tile,apply,render,KIT
from polish import fields,edge_loss

def cost(target,plan):
    m=plan.groups
    spatial=m['guide']*(1.15+1.4*m['face']+1.0*m['hair']+1.5*m['contour']+1.3*m['structure']+3*m['features']+2*m['mouth'])
    edges=fields(target,m['global_w'],m['face'])
    def evaluate(im):
        d=im-target
        rgb=np.mean(spatial*(d*d+.10*abs(d)).sum(2))
        return float(rgb+.58*edge_loss(im,target,edges))
    return evaluate

def contributions(layers,target,plan):
    # For opaque layers this is still exact. Multiplying the delta from the saved
    # underlying color by the transmission of layers in front avoids inverse alpha.
    m=plan.groups
    h,w=target.shape[:2]
    base=np.empty_like(target);base[:]=GROUND
    buf=[]
    for layer in layers:
        r,a,c=alpha_tile(layer,w,h)
        delta=a[...,None]*(c-base[r])
        base[r]+=delta
        buf.append((r,a,delta))
    err=base-target
    weights=m['guide']*(1.15+1.4*m['face']+m['hair']+1.5*m['contour']+1.3*m['structure']+3*m['features']+2*m['mouth'])
    common,edges=fields(target,m['global_w'],m['face'])
    t=np.ones((h,w),'f')
    rows=[]
    for i in reversed(range(len(layers))):
        r,a,delta=buf[i]
        diff=t[r][...,None]*delta
        old=err[r];new=old-diff
        impact=(weights[r]*((new**2-old**2)+.10*(abs(new)-abs(old))).sum(-1)).sum()
        change=(common[r]*(new**2-old**2).sum(-1)).sum()
        y,x=r
        box=(slice(max(y.start-4,0),min(y.stop+4,h)),slice(max(x.start-4,0),min(x.stop+4,w)))
        d=np.zeros_like(err[box])
        ay=y.start-box[0].start;ax=x.start-box[1].start
        d[ay:ay+a.shape[0],ax:ax+a.shape[1]]=diff
        e=err[box]
        for axis,k,field in edges:
            if axis==0:
                u=d[k:]-d[:-k];v=e[k:]-e[:-k]
                q=field[box[0].start:box[0].stop-k,box[1]]
            else:
                u=d[:,k:]-d[:,:-k];v=e[:,k:]-e[:,:-k]
                q=field[box[0],box[1].start:box[1].stop-k]
            change+=np.sum(q*np.einsum('ijk,ijk->ij',u,u-2*v))
        gain=float(impact+.58*change)
        area=float(np.sum(a))
        visible=float(np.sum(a*t[r]))
        diff255=255*np.abs(diff)
        rows.append(dict(mean_change=round(float(diff255.sum()/(3*h*w)),6),
                         max_change=round(float(diff255.max()),3),rms_change=round(float(np.sqrt((diff255**2).sum()/(3*h*w))),6),
                         layer=i+1,shape=layers[i]['type'],visible_fraction=round(visible/max(area,1e-8),6),
                         changed_pixels=int((np.max(abs(diff),axis=-1)>.006).sum()),loss_increase=round(gain/(h*w),10)))
        t[r]*=1-a
    return rows[::-1]

def exchange(layers,plan,target,search,limit,locked,quality,notify):
    m=plan.groups;evaluate=cost(target,plan)
    def score(ls):return evaluate(render.render(ls,KIT/'shapes',(378,558)))
    starting=before=score(layers)
    swaps=[]
    for round_id in range(1+quality):
        notify('Checking visible layer contributions')
        rows=contributions(layers,target,plan)
        weak=sorted((r for r in rows if r['layer']>max(1,locked)),key=lambda r:r['loss_increase'])
        if not weak:break
        # Try a group and a smaller group. Changes to the stack are evaluated together.
        consumed=0
        for n in (min(len(weak),max(3,len(layers)//10)),min(len(weak),4)):
            omit={r['layer'] for r in weak[:n]}
            trial=[v for i,v in enumerate(layers,1) if i not in omit]
            search.load(trial)
            search.shape_prior=None
            weights=(1.5+.47*m['global_w']+1.3*m['face']+1.75*m['structure']+1.2*m['contour']+3*m['features'])*m['guide']
            if getattr(search,'protected',None) is not None:weights+=20*search.protected
            if getattr(search,'rim',None) is not None:weights+=36*search.rim
            search.weights=np.ascontiguousarray(weights,'f')
            focus=(.42+1.1*m['structure']+m['features']+.68*m['contour']+.5*m['hair'])
            notify('Reassigning low-impact layers')
            for j in range(limit-len(trial)):
                if j==0:
                    from critic import hotmap
                    priority=focus*hotmap(target,search.img,m)
                search.priority=priority if j<n//2 else focus
                v=search.select()
                if not v:break
                trial.append(v)
            after=score(trial)
            if after<before-1e-7:
                swaps.append(dict(removed=sorted(omit),added=len(trial)-len(layers)+len(omit),before=before,after=after))
                layers=trial;consumed=n;before=after
                break
        if not consumed:break
    return layers,dict(initial_loss=starting,final_loss=before,accepted_batches=swaps)

def economical(layers,plan,rows,reference):
    """Offer a separate lower-layer option with bounded visible change at both sizes."""
    if len(layers)<35:return None
    evaluate=cost(reference,plan)
    def draw(ls,size):return render.render(ls,KIT/'shapes',size)
    original=draw(layers,(378,558))
    loss=evaluate(original)
    # A tiny iris glint is valuable even if it occupies very few pixels.
    # Limit peak contrast changes as well as mean change and facial-region error.
    eligible=[r for r in rows if r['layer']!=1 and r['rms_change']<1.38 and r['max_change']<33.]
    eligible.sort(key=lambda r:r['rms_change']+max(0.,r['loss_increase'])*2600)
    if not eligible:return None
    w=plan.groups['features']
    def bounds(a,b):
        d=(a-b)*255
        return dict(mae=round(float(np.abs(d).mean()),5),rms=round(float(np.sqrt(np.mean(d*d))),5),
                    peak=round(float(np.abs(d).max()),3))
    def accept(stats):
        return stats['mae']<=.55 and stats['rms']<=2.2 and stats['peak']<=38
    total=min(18,len(eligible))
    full=None
    while total:
        ids=sorted(r['layer'] for r in eligible[:total])
        trial=[v for i,v in enumerate(layers,1) if i not in ids]
        after=draw(trial,(378,558))
        small=bounds(after,original)
        delta=evaluate(after)
        face=float(np.sum(w*np.mean(abs(after-original),axis=2))*255/max(1.,w.sum()))
        if accept(small) and face<.85 and delta<=loss*1.018+1e-6:
            if full is None:full=draw(layers,(840,1240))
            large=bounds(draw(trial,(840,1240)),full)
            if accept(large):
                return trial,dict(layers=len(trial),removed=ids,change_378=small,change_840=large,
                    facial_features_mae=round(face,5),full_cost=loss,compact_cost=delta)
        total=total-1 if total<=5 else int(.7*total)
    return None

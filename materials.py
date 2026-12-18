"""Simplify flat terminal color regions when one native fill represents several overlapping fragments."""
import numpy as np
from PIL import Image
from planes import BlockSearch
from fit import RGB,card,alpha_tile,render,KIT,ALLOWED
from economy import cost,contributions

def uniform_candidates(ref,plan):
    # Find repeated, near-uniform runs along any border. Group only adjacent
    # low-contrast tones with a common palette entry. Keep eye and lip edges.
    h,w=ref.shape[:2]
    near=np.zeros((h,w),'f')
    used=[]
    for axis,side,name in ((0,-1,'bottom'),(0,0,'top'),(1,0,'left'),(1,-1,'right')):
        row=np.take(ref,side,axis=axis)
        tone=np.median(row,axis=0)
        nearest=int(np.argmin(np.where(ALLOWED,np.linalg.norm(RGB-tone,axis=1),np.inf)))  # E7_GREY
        if np.linalg.norm(tone-RGB[nearest])>.077:continue
        color_distance=np.linalg.norm(ref-tone,axis=-1)
        if (np.take(color_distance,side,axis=axis)<.046).mean()<.63:continue
        exact=color_distance<.046
        if side==-1:exact=np.flip(exact,axis)
        run=np.logical_and.accumulate(exact,axis=axis)
        if side==-1:run=np.flip(run,axis)
        if run.mean()<.027 or run.mean()>.36:continue
        same=(np.linalg.norm(ref-RGB[nearest],axis=2)<.09)&(plan.groups['features']<.35)
        run=run&same
        if run.mean()<.019:continue
        yield name,nearest,run,same
def flatten(im,plan):
    z=np.asarray(im,'f')/255
    low=np.asarray(im.resize((378,558),Image.Resampling.LANCZOS),'f')/255
    notes=[]
    for name,color,area,allowed in uniform_candidates(low,plan):
        # Harmonize low-contrast swatches across each continuous material, never
        # through a lip, eye or high-contrast contour. Preserve the original image.
        mask=np.asarray(Image.fromarray(area).resize(im.size,Image.Resampling.NEAREST))
        close=mask&(np.linalg.norm(z-RGB[color],axis=-1)<.083)
        if close.sum()<50:continue
        z[close]=RGB[color]
        notes.append(dict(edge=name,palette=card.PALETTE[color],area=round(float(close.mean()),5)))
    return Image.fromarray(np.uint8(z*255+.5)),notes

def backing(im,plan,rim):
    # Choose the large flat material opposite a fitted exterior arc. A single
    # opaque backing under the foreground can replace several tint patches.
    if rim is None:return [],None
    ref=np.asarray(im.resize((378,558),Image.Resampling.BOX),'f')/255
    y,x=np.nonzero(rim>.25);u=x/rim.shape[1];v=y/rim.shape[0]
    for name,color,area,allowed in uniform_candidates(ref,plan):
        side={'bottom':v,'top':1.-v,'left':1.-u,'right':u}[name]
        if side.max()>.58:continue
        fraction=max(.28,.92-float(side.max()))
        pos=1.-fraction*.5
        a=dict(x=.5,y=.5,width=1.03,height=1.03,type='square',rotation=0.,color=card.PALETTE[color],opacity=1.)
        if name in ('top','bottom'):a.update(y=pos if name=='bottom' else 1.-pos,height=fraction+.012)
        else:a.update(x=pos if name=='right' else 1.-pos,width=fraction+.012)
        return [a],area.astype('f')
    return [],None

def consolidate(layers,plan,target,locked,seed):
    evaluate=cost(target,plan)
    def draw(ls):
        return render.render(ls,KIT/'shapes',(378,558))
    trial_info=[]
    for name,color,area,allowed in uniform_candidates(target,plan):
        base=draw(layers)
        before=evaluate(base)
        def spread(z):return float(np.mean(np.std(z[area],axis=0))*255)
        prev=spread(base)
        if prev<1.35:continue
        def shrink(x):
            return np.asarray(Image.fromarray(x).resize((189,279),Image.Resampling.NEAREST))
        s=BlockSearch(Image.new('RGB',(189,279)),189,None,np.random.default_rng(seed),0,None)
        s.img=np.zeros_like(s.ref);s.ref=s.ref.copy()
        layer=s.shape(shrink(area),shrink(allowed),1)
        if not layer:continue
        layer.update(color=card.PALETTE[color],opacity=1.)
        r,a,_=alpha_tile(layer,378,558)
        mask=np.zeros_like(area);mask[r]=a>.5
        if (mask&area).sum()<.46*area.sum() or (mask&~allowed).sum()>.008*mask.sum():continue
        # Move the boundary inside the contour if the low resolution proposal
        # reaches past it. No surface cleanup may paint through a feature.
        if (mask&~allowed).sum()>3:
            from math import cos,sin,radians
            best=None
            for angle in (0,-1.,1.):
                for f in (1.,.97,.94,.9):
                    for dy in (0.,.004,-.004,.009,-.009):
                        v=dict(layer,rotation=(layer['rotation']+angle)%360,
                            y=max(0.,min(1.,layer['y']+dy)),height=max(10/558,layer['height']*f))
                        box,aa,_=alpha_tile(v,378,558)
                        value=float((aa*area[box]).sum()-45*(aa*(~allowed[box])).sum())
                        if best is None or value>best[0]:best=value,v
            layer=best[1]
            r,a,_=alpha_tile(layer,378,558)
            mask[:]=False;mask[r]=a>.5
        trial=layers+[layer]
        stats=contributions(trial,target,plan)
        candidates=[]
        for i,v in enumerate(layers):
            if i<max(1,locked):continue
            region,alpha,_=alpha_tile(v,378,558)
            frac=float((alpha*mask[region]).sum()/max(.001,alpha.sum()))
            if (frac>.04 or stats[i]['loss_increase']<0) and stats[i]['loss_increase']<.003:
                candidates.append((stats[i]['loss_increase'],i))
        if not candidates:continue
        best=None
        for n in range(1,min(6,len(candidates))+1):
            ids={k for _,k in sorted(candidates)[:n]}
            current=[v for i,v in enumerate(trial) if i not in ids]
            pixels=draw(current)
            now=spread(pixels);loss=evaluate(pixels)
            if now<prev*.87 and loss<before and (best is None or loss<best[0]+.00003):
                best=(loss,current,ids,now)
        if best:
            loss,layers,ids,now=best
            trial_info.append(dict(edge=name,removed=[i+1 for i in sorted(ids)],added=1,
                freed=len(ids)-1,spread_before=prev,spread_after=now,loss_before=before,loss_after=loss))
    return layers,trial_info

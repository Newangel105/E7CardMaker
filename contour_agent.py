"""Seek missing full-frame contours; replace only layers with lower visible value.

The agent works on the current composition, with any global tint included.
It performs deterministic, local CPU analysis. It never requires a paired card.
"""
import math
import numpy as np
from PIL import Image,ImageFilter
from fit import Search,alpha_tile,apply,layer_dict,render,KIT,GEOM
from economy import cost,contributions

def _blur(array,radius):
    im=Image.fromarray(np.uint8(np.clip(array*255+.5,0,255)))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius)),'f')/255

def _signals(ref,current,groups):
    # Measure deficits in the reference normal direction. Normalizing the
    # strength keeps long, faint contours competitive with small bright glints.
    gy,gx=np.gradient(ref,axis=(0,1))
    cy,cx=np.gradient(current,axis=(0,1))
    xx=(gx*gx).sum(2);yy=(gy*gy).sum(2);xy=(gx*gy).sum(2)
    strength=np.sqrt(xx+yy)
    aligned=(gx*cx+gy*cy).sum(2)/np.maximum(.001,strength)
    strength=np.maximum(strength-.011,0)
    missing=np.clip((strength-np.maximum(aligned,0))/(.048+strength),0,1)
    # Give a small amount of space on either side to find the center of a line.
    missing_view=_blur(missing,1.35)
    nearby=_blur(missing,4.5)
    guide=groups['guide']
    wanted=(.2+np.clip(groups['structure']*1.6,0,1))*(1+.35*groups['face']+.4*groups['mouth'])
    energy=guide*wanted*(missing_view+.76*nearby)
    # Use the dominant direction of the local contour, over more than one pixel.
    energy[:2]=0;energy[-2:]=0;energy[:,:2]=0;energy[:,-2:]=0
    return energy,(xx,yy,xy),missing

def _seeds(score,tensor,count=34):
    h,w=score.shape;used=[];seeds=[]
    # Sort the strongest candidate in each region and suppress nearby duplicates.
    for y in range(0,h,21):
        for x in range(0,w,21):
            z=score[y:y+21,x:x+21]
            iy,ix=np.unravel_index(z.argmax(),z.shape)
            if z[iy,ix]>.039:seeds.append((float(z[iy,ix]),x+int(ix),y+int(iy)))
    for strength,x,y in sorted(seeds,reverse=True):
        if any((u-x)**2+(v-y)**2<18**2 for u,v,_,_ in used):continue
        region=np.s_[max(0,y-6):y+7,max(0,x-6):x+7]
        xx,yy,xy=[float(np.sum(t[region])) for t in tensor]
        corr=math.hypot(xx-yy,2*xy)/max(xx+yy,1e-8)
        if corr<.27:continue
        tangent=.5*math.atan2(2*xy,xx-yy)+math.pi/2
        used.append((x,y,tangent,strength))
        if len(used)>=count:break
    return used

def _candidates(s,sites):
    # The native crescent has a centerline 6% below its box center.
    # Test both curvatures, and varying amounts of taper and displacement.
    rows=[]
    for x,y,tangent,_ in sites:
        for ang in (tangent,tangent+.16,tangent-.16):
            c=math.cos(ang);d=math.sin(ang)
            for w in (19.,33.,54.,82.,123.):
                for h in (10.,22.,42.,68.):
                    if h>2*w:continue
                    for side in (-1,1):
                        a=ang if side==1 else ang+math.pi
                        for z in (-1.6,0.,1.6):
                            depth=.06*h*side+z
                            rows.append([x+.5+depth*d,y+.5-depth*c,w,h,a,9,0,0,0,0,0])
    # Long continuous lines are often cheaper as one arc. Estimate the full
    # chord from connected regions and fit its curvature in both directions.
    diff=s.ref-s.img
    signal=np.linalg.norm(diff,axis=2)
    for cutoff in (.035,.125):
        parts=s.clusters(diff,signal,cutoff,.045)
        for i in np.argsort(-parts[:,0])[:80]:
            m,px,py,xx,xy,yy,area=parts[i]
            x=px/m;y=py/m
            u=xx/m-x*x;v=yy/m-y*y;cov=xy/m-x*y
            spread=math.hypot(u-v,2*cov)
            major=math.sqrt(max(.1,.5*(u+v+spread)))
            minor=math.sqrt(max(.1,.5*(u+v-spread)))
            if major<6 or minor>.37*major:continue
            angle=.5*math.atan2(2*cov,u-v)
            ox,oy,sx,sy=GEOM[9]
            for a in (angle,angle+math.pi):
                c=math.cos(a);d=math.sin(a)
                for w in (.91*major/sx,major/sx,1.14*major/sx):
                    for h in (.78*minor/sy,minor/sy,1.27*minor/sy):
                        rows.append([x-ox*w*c+oy*h*d,y-ox*w*d-oy*h*c,w,h,a,9,0,0,0,0,0])
    if not rows:return []
    scored=s.score(rows)
    def distinct(values,n):
        out=[]
        for row in values[np.argsort(-values[:,8])]:
            if row[8]<.004:break
            center=row[:2]
            if any(np.linalg.norm(center-t[:2])<min(16,.32*min(row[2],t[2])) for t in out):continue
            out.append(row)
            if len(out)==n:break
        return out
    elite=distinct(scored,28)
    if not elite:return []
    # The fitter halves the number of hypotheses after each refinement.
    refined=[]
    for j in range(0,len(elite),5):
        refined.extend(s.refine(np.array(elite[j:j+5]),10,10,.093))
    return distinct(np.asarray(refined),19)

def _local(target,canvas,tile,guide):
    # Check the precise native mask, including its antialiasing. A stroke has
    # to recover an actual edge without adding more edges to smooth surfaces.
    r,a,c=tile
    if a.size<12:return None
    box=tuple(slice(max(0,u.start-4),min(dim,u.stop+4)) for u,dim in zip(r,target.shape[:2]))
    ys,xs=[slice(u.start-b.start,u.stop-b.start) for u,b in zip(r,box)]
    ref=target[box];old=canvas[box]
    new=old.copy();new[ys,xs]+=a[...,None]*(c-old[ys,xs])
    before=old-ref;after=new-ref
    color_gain=float(np.sum(((before*before-after*after).sum(2))*guide[box]))
    if color_gain<=.01:return None
    recovered=0.;false_edges=0.;gradient_gain=0.
    for axis in (0,1):
        for d in (1,3):
            def diff(f):
                return f[d:]-f[:-d] if axis==0 else f[:,d:]-f[:,:-d]
            orig=diff(ref);base=diff(old);test=diff(new)
            size=np.linalg.norm(orig,axis=2)
            norm=orig/np.maximum(size[...,None],.0004)
            before=np.minimum(size,np.maximum((base*norm).sum(2),0))
            after=np.minimum(size,np.maximum((test*norm).sum(2),0))
            recovered+=float(np.sum((after-before)*size/(size+.08)))
            flat=np.clip(1.-size/.056,0,1)
            false_edges+=float(np.sum(flat*(np.linalg.norm(test,axis=2)-np.linalg.norm(base,axis=2))))
            gradient_gain+=float(np.sum((base-orig)**2-(test-orig)**2))
    if recovered<.36 or gradient_gain<0 or false_edges>recovered*.65:return None
    gain=color_gain+.4*gradient_gain+.08*(recovered-false_edges)
    return gain,recovered,false_edges

def revise(plan,layers):
    """Return a new stack and serializable evidence. Preserve the size or decline."""
    report={'input_layers':len(layers),'accepted':[],'sites':[]}
    stack=list(layers)
    if len(stack)<5:return stack,report
    s=Search(plan.target,378,None,np.random.default_rng(8642),0,None)
    s.load(stack)
    m=plan.groups
    energy,tensor,missing=_signals(s.ref,s.img,m)
    sites=_seeds(energy,tensor)
    report['sites']=[dict(x=x,y=y,strength=round(strength,4)) for x,y,_,strength in sites[:8]]
    if not sites:return stack,report
    # Search a second set of faint ridges without the brightest features
    # taking all the available hypotheses.
    magnitude=np.sqrt(tensor[0]+tensor[1])
    weak_field=_blur(missing*np.clip((.14-magnitude)/.08,0,1),2.3)
    weak_field*=m['guide']*(.15+.85*m['structure']+.6*m['features'])
    faint=_seeds(weak_field,tensor,12)
    report['faint_sites']=len(faint)
    s.weights=np.ascontiguousarray(m['guide']*(1.1+.75*m['face']+.38*m['features']+6*energy+2*missing),'f')
    s.prepare(s.img,s.ref-s.img,s.ones)
    candidates=[]
    options=_candidates(s,sites)
    if faint:
        s.weights*=np.ascontiguousarray((.025+weak_field)**1.4,'f')
        s.prepare(s.img,s.ref-s.img,s.ones)
        options+=_candidates(s,faint)
    for row in options:
        layer=layer_dict(row,s.w,s.h)
        if layer['opacity']<.04:continue
        tile=alpha_tile(layer,s.w,s.h)
        value=_local(s.ref,s.img,tile,m['guide'])
        if value is not None:candidates.append((value,layer,tile))
    report['eligible']=len(candidates)
    if not candidates:return stack,report
    evaluate=cost(s.ref,plan)
    initial=before=evaluate(s.img)
    data=contributions(stack,s.ref,plan)
    # Exclude backing layers, tints and high-contrast eye accents from the donor pool.
    def expendable(row):
        if row['layer']<=max(1,min(9,len(stack)//6)):return False
        if row['max_change']>56 or row['rms_change']>2.8:return False
        item=stack[row['layer']-1]
        if item['type']=='square':return False
        region,mask,_=alpha_tile(item,s.w,s.h)
        overlap=float(np.sum(mask*(m['features'][region]>.14)))/max(.001,float(mask.sum()))
        return overlap<.14
    weak=sorted((r for r in data if expendable(r)),key=lambda r:r['loss_increase'])
    ordered=sorted(candidates,key=lambda x:-x[0][0])
    original=list(stack)
    removed=set();adds=[]
    for _,layer,tile in ordered:
        if len(adds)>=4 or not weak:break
        if any(math.hypot((layer['x']-l['x'])*378,(layer['y']-l['y'])*558)<15 for l in adds):continue
        value=_local(s.ref,s.img,tile,m['guide'])
        if value is None:continue
        option=s.img.copy();apply(option,tile)
        gain=before-evaluate(option)
        if gain<=max(1e-7,weak[0]['loss_increase']):continue
        drop=weak[0]['layer']
        trial=[l for j,l in enumerate(original,1) if j not in removed and j!=drop]+adds+[layer]
        rendered=render.render(trial,KIT/'shapes',(378,558))
        score=evaluate(rendered)
        if score>=before-1e-7:continue
        if float(np.mean(abs(rendered-s.ref)))>float(np.mean(abs(s.img-s.ref)))+.000025:continue
        # Reject a swap that loses more target-aligned contour contrast elsewhere.
        miss=_signals(s.ref,rendered,m)[2]
        if float((miss*m['guide']).sum())>=float((missing*m['guide']).sum()):continue
        if any(float(((miss-missing)*m[key]).sum())>.14 for key in ('left','right','nose','mouth','brow1','brow2')):continue
        removed.add(drop);weak.pop(0);adds.append(layer)
        report['accepted'].append(dict(removed_input_layer=drop,center=[round(layer['x'],5),round(layer['y'],5)],
              recovered=round(value[1],5),extra=round(value[2],5),cost_before=before,cost_after=score))
        stack=trial;s.img=rendered;missing=miss;before=score
    report.update(cost_before=initial,cost_after=before)
    return stack,report


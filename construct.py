"""Follow the portrait budget. Reassign unneeded slots to unresolved face and outline errors."""
import math
import numpy as np
from PIL import Image,ImageFilter
from fit import Search,setup,apply,alpha_tile,infer_wash,base_color,layer_dict,render,KIT,MAPS
from common import native,as_card

def score_fit(layers,ref,masks):
    out=render.render(layers,KIT/'shapes',(378,558))
    diff=out-ref;w=masks['global_w']
    value=np.mean(w*(diff**2+.13*np.abs(diff)).sum(2))
    for axis in (0,1):
        value+=.19*np.mean(np.abs(np.diff(diff,axis=axis))*np.take(w,np.arange(w.shape[axis]-1),axis=axis)[...,None])
    return float(value)
def specialize(search,plan,key,major=False):
    m=plan.masks(search.w)
    if major:
        w=(1.15+.68*m['head']+.35*m['face']+1.1*m['contour'])*m['guide']
    else:w=m['global_w']
    search.priority=None
    search.shape_prior=None
    if key is not None and getattr(search,'smooth',False):
        # Prefer single curved primitives when the fit is competitive. Keep sharp tips for the hair.
        search.shape_prior=np.array([1.51,.59,.79,.78,.40,.48,.30,.68,.77,1.56,1.03,.86,1.0][:len(MAPS)],dtype='f')
        if key in ('hair','silhouette','contour'):search.shape_prior[3]=1.01
        if key not in ('left','right','skin','mouth'):search.shape_prior=search.shape_prior**.52
        if key in ('left','right','skin','mouth'):search.shape_prior[0]=1.76
    if key is not None:
        focus=m[key]
        if key=='silhouette':w=w*(.93+.37*focus)
        else:
            local=focus/max(.08,float(focus.max()))
            search.priority=np.where(local>.16,local**1.7,0).astype('f')
            if key=='finish':search.priority=np.maximum(search.priority,.02)
            w=.75*w+(11 if major else 42)*local**2*(1+m['edge'])*m['guide']
    if getattr(search,'protected',None) is not None:
        w=w+28*search.protected
    if getattr(search,'rim',None) is not None:w=w+60*search.rim
    search.weights=np.ascontiguousarray(w*(1+.62*m['structure']),dtype=np.float32)
def one_fit(plan,limit,quality,predictor,rng,report,variation,form_base=None):
    im=plan.drawing
    wash=[]
    if limit>=14 and plan.flat:im,wash=infer_wash(im)
    n=limit-len(wash)
    materials=[]
    if plan.flat and n>=38:
        from materials import flatten
        im,materials=flatten(im,plan)
    phases=plan.phases(n)
    stroke=None
    if n>=55 and not plan.flat and plan.p is not None and not wash:
        from strokes import trace
        line=trace(im,plan.region)
        if line:
            mouth=plan.p[24:28,:2].mean(0)*[378,558]
            if np.linalg.norm((np.asarray(line[:2])-mouth)/[32,12])<1.:
                stroke=line
    from surface import paint_skin,resize_mask,coarse_target,coverage
    from planes import blocks
    ls=[];spent=[];snapshots=[];prev=0;search=None;guard=None;rim=None;locked=0
    broad=n>=28
    painter_info=None
    painter_count=0
    paint_mode=False
    def emit(frac,name,changed=False):
        nonlocal prev
        prev=max(prev,frac)
        report(prev,name,ls+wash if changed else None)
    def start(width,ref):
        s=Search(ref,width,None,rng,quality,predictor)
        s.smooth=variation!=2
        s.fixed=locked
        if rim is not None:s.rim=resize_mask(rim,s.w,s.h)
        if guard is not None:s.protected=resize_mask(guard,s.w,s.h)**3
        s.load(ls)
        return s
    def snapshot(name):
        snapshots.append((name,len(ls)+len(wash),native(ls+wash,(210,310))))
    def sweep(width,message,coarse=True):
        nonlocal ls
        s=start(width,im)
        specialize(s,plan,None)
        ls=s.sweep(ls,lambda t:emit(prev,message),coarse)
        if not coarse:ls=s.reorder(ls)
    if quality==0:scales=[105,168,210]
    elif quality==1:scales=[126,210,315]
    else:scales=[147,252,378]
    if broad:
        # First resolve the complete composition. Facial detail cannot spend these slots.
        emit(0,'Separating the large color areas')
        coarse=coarse_target(im)
        seed=int(rng.integers(1<<30))
        block_limit=max(7,int(n*(.19 if plan.flat else .15)))
        if form_base is not None:
            prefix,painter_info=form_base
            ls=list(prefix)
            painter_count=locked=len(ls)
            # E7_PAINT (paint_pipeline.py): the prefix is the whole painted card; no greedy silhouette stage
            paint_mode=isinstance(painter_info,dict) and painter_info.get('pipeline')=='paint'
        if plan.flat:
            from outline import arcs
            ls,rim=arcs(im,seed)
            if len(ls)>block_limit:ls=[];rim=None
            if ls and n>=38 and variation!=1:
                from materials import backing
                under,flat=backing(im,plan,rim)
                if under:
                    ls.extend(under)
                    rim=np.maximum(rim,.24*resize_mask(flat,rim.shape[1],rim.shape[0]))
            locked=len(ls)
        if not ls and (variation!=1 if plan.flat else variation==1):
            ls=blocks(plan,im,block_limit,seed,quality)
        if not ls:
            s=start(105,coarse)
            s.prepare(s.img,s.ref-s.img,s.ones)
            row=s.score([[s.w/2,s.h/2,s.w*1.03,s.h*1.03,0,1,0,0,0,0,0]])[0]
            ls=[layer_dict(row,s.w,s.h)]
        emit(.78*len(ls)/n,'Blocking in the entire frame',True)
        skin=None if painter_count else paint_skin(plan,im,seed)
        if skin and n>38:
            face_layers,im,saved_mask=skin
            coarse=coarse_target(im)
        else:face_layers=[]
        start_budget=len(ls)
        minimum=max(painter_count,int((.35 if painter_count else .43)*n))
        cap=max(minimum,int((.45 if painter_count else .54)*n))
        if paint_mode:minimum=cap=painter_count
        checks=[]
        for part,end in enumerate([len(ls)]*3 if paint_mode else [max(len(ls),int(.17*n)),minimum,cap]):
            if part==1:
                ls.extend(face_layers)
                if face_layers:guard=saved_mask
            width=scales[min(part,1)]
            s=start(width,coarse)
            specialize(s,plan,'silhouette',True)
            m=plan.masks(s.w)
            if part==0:s.weights=m['guide'].copy()
            if part>0:
                # The outline and negative space are equally important in every part of the frame.
                s.weights=(1.+.45*m['contour'])*m['guide']
                if guard is not None:s.weights+=32*s.protected
            s.weights*=1+.78*m['structure']
            if rim is not None:s.weights+=52*s.rim
            while len(ls)<end:
                stats,priority=coverage(s,m['guide'])
                if part==2 and stats['unresolved']<=10 and stats['worst']<.155:break
                s.priority=priority
                l=s.select()
                if not l:break
                ls.append(l)
                emit(.78*len(ls)/n,'Completing the silhouette  ·  '+str(stats['unresolved'])+' regions to check')
            stats,_=coverage(s,m['guide'])
            checks.append(dict(stats,layers=len(ls)))
            emit(.78*len(ls)/n,'Checking the full composition',True)
            if part==1 and quality:
                # Refine broad coverage against the clean image before the first eye.
                sr=start(scales[1],coarse)
                sr.weights=plan.masks(sr.w)['guide'].copy()
                if guard is not None:sr.weights+=32*sr.protected
                sr.weights*=1+.78*plan.masks(sr.w)['structure']
                if rim is not None:sr.weights+=52*sr.rim
                ls=sr.sweep(ls,lambda t:emit(prev,'Smoothing large contours'),True)
        snapshot('Whole silhouette')
        spent.append(dict(stage='Full composition',region='silhouette',planned=minimum,added=len(ls),
            flat_materials=materials,anchored_layers=locked,first_blocks=start_budget,coverage=checks,cap=cap))
        if painter_info is not None:
            spent[-1]['painter']=painter_info
        # Allocate the remaining slots only after the actual construction cost is known.
        detail=[x for x in plan.phases(130)[3:]]
        from planner import allocate
        phases=[(k,t,c) for (k,t,_),c in zip(detail,allocate([q for _,_,q in detail],n-len(ls))) if c]
        search=start(scales[2],im)
    step=2 if broad else -1
    for ix,(key,label,budget) in enumerate(phases):
        if not broad and search is None:
            search=start(scales[2],im)
        specialize(search,plan,key,False)
        begin=len(ls)
        if not ls:
            base=base_color(im,variation%2) if (wash or variation%2) else None
            if not base:
                search.prepare(search.img,search.ref-search.img,search.ones)
                row=search.score([[search.w/2,search.h/2,search.w*1.03,search.h*1.03,0,1,0,0,0,0,0]])[0]
                base=layer_dict(row,search.w,search.h)
            ls.append(base);search.load(ls)
        for j in range(len(ls)-begin,budget):
            if len(ls)>=n or len(ls)-begin>=budget:break
            emit(.78*len(ls)/n,f'{label}  ·  {len(ls)+len(wash)} / {limit}')
            if key=='mouth' and j==0 and stroke is not None:
                from strokes import detail_layer
                accent=detail_layer(im,ls,stroke)
                if accent:
                    ls.append(accent);search.load(ls)
                    continue
            before=search.img.copy() if search.priority is not None else None
            item=search.select()
            if item is None:break
            if before is not None:
                # Reject proposals that spend the reserved slot on a larger error elsewhere.
                diff=search.ref-before
                benefit=np.sum((diff**2-(search.ref-search.img)**2),axis=-1)
                if float(np.sum(benefit*search.priority))<.00015:
                    search.img=before;break
            ls.append(item)
        spent.append(dict(stage=label,region=key,planned=budget,added=len(ls)-begin))
        emit(.78*len(ls)/n,label,True)
        if key in ('hair','mouth'):snapshot(label)
        if (key=='mouth' or (key=='hair' and step==2)) and quality and len(ls)>12:
            sweep(scales[2],'Checking facial overlap')
            search=start(scales[2],im)
    # A pruning sweep can free slots. Refit only where the contour or expression needs it.
    def fill():
        s=start(scales[2],im)
        specialize(s,plan,'finish')
        for _ in range(n-len(ls)):
            item=s.select()
            if item is None:break
            ls.append(item);emit(.78*len(ls)/n,'Refining the highest remaining portrait errors')
    fill()
    ref,_=setup(plan.drawing,378,None)
    best=list(ls)
    score=score_fit(ls+wash,ref,plan.groups)
    passes=1+quality
    for j in range(passes):
        emit(.79+.19*j/passes,f'Checking final contours  ·  {j+1}/{passes}',True)
        sweep(252 if quality==0 else (315 if j==0 else 378),'Refining visible overlaps',False)
        fill()
        val=score_fit(ls+wash,ref,plan.groups)
        if val<score:
            score=val;best=list(ls)
        else:ls=list(best)
    from polish import fields,solve,edge_loss
    target,_=setup(im,378,None)
    skin_mask=resize_mask(guard,378,558) if guard is not None else None
    field=fields(target,plan.groups['global_w'],skin_mask)
    trial=best
    prior=edge_loss(render.render(best,KIT/'shapes',(378,558)),target,field)
    for _ in range(1+quality):
        emit(.99,'Removing seams on smooth surfaces')
        trial=solve(trial,target,field,locked)
        loss=edge_loss(render.render(trial,KIT/'shapes',(378,558)),target,field)
        if loss>=prior:break
        prior=loss;best=trial
    ls=best
    score=score_fit(ls+wash,ref,plan.groups)+.7*prior
    snapshot('Final')
    return best+wash,score,spent,snapshots

def construct(plan,limit,quality,predictor,progress,initial=None,seed=42):
    from fit import fit
    q={'draft':0,'balanced':1,'fine':2}[quality]
    if initial or limit<28:
        layers=fit(plan.drawing,limit=limit,quality=quality,focus=plan.region,progress=progress,
            initial=initial,seed=seed,predictor=predictor)
        return layers,dict(strategy='refinement' if initial else 'small budget'),[]
    from judging import Judge
    judge=Judge(plan);ranked=None;record=[]
    best=None
    form_trials=[]
    import os
    ordinary=1 if limit<35 else 1+q
    proposal=None
    paint=None
    if os.getenv('E7_PAINT')=='1' and not plan.flat and limit>=40:
        # PLAN 4b: background, big forms, face, lines as one locked prefix in every attempt (paint_pipeline.py)
        from paint_pipeline import paint_prefix
        progress(0,'Painting large forms, face and lines',None)
        prefix,pmeta=paint_prefix(plan,limit)
        if prefix:
            paint=(prefix,pmeta)
            if os.getenv('E7_PAINT_FREE','').isdigit():
                # at most this many free layers over the painted prefix (the free search makes the washes)
                limit=min(limit,len(prefix)+int(os.getenv('E7_PAINT_FREE')))
        else:form_trials.append(dict(pmeta,locked=0))
    if os.getenv('E7_BIGFORMS')=='1' and paint is None and not plan.flat and limit>=63:
        from form_candidates import propose
        progress(0,'Comparing large face, hair and clothing shapes',None)
        prefix,meta=propose(plan,limit)
        if prefix:
            proposal=prefix,meta
        else:
            form_trials.append(dict(meta,locked=0))
    # Preserve all normal options with their usual seeds. The additional
    # candidate competes on the same crop and may not displace a better control.
    attempts=ordinary+int(proposal is not None)
    if proposal is not None:
        plan.layout_previews=[]
    for i in range(attempts):
        def event(f,text,ls):
            msg=f'Pass {i+1}/{attempts}  ·  '+text if attempts>1 else text
            progress(.81*(i+f)/attempts,msg,ls if i==0 else None)
        alternative=i>=ordinary
        variant=1 if alternative else i
        layers,score,spent,snaps=one_fit(plan,limit,q,predictor,np.random.default_rng(seed+2143*variant),
                                        event,variant,proposal if alternative else paint)
        as_card(layers)
        measured=judge.measure(layers)
        record.append(measured)
        if proposal is not None:
            plan.layout_previews.append(('Large forms' if alternative else f'Standard {i+1}',
                                         native(layers,(378,558))))
        if spent[0].get('painter') is not None:
            form_trials.append(dict({k:v for k,v in spent[0]['painter'].items() if k!='meta'},attempt=i+1,
                                    locked=spent[0]['anchored_layers'],judge=measured['total']))
        if best is None or judge.choose(ranked,measured,alternative)[0]:
            ranked=measured
            best=(score,layers,spent,snaps,i+1)
            progress(.81*(i+1)/attempts,'Saved best portrait',layers)
    from economy import exchange,contributions
    from surface import paint_skin,resize_mask
    layers=best[1]
    snaps=best[3]
    log=best[2]
    info=dict(strategy='portrait',passes=attempts,selected_pass=best[4],stage_log=log,initial_objective=best[0])
    if form_trials:
        info['form_trials']=form_trials
    constructed=ranked
    if limit>=35 and os.getenv('E7_JOINT','1')!='0':
        # Joint refinement of the whole stack, then weak-layer exchange. See joint.py.
        from joint import improve,SEAM
        anchored=log[0].get('anchored_layers',0)
        # The judge's own regions (judging.Judge.measure), used to protect a category it refused to lose.
        regions=dict(face=lambda m:.48*m['face']+1.65*m['features']+.48*m['mouth'],hair=lambda m:m['hair']+.16*m['structure'])
        def importance(focus):
            def at(width):
                m=plan.masks(width);g=m['global_w']
                if focus:
                    r=regions[focus](m)*m['guide']
                    g=g*(1+4*r/max(float(r.max()),1e-8))
                return g
            return at
        def attempt(seam,focus=None):
            refined,jlog=improve(layers,plan.drawing,importance(focus),limit,q,
                np.random.default_rng(seed+977),predictor,anchored,lambda text:progress(.82,text,None),seam)
            as_card(refined)
            measured=judge.measure(refined)
            ok,reason=judge.choose(ranked,measured)
            jlog.update(judge_before=ranked,judge_after=measured,retained=bool(ok),reason=reason,focus=focus)
            return refined,measured,jlog
        refined,measured,jlog=attempt(SEAM)
        lost=jlog['reason'][5:] if jlog['reason'].startswith('lost ') else None
        if not jlog['retained'] and (lost=='smoothness' or lost in regions):
            # The judge guards every category. Retry once, protecting the category that dropped:
            # a stronger seam penalty for smoothness, a heavier region weight for face or hair.
            # On a wide portrait the face retry turned a refusal (+2.65, face -0.76) into +2.17 kept.
            progress(.82,'Retrying refinement with the '+lost+' protected',None)
            refined,measured,second=attempt(3*SEAM if lost=='smoothness' else SEAM,lost if lost in regions else None)
            second['first_attempt']=jlog;jlog=second
        if jlog['retained']:
            layers=refined;ranked=measured
        info['joint']=jlog
        snaps[-1]=('Final',len(layers),native(layers,(210,310)))
    if (limit>=35 and (getattr(plan,'isolation',None) or {}).get('method')=='layers'
            and os.getenv('E7_REALLOCATE','1')!='0'):
        # v8: the card was built from the untouched image. Give its background and effect layers to the character.
        from reallocate import reallocate
        progress(.86,'Giving background and effect layers to the character',None)
        painted=log[0].get('painter') or {}
        nlocked=log[0]['anchored_layers'] if painted else 0
        moved,rlog=reallocate(layers,plan,limit,q,np.random.default_rng(seed+1999),predictor,
            lambda text:progress(.86,text,None),nlocked,painted.get('background_layers',0))
        if rlog and rlog.get('dropped'):
            as_card(moved)
            aim=judge.toward(plan.intended)
            before,after=aim.measure(layers),aim.measure(moved)
            ok,reason=aim.choose(before,after)
            rlog.update(judge_before=before,judge_after=after,retained=bool(ok),reason=reason)
            if ok:
                layers=moved;ranked=judge.measure(layers)
                if nlocked:
                    log[0]['anchored_layers']=rlog['locked_after']
                snaps[-1]=('Final',len(layers),native(layers,(210,310)))
        info['reallocation']=rlog
    if limit>=35 and os.getenv('E7_SECOND_PASS','0')=='1':
        # Benchmark control only: the second joint pass that v8 gets, without reassigning any layer.
        from joint import improve
        again,_=improve(layers,plan.drawing,lambda width:plan.masks(width)['global_w'],limit,q,
            np.random.default_rng(seed+1999),predictor,log[0].get('anchored_layers',0),lambda text:progress(.86,text,None))
        as_card(again)
        measured=judge.measure(again)
        if judge.choose(ranked,measured)[0]:
            layers=again;ranked=measured
        info['second_pass']=dict(retained=layers is again,total=measured['total'])
    if limit>=35 and os.getenv('E7_EXCHANGE','0')=='1':
        im,wash=infer_wash(plan.drawing) if plan.flat else (plan.drawing,[])
        if plan.flat:
            from materials import flatten
            im,_=flatten(im,plan)
        anchored=log[0].get('anchored_layers',0)
        start=layers[:-len(wash)] if wash else layers
        skin=None if log[0].get('painter') and anchored else paint_skin(plan,im,seed)
        if skin:im=skin[1]
        s=Search(im,378,None,np.random.default_rng(seed+837),q,predictor)
        if skin:s.protected=resize_mask(skin[2],378,558)**3
        if anchored:
            from outline import rim
            data=rim(im)
            if data is not None:s.rim=resize_mask(data[1].astype('f'),378,558)
        def note(text):progress(.83,text,None)
        improved,info['exchange']=exchange(start,plan,s.ref,s,limit-len(wash),anchored,q,note)
        if plan.flat:
            from materials import consolidate
            improved,info['combined_fills']=consolidate(improved,plan,s.ref,anchored,seed)
        if judge.choose(ranked,judge.measure(improved+wash))[0]:
            layers=improved+wash
            info['exchange']['retained']=True
        else:info['exchange']['retained']=False
        snaps[-1]=('Final',len(layers),native(layers,(210,310)))
    if (os.getenv('E7_SCENE_REVIEW')=='1' and (info.get('reallocation') or {}).get('retained')
            and (plan.character or {}).get('uniform_scene')):
        from plane_review import refine as scene_review
        progress(.88,'Checking gaps between hair, jaw and clothing',None)
        candidate,slog=scene_review(layers,plan,log[0].get('anchored_layers',0))
        if slog['changed']:
            from scene_planes import coverage as scene_coverage
            as_card(candidate)
            layers=candidate
            snaps[-1]=('Final',len(layers),native(layers,(210,310)))
            slog['scene_after']=scene_coverage(layers,plan.character)
        info['scene_review']=slog
    if os.getenv('E7_IRIS')=='1' and limit>=35:
        from iris_colour import refine as eye_colour
        progress(.89,'Checking iris colours against the reference',None)
        before=judge.measure(layers)
        replacement,elog=eye_colour(layers,plan,log[0].get('anchored_layers',0))
        if elog['changed']:
            as_card(replacement)
            after=judge.measure(replacement)
            keep,why=judge.choose(before,after)
            # A local hue gain can tie at card scale. Never override a lost region.
            if (not why.startswith('lost ') and
                    after['total'] >= before['total']-judge.rules['tie_points']):
                keep=True
                why='local eye colour within card tolerance'
            elog.update(retained=bool(keep),reason=why,before=before['total'],after=after['total'])
            if keep:
                layers=replacement
                snaps[-1]=('Final',len(layers),native(layers,(210,310)))
        info['iris_colour']=elog
    # The v5 review agents add about 0.1 judge points after joint refinement for 20 % more time,
    # and they free layer slots that then go unused (9-portrait benchmark). Opt in with E7_REVIEW=1.
    if limit>=35 and os.getenv('E7_REVIEW','0')=='1':
        from review_agents import run
        def checking(text):progress(.91,text,None)
        layers,info['review']=run(plan,layers,checking,judge,quality)
        info['review']['construction_passes']=record
        snaps[-1]=('Final',len(layers),native(layers,(210,310)))
    elif limit>=35:
        from review_agents import simple
        info['review']=simple(dict(initial=constructed,final=judge.measure(layers),rules=judge.rules,checks=[],
            construction_passes=record))
    progress(.99,'Auditing the final layers',layers)
    reference,_=setup(plan.target,378,None)
    info['layer_audit']=contributions(layers,reference,plan)
    from retention import score as retention_score
    predicted=retention_score(layers,reference,plan)
    if predicted is not None:
        for row,v in zip(info['layer_audit'],predicted):row['predicted_keep']=round(float(v),5)
    progress(1.,'Verified the layer budget',layers)
    return layers,info,snaps

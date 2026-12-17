"""Isolated job runner. Progress lines carry UTF-8 JSON. No servers."""
from common import *
import os,time,datetime,json,traceback,re,contextlib
from bundle import Bundle,DEFAULT
def emit(**obj):
    print(json.dumps(obj,ensure_ascii=True),flush=True)
@contextlib.contextmanager
def silent_dll():
    try:saved=os.dup(2)
    except OSError:
        yield
        return
    try:
        with open(os.devnull,'wb') as sink:
            os.dup2(sink.fileno(),2)
            yield
    finally:
        os.dup2(saved,2);os.close(saved)
EFFECTS_QUESTION=('Look at this anime image. Are there visual effects such as fire, flames, lightning, sparks, '
    'energy or a magical glow? Answer only A (yes) or B (no).')
def infer_eye(im,path):
    """Eye band probabilities, and Qwen's probability that the image has fire, lightning or glow effects.
    On 9 test portraits the effects answer was 0.99 for both fire images and at most 0.013 otherwise."""
    with silent_dll():
        from vision import Vision
        model=Vision(combined=path)
        try:
            _,z,n=model.predict(im)
            p=np.exp(z-z.max())
            y=model.ask(im,EFFECTS_QUESTION)
            effects=float(1/(1+np.exp(y[1]-y[0])))
            return (p/p.sum()).tolist(),effects
        finally:model.close()
def atomic(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    for delay in (.02,.04,.08):
        try:
            temp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
    # Some Windows volumes block replacement while preview handlers read the old file.
    # The complete temporary JSON is retained until the overwrite succeeds.
    path.write_bytes(temp.read_bytes())
    try:temp.unlink()
    except PermissionError:pass
def joint_summary(log):
    """What joint refinement did and why the judge kept or refused it."""
    if not log:return None
    def scores(m):return dict(total=round(m['total'],3),**{k:round(v,3) for k,v in m['scores'].items()})
    out=dict(retained=log['retained'],reason=log['reason'],seam=log.get('seam'),protected=log.get('focus'),filled=log.get('filled'),
        exchange_rounds_accepted=log.get('accepted_rounds'),before=scores(log['judge_before']),after=scores(log['judge_after']))
    if log.get('first_attempt'):out['first_attempt']=joint_summary(log['first_attempt'])
    return out
def generate(job):
    start=time.monotonic()
    src=Path(job['input']);dest=Path(job['destination'])
    opt=job.get('crop',[1.,.5,.5])
    original=read_image(src)
    if job.get('reframe'):
        from landmarks import portrait_crop
        emit(framing=portrait_crop(original))
        return
    im=crop(original,*opt)
    if job.get('sketch_only'):
        from sketch import sketch
        out=Path(job['sketch_only'])
        sketch(im)[0].save(out)
        emit(sketch=str(out))
        return
    mode=job.get('mode','auto')
    limit=int(job.get('limit',130));quality=job.get('quality','balanced')
    if not 1<=limit<=130:raise ValueError('Choose between 1 and 130 layers.')
    initial=None
    if job.get('initial'):
        existing=card.read(job['initial']);card.validate(existing)
        if existing.get('texts'):raise ValueError('Refinement supports shape-only cards. The original file is untouched.')
        initial=existing['layers']
        if len(initial)>limit:raise ValueError('The selected card exceeds the layer budget.')
    stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    name=re.sub(r'[^a-zA-Z0-9._-]+','-',src.stem)[:40].strip('.-') or 'Card'
    folder=dest/f'{name}-{stamp}'
    folder.mkdir(exist_ok=False,parents=True)
    state=folder/'checkpoint.json'
    emit(fraction=.01,message='Reading reference',working=str(folder))
    predictor=None if mode=='plain' else Bundle(job.get('model',DEFAULT))
    p=None;effects_p=None
    if mode=='auto':
        emit(fraction=.03,message='Loading Qwen4 and reading the portrait')
        try:p,effects_p=infer_eye(im,predictor.path)
        except Exception as err:
            emit(warning=f'Qwen unavailable. Using local shape model and contrast. {str(err)[:160]}')
            mode='detail'
    # Character focus (default isolate='layers'): the card is built from the untouched image, then layers
    # spent on scenery or effects go to the character (reallocate.py). 9-portrait benchmark: character
    # error 9.94 -> 8.70, face better on all 9; a control with the same extra optimization and no
    # reassignment reached 9.72. The body-part map (parts.py, v9) corrects both masks: on hand-labelled
    # parts, character error 10.15 -> 9.03 and judge 79.9 -> 82.4 vs v8 (E7_PARTS=0 turns it off).
    # Effects are reassigned only when Qwen sees them (or the job says so):
    # the color detector alone mistakes sunlit hair and golden eyes for fire.
    effects=bool(job['effects']) if 'effects' in job else effects_p is not None and effects_p>.5
    from planner import Plan
    from construct import construct
    from fit import fit,infer_wash
    plan=None
    focus=None
    if mode!='plain':
        plan=Plan(im,prob=p,manual=job.get('point') if mode=='manual' else None,request=job.get('direction',''),
            isolate=job.get('isolate','layers'),effects=effects)
        focus=plan.region
        if plan.warning:emit(warning=plan.warning)
        iso=plan.isolation or {}
        if iso.get('background','').startswith('kept: character'):
            emit(warning='Could not separate the character from the background, so the background was kept. '
                 'Try Frame face to crop closer to the character.')
        if plan.p is None and not plan.warning:emit(warning='No reliable facial landmarks. Using approximate regions. Try double-clicking between the eyes.')
        planned=not initial and limit>=28
        plan.sketch.save(folder/'sketch.png')
        if planned:
            emit(fraction=.17,message='Sketching the full composition',preview=str(folder/'sketch.png'),sketch=True)
        tones=len(infer_wash(plan.drawing)[1]) if limit>=14 and planned and plan.flat else 0
        desc=plan.desc(limit-tones if planned else 0)
        if 'portrait_options' in job:
            desc['portrait_options']=job['portrait_options']
        desc.update(sketch='sketch.png',limit=limit,tint_layers=tones,face_box=plan.box,initial_count=len(initial or []),
            isolation=plan.isolation,effects_probability=effects_p)
        atomic(folder/'plan.json',desc)
        emit(fraction=.18,message='Planning the portrait',focus=focus,probabilities=p,mode=mode,budget=desc['budget'],locator=desc['locator'])
    def update(frac,message,layers=None):
        data=dict(fraction=.18+.74*frac,message=message)
        if layers:
            atomic(state,as_card(layers))
            frame=folder/'progress.png'
            snap=native(layers,(252,372))
            try:snap.save(frame)
            except PermissionError:return
            data.update(preview=str(frame),count=len(layers))
        emit(**data)
    if plan is not None:
        layers,allocation,stages=construct(plan,limit,quality,predictor,update,initial,job.get('seed',42))
        if allocation.get('layer_audit'):
            import csv
            rows=allocation.pop('layer_audit')
            with (folder/'layer-audit.csv').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            allocation['audit_file']='layer-audit.csv'
            from economy import economical
            from fit import setup
            emit(fraction=.925,message='Checking a lower-layer version at both sizes')
            compact=economical(layers,plan,rows,setup(plan.target,378,None)[0])
            if compact is not None:
                reduced,savings=compact
                alt=folder/'compact';alt.mkdir(exist_ok=True)
                option=as_card(reduced,'E7 Card Studio - Compact')
                with open(os.devnull,'w',encoding='utf-8') as quiet,contextlib.redirect_stdout(quiet):
                    card.export(option,alt)
                verified=card.read(alt/'card.json')
                card.validate(verified)
                if verified!=option or not np.array_equal(np.asarray(read_image(alt/'preview.png')),
                        np.asarray(native(verified['layers'],(840,1240)))):
                    raise ValueError('Compact export verification failed.')
                native(reduced).save(alt/'preview-378x558.png')
                savings['verified']=True
                allocation['compact']=savings
                atomic(alt/'comparison.json',savings)
        if allocation.get('review'):
            atomic(folder/'quality.json',allocation['review'])
        desc.update(allocation,exported=len(layers))
        atomic(folder/'plan.json',desc)
        if stages:
            from PIL import ImageDraw, ImageFont
            stages[0][2].save(folder/'silhouette.png')
            sheet=Image.new('RGB',(222*(2+len(stages))+8,354),'#191c27')
            pen=ImageDraw.Draw(sheet);font=ImageFont.load_default(size=13)
            for i,(label,n,frame) in enumerate([('Reference',0,im.resize((210,310),Image.Resampling.LANCZOS)),('Construction sketch',0,plan.sketch.resize((210,310),Image.Resampling.LANCZOS))]+stages):
                x=10+i*222;sheet.paste(frame,(x,32))
                title={'Main hair shape and parting':'Main shapes','Mouth and expression':'Expression',
                       'Distinctive hair contours':'Hair and silhouette'}.get(label,label)
                pen.text((x,8),f'{n}   {title}' if n else title,font=font,fill='#f0ecfc')
            previews=getattr(plan,'layout_previews',None)
            if previews:
                # The candidate renders are before joint refinement. Keep them
                # visible even when the ordinary planner wins.
                width=max(392*(len(previews)+1)+10,sheet.width)
                grid=Image.new('RGB',(width,630),'#191c27')
                pen=ImageDraw.Draw(grid)
                pen.text((10,7),'Layouts before joint refinement',font=ImageFont.load_default(size=17),fill='#c5bafa')
                for i,(name,frame) in enumerate(previews+[('Verified result',native(layers))]):
                    selected=i+1==desc['selected_pass']
                    x=10+i*392
                    pen.text((x,38),name+('  ·  selected' if selected else ''),font=font,
                             fill='#90e2c1' if selected else '#f0ecfc')
                    grid.paste(frame,(x,60))
                grid.save(folder/'layouts.png')
                stages_image=Image.new('RGB',(width,grid.height+sheet.height),'#191c27')
                stages_image.paste(sheet,(0,0))
                stages_image.paste(grid,(0,sheet.height))
                sheet=stages_image
            sheet.save(folder/'stages.png')
    else:
        layers=fit(im,limit=limit,quality=quality,focus=None,progress=update,initial=initial,seed=job.get('seed',42))
    emit(fraction=.94,message='Validating and rendering the card')
    data=as_card(layers)
    if len(layers)>limit:raise ValueError('Layer budget exceeded')
    with open(os.devnull,'w',encoding='utf-8') as quiet,contextlib.redirect_stdout(quiet):
        card.export(data,folder)
    saved=card.read(folder/'card.json')
    card.validate(saved)
    if saved!=data or saved.get('sourceImage'):raise ValueError('Saved card changed during export.')
    full=native(saved['layers'],(840,1240))
    with Image.open(folder/'preview.png') as png:
        if not np.array_equal(np.asarray(png),np.asarray(full)):raise ValueError('Re-render differs from export.')
    small=native(saved['layers']);small.save(folder/'preview-378x558.png')
    both=Image.new('RGB',(1696,1240),'#1a1b22');both.paste(im,(0,0));both.paste(full,(856,0))
    both.save(folder/'comparison.png')
    from paths import kit_version
    from common import KIT
    glow=sum(1 for l in layers if l['type']=='glow')
    if glow:
        emit(warning=f'This card uses {glow} Glow layers. Import it with E7ProfileCard {kit_version(KIT)} or later.')
    critique=None
    if plan is not None:
        emit(fraction=.97,message='Locating visible seams and missing contours')
        from critic import review
        critique=review(plan,layers,folder,desc.get('compact'),desc.get('review'))
        atomic(folder/'review.json',critique)
    report=dict(kit_valid=True,roundtrip_pixels_equal=True,layers=len(layers),quality=quality,
        kit=kit_version(KIT),glow_layers=glow,joint=joint_summary(desc.get('joint')) if plan else None,
        isolation=plan.isolation if plan else None,effects_probability=effects_p,
        reallocation=({k:(round(v['total'],3) if k.startswith('judge') else v) for k,v in desc['reallocation'].items()}
            if plan and desc.get('reallocation') else None),
        review_points=len(critique['findings']) if critique else 0,
        quality_result=desc.get('review',{}).get('final') if plan else None,
        compact_layers=desc.get('compact',{}).get('layers') if plan else None,
        planner=desc['strategy'] if plan else None,locator=desc['locator'] if plan else None,
        model=predictor.name if predictor else None,mode=mode,model_probabilities=p,focus=focus,seed=job.get('seed',42),crop=opt,
        shape_model_calls=predictor.calls if predictor else 0,measurements=metrics(im,small,focus),
        elapsed_s=round(time.monotonic()-start,2))
    if plan and 'portrait_options' in job:
        report['portrait_options']=job['portrait_options']
        report['layouts']=len(getattr(plan,'layout_previews',[]))
    atomic(folder/'report.json',report)
    for scratch in (state,folder/'progress.png'):
        try:scratch.unlink(missing_ok=True)
        except OSError:pass
    emit(fraction=1,message='Export verified',done=str(folder),count=len(layers),report=report)
    return folder
if __name__=='__main__':
    try:generate(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig')))
    except Exception as err:
        emit(error=str(err)[:700] or type(err).__name__)
        traceback.print_exc()
        raise SystemExit(1)

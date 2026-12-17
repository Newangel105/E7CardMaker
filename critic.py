"""Local comparison of reference and actual editable stack. No vision service required."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from pathlib import Path
from fit import GROUND,alpha_tile,setup,KIT,render
from common import native

def energy(a):
    y,x=np.gradient(a,axis=(0,1))
    return np.sqrt(np.sum(x*x+y*y,axis=-1)).astype('f')
def smooth(a,r,spread=0):
    img=Image.fromarray(np.uint8(np.clip(a,0,1)*255+.5))
    if spread:img=img.filter(ImageFilter.MaxFilter(spread))
    if r:img=img.filter(ImageFilter.GaussianBlur(r))
    return np.asarray(img,'f')/255
def errors(a,b):
    e=energy(a);g=energy(b)
    invented=np.clip(g-1.25*smooth(e,0,7)-.024,0,1)
    missing=np.clip(e-1.2*smooth(g,0,7)-.033,0,1)
    # A patch can have correct average color yet have an unnecessary extra edge.
    return invented,missing
def hotmap(a,b,m):
    extra,miss=errors(a,b)
    return 1+np.minimum(4,32*smooth(extra+miss,3.,3))*(.5+.5*m['structure']+.65*m['face'])
def select_spots(a,b,plan):
    extra,miss=errors(a,b)
    g=plan.groups
    mask=g['guide'].clip(.04,1)*(.78+.46*g['face']+.22*g['features'])
    scores=[('seam','Extra edge',extra),('missing','Missing contour',miss),
            ('tone','Color mismatch',np.maximum(0,np.linalg.norm(a-b,axis=-1)-.078))]
    spots=[];yy,xx=np.mgrid[:558,:378]
    for key,label,heat in scores:
        q=smooth(heat,5,3)*mask
        for item in spots:q[(xx-item['x'])**2+(yy-item['y'])**2<68**2]=0
        y,x=np.unravel_index(q.argmax(),q.shape)
        if q[y,x]<.007:continue
        x=int(x);y=int(y)
        rx=max(0,min(378-76,x-38));ry=max(0,min(558-76,y-38))
        spots.append(dict(issue=key,label=label,x=x,y=y,box=[rx,ry,rx+76,ry+76],
                     normalized_center=[round(x/378,5),round(y/558,5)],strength=round(float(q[y,x]),4)))
    return spots

def attribute(ls,spots,ref):
    # Reconstruct the visible contribution of every individual layer within each crop.
    # This identifies layers that actually affect the flagged mark after occlusion.
    for p in spots:
        x,y,X,Y=p['box']
        p['tiles']=[];p['canvas']=np.broadcast_to(GROUND,(Y-y,X-x,3)).copy()
    for i,layer in enumerate(ls):
        (ys,xs),a,c=alpha_tile(layer,378,558)
        for p in spots:
            x,y,X,Y=p['box']
            l=max(x,xs.start);r=min(X,xs.stop);t=max(y,ys.start);b=min(Y,ys.stop)
            if l>=r or t>=b:continue
            region=(slice(t-y,b-y),slice(l-x,r-x))
            mask=a[t-ys.start:b-ys.start,l-xs.start:r-xs.start]
            if not np.any(mask):continue
            view=p['canvas'][region]
            delta=mask[...,None]*(c-view)
            p['tiles'].append((i+1,region,mask,delta))
            view+=delta
    for p in spots:
        x,y,X,Y=p['box']
        im=p.pop('canvas');tiles=p.pop('tiles')
        trans=np.ones(im.shape[:2],'f')
        yy,xx=np.mgrid[y:Y,x:X]
        w=np.exp(-((xx-p['x'])**2+(yy-p['y'])**2)/274)
        target=ref[y:Y,x:X]
        def score(out):
            if p['issue']=='seam':v=errors(target,out)[0]
            elif p['issue']=='missing':v=errors(target,out)[1]
            else:v=np.linalg.norm(target-out,axis=2)
            return float((w*v).sum())
        before=score(im);rank=[]
        for i,r,a,delta in reversed(tiles):
            shown=trans[r][...,None]*delta
            trans[r]*=1.-a
            size=float(np.sum(w[r]*np.linalg.norm(shown,axis=2)))
            if size<.01:continue
            trial=im.copy();trial[r]-=shown
            gain=before-score(trial)
            boundary=float((w*energy(im-trial)).sum())
            rank.append(dict(layer=i,shape=ls[i-1]['type'],local_improvement_if_hidden=round(gain,4),
                influence=round(boundary+.04*size+max(0,gain),4)))
        p['layers']=sorted(rank,key=lambda it:-it['influence'])[:3]

def review(plan,ls,folder,compact=None,assessment=None):
    ref,_=setup(plan.target,378,None)
    out=render.render(ls,KIT/'shapes',(378,558))
    spots=select_spots(ref,out,plan)
    attribute(ls,spots,ref)
    sheet=Image.new('RGB',(1260,888 if assessment else 746),'#13151e')
    pen=ImageDraw.Draw(sheet)
    def font(n,bold=False):
        try:return ImageFont.truetype('C:/Windows/Fonts/'+('seguisb' if bold else 'segoeui')+'.ttf',n)
        except OSError:return ImageFont.load_default(size=n)
    def text(x,y,title,n=16,c='#e7e8f4',bold=False):
        pen.text((x,y),title,font=font(n,bold),fill=c)
    text(22,16,'Card review',27,bold=True)
    text(119,62,'Reference crop',17,bold=True)
    text(530,62,'Native render',17,bold=True)
    text(834,62,'Reference',15,'#bebfd0');text(949,62,'Card',15,'#bebfd0')
    pics=[plan.target.resize((378,558),Image.Resampling.LANCZOS),native(ls)]
    for j,f in enumerate(pics):sheet.paste(f,(22+j*398,94))
    colors=['#ffc47b','#71def4','#e7a5fe']
    for i,p in enumerate(spots):
        color=colors[i];box=p['box']
        for j,f in enumerate(pics):
            x=22+398*j
            cx=x+p['x'];cy=94+p['y']
            pen.ellipse((cx-26,cy-26,cx+26,cy+26),outline='#101218',width=4)
            pen.ellipse((cx-25,cy-25,cx+25,cy+25),outline=color,width=2)
            rx=max(x+13,min(x+365,cx-22));ry=max(107,min(639,cy-22))
            pen.ellipse((rx-11,ry-11,rx+11,ry+11),fill=color)
            pen.text((rx,ry),str(i+1),fill='#151721',font=font(15,True),anchor='mm')
            sheet.paste(f.crop(tuple(box)).resize((108,108),Image.Resampling.LANCZOS),(823+j*116,105+i*183))
        top=104+i*183
        text(1060,top,str(i+1)+'   '+p['label'],17,color,True)
        text(1060,top+32,'Inspect layers',14,'#b4b6ce')
        text(1060,top+53,', '.join(str(v['layer']) for v in p['layers']) or 'Underlying fill',17,bold=True)
        text(1060,top+84,'At '+str(p['x'])+', '+str(p['y'])+' px',14,'#b4b6ce')
        tip={'seam':'Check whether one smooth fill could replace this edge.',
             'missing':'Check the placement and length of this contour.',
             'tone':'Check the base color before adding more shading.'}[p['issue']]
        text(824,top+119,tip,15,'#dedcea')
        if i<2:pen.line((824,top+158,1236,top+158),fill='#363849')
    if not spots:text(826,110,'No strong mismatches detected.',17)
    info=f'{len(ls)} layers'
    if compact:info+=f"    /    {compact['layers']} in the compact option"
    text(22,670,info,17,'#c7b9ff',True)
    text(22,701,'Numbers refer to the full card, starting at layer 1. Review the marked regions before removing or moving a layer.',16,'#bbbdd0')
    if assessment:
        a=assessment['initial'];b=assessment['final']
        pen.line((22,743,1236,743),fill='#363849')
        text(22,757,'Comparison errors',18,'#d7cafe',True)
        text(223,759,'Before and after review. Lower is better for this reference.',15,'#bbbdd0')
        columns=[('silhouette','Form'),('face','Face'),('hair','Hair'),('color','Color'),('smoothness','Extra edges'),('total','Weighted error')]
        for j,(k,title) in enumerate(columns):
            x=22+204*j
            pair=[100-(v['total'] if k=='total' else v['scores'][k]) for v in (a,b)]
            text(x,796,title,15,'#bbbdd0')
            text(x,820,f'{pair[0]:.2f}   /   {pair[1]:.2f}',18,'#e7e8f4',True)
        count=sum(bool(q['accepted']) for q in assessment['checks'])
        text(22,855,f"Kept {count} of {len(assessment['checks'])} review proposals. See quality.json for the alternatives and decisions.",14,'#bbbdd0')
    sheet.save(folder/'review.png')
    return dict(space=[378,558],indexing='1-based, full card, back to front',findings=spots)

from pathlib import Path
from PIL import Image,ImageOps,ImageFilter
import numpy as np
import sys
ROOT=Path(__file__).parent.resolve()
ENG=Path('D:/EpicSevenAI/engine')
from paths import get_kit
import importlib.util
KIT=get_kit()
if KIT is None:raise RuntimeError('Install the official E7 kit first.')
def kit_module(name):
    spec=importlib.util.spec_from_file_location(name,KIT/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
render=kit_module('render')
card=kit_module('card')

def read_image(path):
    with Image.open(path) as src:
        src=ImageOps.exif_transpose(src)
        if 'A' in src.getbands() or 'transparency' in src.info:
            rgba=src.convert('RGBA')
            src=Image.alpha_composite(Image.new('RGBA',src.size,(235,231,232,255)),rgba)
        return src.convert('RGB')
def crop_box(size,zoom=1,px=.5,py=.5):
    w,h=size
    k=min(w/21,h/31)/max(1.,zoom)
    x=max(0.,min(w-21*k,(w-21*k)*px));y=max(0.,min(h-31*k,(h-31*k)*py))
    return (x,y,min(w,x+21*k),min(h,y+31*k))
def crop(image,zoom=1,px=.5,py=.5,size=(840,1240)):
    return image.resize(size,Image.Resampling.LANCZOS,box=crop_box(image.size,zoom,px,py))
def native(layers,size=(378,558)):
    z=render.render(layers,KIT/'shapes',size)
    return Image.fromarray(np.clip(z*255+.5,0,255).astype('uint8'))
def as_card(layers,title='E7 Card Studio'):
    data=card.new_card(title);data['layers']=layers
    card.validate(data)
    return data
def flat_art(im):
    x=np.asarray(im.resize((378,558)))
    return (np.diff(x,axis=0)==0).all(2).mean()>.55
def find_focus(im,probs=None):
    """High-contrast detail density localized with a soft model prior."""
    thumb=im.resize((189,279),Image.Resampling.LANCZOS)
    x=np.asarray(thumb,dtype='f')/255
    blur=np.asarray(thumb.filter(ImageFilter.GaussianBlur(2.2)),dtype='f')/255
    contrast=np.linalg.norm(x-blur,axis=2).clip(0,1)
    # A thin, light mark surrounded by dark pixels scores above a single broad boundary.
    local=np.asarray(thumb.convert('L').filter(ImageFilter.MaxFilter(9)),dtype='f')/255
    shade=np.asarray(thumb.convert('L').filter(ImageFilter.MinFilter(9)),dtype='f')/255
    mass=contrast*(.12+(local-shade)**1.5)
    y,x=np.mgrid[:279,:189];y=(y+.5)/279;x=(x+.5)/189
    prior=np.asarray(probs if probs is not None else [1/3]*3)
    band=sum(p*np.exp(-.5*((y-(i+.5)/3)/.207)**2) for i,p in enumerate(prior))
    mass*=1+.72*band
    # Search for a broad cluster of strokes rather than a single bright pixel.
    # Non-flat illustrations have distracting hair, clothing and light effects.
    # Favor a pair of aligned local details, allowing for head tilt and perspective.
    if not flat_art(im):
        dens=np.asarray(Image.fromarray((mass.clip(0,1.7)*140).astype('uint8')).filter(ImageFilter.GaussianBlur(8)),float)
        v=dens*(1-2.7*(x-.5)**2)*(.25+.75*np.minimum(1,np.minimum(y,1-y)/.24))
        pair=np.zeros_like(v)
        for dx in (16,22,28,34,41):
            for dy in (-13,-6,0,6,13):
                hurdle=np.sqrt(np.roll(v,shift=(dy,dx),axis=(0,1))*np.roll(v,shift=(-dy,-dx),axis=(0,1)))
                hurdle[:,:dx]=hurdle[:,-dx:]=0
                hurdle[:14]=hurdle[-14:]=0
                pair=np.maximum(pair,hurdle)
        v=(.26*v+.74*pair)*(1-2.6*(x-.5)**2)
        if v.max()<1:return (.16,.35,.68,.30)
        iy,ix=np.unravel_index(v.argmax(),v.shape)
        m=mass*np.exp(-((y-y[iy,ix])/.14)**2-((x-x[iy,ix])/.36)**2)
        cx=float((x*m).sum()/m.sum());cy=float((y*m).sum()/m.sum())
        return focus_at(float((cx+x[iy,ix])/2),float((cy+y[iy,ix])/2))
    
    dens=np.asarray(Image.fromarray((mass.clip(0,1.7)*140).astype('uint8')).filter(ImageFilter.GaussianBlur(14)),float)
    v=dens*(1-.95*(x-.5)**2)*(.32+.68*np.minimum(1,np.minimum(y,1-y)/.24))
    if v.max()<1:return (.16,.35,.68,.30)
    iy,ix=np.unravel_index(v.argmax(),v.shape)
    m=mass*np.exp(-((y-y[iy,ix])/.145)**2-((x-x[iy,ix])/.48)**2)
    cx=float((x*m).sum()/m.sum());cy=float((y*m).sum()/m.sum())
    return focus_at(cx,cy)
def focus_at(cx,cy):
    return (float(cx)-.30,float(cy)-.145,.60,.29)
def metrics(target,out,focus):
    a,b=[np.asarray(z.resize((378,558),Image.Resampling.LANCZOS),dtype='f')/255 for z in (target,out)]
    def edge(z):
        y,x=np.gradient(z,axis=(0,1))
        return np.sqrt((y*y+x*x).sum(2))>.135
    def dilate(z):return np.array(Image.fromarray(z.astype('uint8')).filter(ImageFilter.MaxFilter(5)))>0
    e1,e2=edge(a),edge(b)
    def ratio(c,d):return float((c&d).sum()/max(1,c.sum()))
    prec,rec=ratio(e2,dilate(e1)),ratio(e1,dilate(e2))
    def lum(x):return x@np.array([.2126,.7152,.0722],dtype='f')
    g,h=lum(a),lum(b)
    mask1,mask2=g<.38,h<.38
    def blocks(g):return g.reshape(62,9,42,9).transpose(0,2,1,3).reshape(-1,81)
    u,v=blocks(g),blocks(h)
    m=u.mean(1);n=v.mean(1)
    ssim=((2*m*n+.01**2)*(2*((u-m[:,None])*(v-n[:,None])).mean(1)+.03**2)/
          ((m*m+n*n+.01**2)*(u.var(1)+v.var(1)+.03**2)))
    delta=np.abs(a-b).mean(axis=-1)*255
    result=dict(mae_255=float(delta.mean()),luma_ssim_9px=float(ssim.mean()),edge_f1_2px=2*prec*rec/max(1e-8,prec+rec),
        dark_region_iou=float((mask1&mask2).sum()/max(1,(mask1|mask2).sum())))
    if focus:
        x,y,w,h=focus
        roi=delta[max(0,int(y*558)):int((y+h)*558),max(0,int(x*378)):int((x+w)*378)]
        if roi.size:result['focus_mae_255']=float(roi.mean())
    return {k:round(z,5) for k,z in result.items()}

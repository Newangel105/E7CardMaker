"""Identify connected smooth surfaces and guard against invented seams."""
import numpy as np
from PIL import Image,ImageFilter
from planes import blurred,BlockSearch
from underpaint import blend
from fit import alpha_tile,setup,RGB,card,ALLOWED

def paint_skin(plan,source,seed):
    if plan.p is None or min(plan.visibility)<.22:return None
    w,h=210,310
    img=source.resize((w,h),Image.Resampling.LANCZOS)
    px=np.asarray(img,'f')/255
    pts=plan.p[:,:2]*[w,h]
    mid=pts[11:23].mean(0);ch=pts[2]
    delta=pts[17:23].mean(0)-pts[11:17].mean(0)
    span=np.linalg.norm(delta)
    if span<.095*w:return None
    xdir=delta/span
    ydir=np.array([-xdir[1],xdir[0]])
    dist=(ch-mid)@ydir
    if not (.45*span<dist<2.1*span):return None
    y,x=np.mgrid[:h,:w]+.5
    x-=mid[0];y-=mid[1]
    u=(x*xdir[0]+y*xdir[1])/span
    v=(x*ydir[0]+y*ydir[1])/dist
    lateral=(ch-mid)@xdir/span
    d=((u-lateral*v)/.97)**2+((v-.12)/.935)**2
    m=plan.masks(w)
    sample=((u-lateral*v)/.46)**2+((v-.43)/.26)**2<1
    sample&=(m['edge']<.18)&(m['features']<.46)
    if sample.sum()<15:return None
    tone=np.median(px[sample],axis=0)
    closeness=np.linalg.norm(px-tone,axis=2)
    if np.median(closeness[sample])>.14:return None
    # Intrinsic shadows and the face contour should survive. Approximate
    # variations in the middle of unmarked skin with a single material.
    orbit=(d<1.04)&(v>-.32)
    core=(d<.59)&(v>.013)
    color_match=(closeness<(.06 if plan.flat else .084))
    skin=color_match&orbit
    wanted=skin&((v>-.1)|(abs(u)<.44))
    if wanted.sum()<60:return None
    # Features are painted after the underpainting. Let their dark/light pixels occlude it.
    free=(m['features']>.16)|(d<.66)&(v<.04)
    free|=(orbit&(v<-.04)&(np.abs(u)<.77))
    free|=(closeness<.115)&(d<1.09)
    s=BlockSearch(img,w,None,np.random.default_rng(seed),0,None)
    s.ref=s.ref.copy();s.img=np.zeros_like(s.ref)
    s.quality=1
    # The base sits behind the bangs and facial features. Fit a family of
    # ellipses which reach the estimated jaw instead of circling a single cheek.
    best=-1e12;first=None
    for drift in (-.11,0.,.11):
        for cy in (.05,.17,.27):
            for rx in (.78,.91,1.04):
                for ry in (.70,.80,.92,1.02):
                    cx=lateral*cy+drift
                    ellipse=((u-cx)/rx)**2+((v-cy)/ry)**2<=1
                    gain=3.0*(ellipse&wanted).sum()-1.6*(ellipse&~(wanted|free)&(v>.12)).sum()
                    gain-=.23*(ellipse&~(wanted|free)).sum()
                    gain-=4.0*abs(cy+ry-1)*wanted.sum()
                    if gain<=best:continue
                    center=mid+span*cx*xdir+dist*cy*ydir
                    if not(0<center[0]<w and 0<center[1]<h):continue
                    best=gain
                    first=dict(type='circle',x=float(center[0]/w),y=float(center[1]/h),
                        width=float(np.clip(2*rx*span/w,10/378,680/378)),
                        height=float(np.clip(2*ry*dist/h,10/558,1004/558)),
                        rotation=float(np.degrees(np.arctan2(xdir[1],xdir[0]))%360),
                        color='#ffffff',opacity=1.)
    if not first:return None
    r,a,_=alpha_tile(first,w,h)
    cover=np.zeros_like(wanted)
    cover[r]=a>.65
    if (cover&wanted).sum()<wanted.sum()*.42:return None
    mix=blend(tone)
    nearest=np.argmin(np.where(ALLOWED,((RGB-tone)**2).sum(-1),np.inf))
    if np.linalg.norm(tone-RGB[nearest])<.018:mix=[(card.PALETTE[nearest],1.)]
    layers=[dict(first,color=c,opacity=f) for c,f in mix]
    tone=RGB[card.PALETTE.index(mix[0][0])].copy()
    for c,f in mix[1:]:tone+=f*(RGB[card.PALETTE.index(c)]-tone)
    smooth=skin&(m['edge']<.215)
    smooth|=(core&(closeness<.061)&(m['edge']<.30))
    smooth&=(m['mouth']<.10)&(m['nose']<.23)
    mask=blurred(smooth.astype('f'),.62)
    alpha=Image.fromarray(np.uint8(mask*255+.5)).resize(source.size,Image.Resampling.BILINEAR)
    clean=Image.composite(Image.new('RGB',source.size,tuple(np.uint8(tone*255+.5))),source,alpha)
    return layers,clean,mask*cover*(1.-np.minimum(m['features']*2.,1.))

def resize_mask(mask,w,h):
    return np.asarray(Image.fromarray(mask).resize((w,h),Image.Resampling.BILINEAR),dtype='f')
def coarse_target(im):
    # Suppress marks smaller than a feature at card scale while retaining hard boundaries.
    return im.resize((168,248),Image.Resampling.BOX).filter(ImageFilter.MedianFilter(5)).resize(im.size,Image.Resampling.BILINEAR)

def coverage(s,importance):
    # Coarse error in a regular grid, retaining every corner of the actual composition.
    d=np.linalg.norm(s.ref-s.img,axis=2)*np.minimum(1,importance)
    def scale(u,size):
        return np.asarray(Image.fromarray(u.astype('f')).resize(size,Image.Resampling.BOX))
    grid=scale(np.clip(d-.034,0,.60),(14,21))
    bad=(grid>.078)
    priority=resize_mask(.14+np.clip(grid/.14,0,1)**2,s.w,s.h)
    # A high-contrast omission at the edge should be addressed even if small.
    return dict(unresolved=int(bad.sum()),worst=round(float(grid.max()),4),
        mean=round(float(grid.mean()),4),cells=int(grid.size)),priority

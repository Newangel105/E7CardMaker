"""A layer-free construction sketch and its raster contour weights."""
from PIL import Image,ImageFilter
import numpy as np

def array(im):return np.asarray(im,'f')/255
def gray(v):return Image.fromarray(np.uint8(np.clip(v,0,1)*255+.5))
def resize(z,w,h):return np.asarray(Image.fromarray(z.astype('f')).resize((w,h),Image.Resampling.BILINEAR))
def outline(im,r):
    a=array(im.filter(ImageFilter.GaussianBlur(r)))
    y,x=np.gradient(a,axis=(0,1))
    xx=(x*x).sum(2);yy=(y*y).sum(2);xy=(x*y).sum(2)
    theta=.5*np.arctan2(2*xy,xx-yy)
    u=np.rint(np.cos(theta)).astype(int)
    v=np.rint(np.sin(theta)).astype(int)
    energy=np.sqrt(xx+yy)*r
    Y,X=np.mgrid[:energy.shape[0],:energy.shape[1]]
    def val(d):
        return energy[np.clip(Y+d*v,0,len(Y)-1),np.clip(X+d*u,0,X.shape[1]-1)]
    peak=(energy>=val(1))&(energy>val(-1))
    return np.clip((energy-.022)*9.2,0,1)*peak

def sketch(source):
    # Median filtering removes tiny jewelry, eyelashes and surface glints before
    # searching for contours at two scales. Preserve weak edges on low-contrast art.
    small=source.resize((210,310),Image.Resampling.LANCZOS).filter(ImageFilter.MedianFilter(5))
    soft=small.resize((504,744),Image.Resampling.BICUBIC)
    ref=source.resize(soft.size,Image.Resampling.LANCZOS)
    thin=outline(ref,2.1)
    main=outline(soft,3.8)
    broad=outline(soft,7.6)
    support=array(gray(broad).filter(ImageFilter.MaxFilter(13)).filter(ImageFilter.GaussianBlur(2.)))
    guide=np.maximum(main*(.69+.31*support),thin*(.2+.49*support))
    lines=np.clip(array(gray(guide).filter(ImageFilter.GaussianBlur(.67)))*1.95,0,1)
    weight=array(gray(guide).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(3)))
    tone=array(soft.convert('L').filter(ImageFilter.GaussianBlur(4.)))
    lo,hi=np.percentile(tone,[5,95])
    tone=np.clip((tone-lo)/max(.26,hi-lo),0,1)
    wash=(np.clip((.6-tone)*4,0,1)*.07+np.clip((.36-tone)*6,0,1)*.13)
    ink=np.clip(lines*.86+wash,0,1)
    paper=np.array([250,248,244],dtype='f')
    graphite=np.array([39,33,48],dtype='f')
    preview=Image.fromarray(np.uint8(paper+(graphite-paper)*ink[...,None]+.5))
    return preview,weight


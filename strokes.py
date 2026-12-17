"""Detect a narrow, isolated shadow in the lower face and test a native curve."""
from common import np,Image
import math
def trace(image,focus):
    if not focus:return
    g=np.asarray(image.resize((378,558),Image.Resampling.LANCZOS).convert('L'),dtype='f')
    x,y,w,h=focus
    x0=int((x+w/2)*378);y0=int((y+h/2)*558)
    a=max(0,x0-104);b=min(378,x0+104);top=max(10,y0+42);bottom=min(548,y0+134)
    if bottom-top<15 or b-a<60:return
    # Look for the full length of a dark line with similar tones on either side.
    ridge=np.minimum(np.roll(g,3,axis=0),np.roll(g,-3,axis=0))-g
    ridge=np.clip(ridge-8,0,49)
    ctx=np.maximum(ridge,np.maximum(np.roll(ridge,1,axis=0),np.roll(ridge,-1,axis=0))*.78)
    best=0;candidate=None
    for slope in np.arange(-.36,.37,.03):
        xx=np.arange(a,b)
        yy=np.arange(top,bottom)[:,None]+np.rint(slope*(xx-x0)).astype(int)
        yy=yy.clip(4,553)
        dense=ctx[yy,xx]
        sums=np.c_[np.zeros(len(yy)),dense.cumsum(1)]
        for size in (32,48,64,78):
            if b-a<=size:continue
            val=(sums[:,size:]-sums[:,:-size])/size
            center=xx[:val.shape[1]]+size*.5
            metric=val*(size/50)**.46*np.exp(-.6*((center-x0)/87)**2)
            r,col=np.unravel_index(metric.argmax(),val.shape)
            if metric[r,col]<=best:continue
            seg=dense[r,col:col+size]
            if np.mean(seg>7)<.73:continue
            best=metric[r,col]
            candidate=(center[col],top+r+slope*(center[col]-x0),size,slope)
    if best>11:return candidate
def detail_layer(image,stack,feature):
    from fit import alpha_tile,render,KIT
    cx,cy,width,slope=feature
    canvas=render.render(stack,KIT/'shapes',(378,558))
    target=np.asarray(image.resize((378,558),Image.Resampling.LANCZOS),'f')/255
    best=0;chosen=None
    for angle in [math.degrees(math.atan(slope))+d for d in (-2,0,2)]:
        for dy in np.arange(-2,3,.5):
            for turn in (0,180):
                layer=dict(type='moonCurve',x=float(cx/378),y=float((cy+dy-(3.4 if not turn else -3.4))/558),
                           width=float(width*1.1/378),height=10/558,rotation=(angle+turn)%360,color='#000000',opacity=1.)
                if not 0<=layer['y']<=1:continue
                region,mask,_=alpha_tile(layer,378,558)
                tint=canvas[region]*mask[...,None]
                error=canvas[region]-target[region]
                s=float(np.sum(tint*tint));v=float(np.sum(error*tint))
                opacity=round(min(.9,v/max(1e-8,s)),2)
                gain=2*opacity*v-opacity*opacity*s
                if opacity>.075 and gain>best:
                    best=gain;chosen=dict(layer,opacity=opacity)
    return chosen if best>.25 else None

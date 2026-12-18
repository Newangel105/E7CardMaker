"""Native Epic Seven layered fitting, CPU x64. No reference-specific coordinates.
Use fit_build.py to rebuild the score library. PIL handles exact acceptance renders.
"""
from pathlib import Path
import math, ctypes as ct, sys
import numpy as np
from PIL import Image, ImageFilter

ROOT=Path(__file__).resolve().parent
from common import KIT,card,render,flat_art
P=ct.c_void_p
I=ct.c_int
dll=ct.CDLL(str(ROOT/'fit_score.dll'))
dll.prepare.argtypes=[I]+[P]*5
dll.score.argtypes=[I,I,P,P,P,P,I,P]
dll.score.restype=dll.prepare.restype=None
dll.regions.argtypes=[I,I,P,P,P,ct.c_float,P,P,P]
dll.regions.restype=I
NAMES=list(card.SHAPES)
RGB=np.array([list(bytes.fromhex(c[1:])) for c in card.PALETTE],np.float32)/255
PAL=np.column_stack([RGB,(RGB*RGB).sum(axis=1)])
GROUND=np.array([235,231,232],np.float32)/255
# E7_GREY=1: palette entries a card may use (restrict_palette). Shared in place by every colour chooser.
ALLOWED=np.ones(len(RGB),bool)
NEUTRAL=np.ptp(RGB,axis=1)<.01  # #000000, #ffffff, #a0a0a0 (#fae6e1 is a warm tint: pink spots on manga)

def restrict_palette(allowed=None):
    """Limit every colour choice of this card to the allowed palette entries (None = all 26). The native
    scorer cannot skip entries, so a barred entry gets an enormous norm: its best opacity rounds to .01
    with a negative gain, and it is never chosen."""
    ALLOWED[:]=True if allowed is None else np.asarray(allowed,bool)
    PAL[:,3]=np.where(ALLOWED,(RGB*RGB).sum(axis=1),np.float32(1e20))

def achromatic(px,mask=None):
    """(bool, p95 Lab chroma) of the character's pixels: E7_GREY's test for a black-and-white picture.
    On the 23 bench/fresh/user pictures the colour ones are >= 17 (fresh4 17.1, occluded 18.7), manga
    0 and 6, the near-monochrome shark-hoodie 6.2: threshold 10."""
    from character import _lab
    p=np.asarray(px,np.float32).reshape(-1,3)
    if mask is not None:
        m=np.asarray(mask).ravel()
        if m.sum()>=200:p=p[m]
    lab=_lab(p)
    c=float(np.percentile(np.hypot(lab[:,1],lab[:,2]),95))
    return c<10,c
# Kit v2026.12.17.1 adds the soft "glow" circle. Older kits keep the original 12 shapes.
GLOW=[NAMES.index('glow')] if 'glow' in NAMES else []
MAPS=np.zeros((len(NAMES),5,256*256),np.float32)
BOUNDS=np.empty((len(NAMES),4),np.float32)
GEOM=[]
for k,kind in enumerate(NAMES):
    m=render.mask(KIT/'shapes',kind)
    for lod in range(5):
        d=256>>lod
        MAPS[k,lod,:d*d]=np.asarray(m.resize((d,d),Image.Resampling.BILINEAR)).ravel()/255
    BOUNDS[k]=np.array(m.getbbox()) / m.width + [-.045,-.045,.045,.045]
    yy,xx=np.mgrid[:256,:256]/256-.5+.5/256
    alpha=MAPS[k,0].reshape((256,256)); mass=alpha.sum()
    ux=(alpha*xx).sum()/mass; uy=(alpha*yy).sum()/mass
    sx=np.sqrt((alpha*(xx-ux)**2).sum()/mass)
    sy=np.sqrt((alpha*(yy-uy)**2).sum()/mass)
    GEOM.append((ux,uy,sx,sy))

def layer_dict(v,w,h):
    return dict(type=NAMES[int(v[5])],x=min(1.,max(0.,float(v[0])/w)),y=min(1.,max(0.,float(v[1])/h)),
                width=min(680/378,max(10/378,float(v[2])/w)),height=min(1004/558,max(10/558,float(v[3])/h)),
                rotation=math.degrees(float(v[4]))%360,color=card.PALETTE[int(v[6])],
                opacity=round(float(v[7]),2))
def unpack(l,w,h):
    return np.array([l['x']*w,l['y']*h,l['width']*w,l['height']*h,
                     math.radians(l['rotation']),NAMES.index(l['type']),card.PALETTE.index(l['color'].lower()),l['opacity'],0,0,0],np.float32)

def alpha_tile(l,W,H):
    """Ask the installed renderer for coverage in a tight local viewport."""
    center=complex(W*l['x'],H*l['y'])
    w,h=W*l['width'],H*l['height']
    angle=math.radians(l['rotation'])
    half_turn=.5*complex(math.cos(angle),math.sin(angle))
    corners=[center+complex(dx,dy)*half_turn for dx in (-w,w) for dy in (-h,h)]
    def bounds(values,end):
        return max(0,math.floor(min(values))), min(end,math.ceil(max(values)))
    left,right=bounds([p.real for p in corners],W)
    top,bottom=bounds([p.imag for p in corners],H)
    sw,sh=right-left,bottom-top
    black=dict(l,x=(center.real-left)/sw,y=(center.imag-top)/sh,
               width=w/sw,height=h/sh,color='#000000',opacity=1.)
    red=render.render([black],KIT/'shapes',(sw,sh))[:,:,0]
    # The measured mask is an 8-bit channel, so this recovers exact discrete coverage.
    coverage=np.rint(255*(1-red/GROUND[0]))*(l['opacity']/255)
    return (slice(top,bottom),slice(left,right)),coverage,RGB[card.PALETTE.index(l['color'].lower())]


def apply(buf,tile):
    r,a,c=tile
    buf[r] += a[...,None]*(c-buf[r])

def setup(image,w,focus):
    h=w*31//21
    ref=np.asarray(image.resize((w,h),Image.Resampling.LANCZOS),np.float32)/255
    # Stronger weights for fine edges, especially inside the optional portrait ROI.
    arr=np.asarray(image.resize((w,h),Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(max(.7,w/145))),np.float32)/255
    edge=np.clip(np.sqrt(((ref-arr)**2).sum(axis=2))*3,0,1)
    weights=1+1.12*edge
    if focus is not None:
        x,y,fw,fh=map(float,focus)
        if fw>0 and fh>0:
            iy,ix=np.mgrid[:h,:w]
            dist=(((ix+.5)/w-x-fw*.5)/fw)**2+(((iy+.5)/h-y-fh*.5)/fh)**2
            if flat_art(image):
                weights*=1+2.7*np.exp(-3.4*dist)
            else:
                # The lips and nostrils are thin, often lower-contrast than background highlights.
                midx=x+fw*.5;midy=y+fh*.5
                dx=((ix+.5)/w-midx)/fw
                dy=((iy+.5)/h-midy)/fh
                lower=np.exp(-7*dx**2-3.3*(dy-.51)**2)
                face=np.exp(-3.6*dx**2-2.8*(dy-.12)**2)
                dark=np.clip((arr-ref).mean(axis=-1)*8,0,1)
                weights*=.52+4.0*face+1.6*lower+(3.8*face+7*lower)*dark
    return ref,weights

class Search:
    def __init__(self,img,w,focus,rng,quality,predictor):
        self.ref,self.weights=setup(img,w,focus)
        self.h,self.w=self.ref.shape[:2]
        self.rng=rng;self.quality=quality;self.predictor=predictor
        self.buf=np.empty((self.h,self.w,9),np.float32)
        self.ones=np.ones((self.h,self.w),np.float32)
        self.queue=np.empty(self.w*self.h,np.int32)
        self.parts=np.empty((self.w*self.h//2+2,7),np.float64)
        self.seen=np.empty((self.h,self.w),np.uint8)
        self.scale=w/378
    def load(self,ls):
        self.img=np.empty_like(self.ref)
        self.img[:]=GROUND
        for l in ls:apply(self.img,alpha_tile(l,self.w,self.h))
    def prepare(self,canvas,residual,through):
        dll.prepare(self.w*self.h,canvas.ctypes.data,residual.ctypes.data,self.weights.ctypes.data,through.ctypes.data,self.buf.ctypes.data)
    def score(self,rows):
        v=np.ascontiguousarray(rows,dtype=np.float32)
        v[:,:4]=np.clip(v[:,:4],[0,0,10*self.scale,10*self.scale],[self.w,self.h,680*self.scale,1004*self.scale])
        v[:,9]=np.cos(v[:,4]);v[:,10]=np.sin(v[:,4])
        dll.score(self.w,self.h,self.buf.ctypes.data,PAL.ctypes.data,MAPS.ctypes.data,BOUNDS.ctypes.data,len(v),v.ctypes.data)
        return v
    def clusters(self,diff,energy,threshold,tol):
        val=np.where(energy>threshold,energy,np.float32(0))
        self.seen.fill(0)
        n=dll.regions(self.w,self.h,self.ref.ctypes.data,diff.ctypes.data,val.ctypes.data,tol,
                      self.queue.ctypes.data,self.seen.ctypes.data,self.parts.ctypes.data)
        return self.parts[:n]
    def candidates(self):
        diff=self.ref-self.img
        self.prepare(self.img,diff,self.ones)
        energy=np.sum(diff*diff,axis=2)*self.weights
        if getattr(self,"priority",None) is not None:energy*=self.priority
        top=float(energy.max())
        avg=float(energy.mean())
        if top<1.e-5:return []
        rng=self.rng
        n=8+4*self.quality
        seeds=[]
        for threshold,tol in [(min(top*.05,avg*.62),.045),(max(top*.05,avg*.75),.19)]:
            parts=self.clusters(diff,energy,threshold,tol)
            if not len(parts):continue
            for i in np.argsort(-parts[:,0])[:n]:
                mass,xx,yy,u,p,v,area=map(float,parts[i])
                x=xx/mass;y=yy/mass
                u=u/mass-x*x+1/12;v=v/mass-y*y+1/12;p=p/mass-x*y
                a=.5*math.atan2(2*p,u-v)
                q=.5*math.hypot(u-v,2*p);d=(u+v)/2
                sx=math.sqrt(max(d+q,.06));sy=math.sqrt(max(d-q,.06))
                if any((x-x0)**2+(y-y0)**2<.015*sx*sx+.15 and .8*sx<s0<1.2*sx for x0,y0,s0,_,_ in seeds):continue
                seeds.append((x,y,sx,sy,a))
        # Rescue narrow strokes and disconnected highlights using several local scales.
        idx=np.argmax(energy)
        y,x=divmod(idx,self.w)
        seeds.append((x+.5,y+.5,1.4,1.1,0))
        for _ in range(4+self.quality*3):
            idxs=rng.integers(0,self.w*self.h,200)
            pick=idxs[np.argmax(energy.ravel()[idxs])]
            y,x=divmod(pick,self.w)
            d=rng.uniform(1,2+self.w*.035)
            seeds.append((x+.5,y+.5,d,d*rng.uniform(.25,1),rng.uniform(0,math.pi)))
        seeds=seeds[:n*2+8]
        rows=[]
        for number,(x,y,sx,sy,a) in enumerate(seeds):
            ranked=[]
            if self.predictor is not None and number<2:
                side=max(5,int(2.4*sx))
                patch=energy[max(0,int(y)-side):int(y)+side+1,max(0,int(x)-side):int(x)+side+1]
                patch=np.sqrt(patch/max(float(patch.max()),1e-8))
                ranked=[NAMES.index(s) for s in self.predictor(patch) if s in NAMES][:3]
            kinds=list(dict.fromkeys(ranked+[0,1,7,9,3,11,8,10,5,2]+GLOW+([4,6] if number<3 else [])))
            for k in kinds:
                ox,oy,dx,dy=GEOM[k]
                angles=[a+math.pi/2] if k in (3,7,10) else [a]
                if k in (3,5,7,8,9,10):angles.append(angles[0]+math.pi)
                if k in (3,5,8,10) and (number<4 or k in ranked):angles.extend([a if k in (3,10) else a+math.pi/2,a+math.pi if k in (3,10) else a-math.pi/2])
                for ang in angles:
                    swap=abs(math.sin(ang-a))>.5
                    w=(sy if swap else sx)/dx;h=(sx if swap else sy)/dy
                    c=math.cos(ang);s=math.sin(ang)
                    for f in ([1,.72,1.22,.47] if k in ranked else [1,.75] if number<5 else [1]):
                        rows.append([x-f*(ox*w*c-oy*h*s),y-f*(ox*w*s+oy*h*c),w*f,h*f,ang,k,0,0,0,0,0])
                # If an error island touches the crop, its measured width is a
                # lower bound. Extend a few hypotheses through the boundary,
                # keeping the interior end point fixed and the center legal.
                if number<6 and k in (0,1,7,9,11,8):
                    c,s=math.cos(a),math.sin(a)
                    dl=min(x,self.w-x);dt=min(y,self.h-y)
                    if dl<2.8*math.hypot(sx*c,sy*s) or dt<2.8*math.hypot(sx*s,sy*c):
                        for ang in angles[:2]:
                            swap=abs(math.sin(ang-a))>.5
                            w=(sy if swap else sx)/dx;h=(sx if swap else sy)/dy
                            C,S=math.cos(ang),math.sin(ang)
                            xx=x-ox*w*C+oy*h*S; yy=y-ox*w*S-oy*h*C
                            for axis in (0,1):
                                dx1,dy1,dim=(C,S,w) if axis==0 else (-S,C,h)
                                for direction in (-1,1):
                                    u=xx+direction*dx1*dim*.6
                                    v=yy+direction*dy1*dim*.6
                                    if u>0 and u<self.w and v>0 and v<self.h:continue
                                    rows.append([xx+direction*dx1*dim*.24,yy+direction*dy1*dim*.24,w*(1.48 if axis==0 else 1),h*(1.48 if axis else 1),ang,k,0,0,0,0,0])
        return self.score(rows)
    def refine(self,elite,steps,fan=12,amp=.15):
        count=len(elite)
        # Batched local search in each oriented local frame, preserving the best parent.
        fan+=8
        noise=self.rng.standard_normal((steps,count,fan,5),dtype=np.float32)
        d=np.eye(5,dtype=np.float32)
        noise[:,:,:10,:]=np.vstack([d,-d])
        noise[:,:,10:18,:]=np.array([[.75,0,1,0,0],[-.75,0,1,0,0],[.75,0,-1,0,0],[-.75,0,-1,0,0],[0,.75,0,1,0],[0,-.75,0,1,0],[0,.75,0,-1,0],[0,-.75,0,-1,0]],np.float32)
        for step in range(steps):
            scale=max(amp*pow(.045,step/max(1,steps-1)),.0025)
            v=np.repeat(elite,fan,axis=0)
            n=noise[step,:count].reshape((-1,5))
            w=v[:,2];h=v[:,3]; c=v[:,9];s=v[:,10]
            a=np.maximum(.22,w*scale)
            b=np.maximum(.22,h*scale)
            v[:,0]+=n[:,0]*a*c-n[:,1]*b*s
            v[:,1]+=n[:,0]*a*s+n[:,1]*b*c
            v[:,2]+=n[:,2]*a*1.6
            v[:,3]+=n[:,3]*b*1.6
            v[:,4]+=n[:,4]*np.maximum(.002,1.3*scale*np.minimum(w,h)/np.maximum(w,h))
            v=self.score(v)
            trial=v[np.arange(count)*fan+v[:,8].reshape(count,fan).argmax(axis=1)]
            better=trial[:,8]>elite[:,8]
            elite[better]=trial[better]
            if step==steps//2 and count>=6:
                count=max(3,count//2)
                elite=elite[np.argsort(-elite[:,8])[:count]]
        return elite[np.argsort(-elite[:,8])]
    def select(self):
        rows=self.candidates()
        if not len(rows):return None
        prior=getattr(self,'shape_prior',None)
        def utility(v):
            if prior is None:return v[:,8]
            return v[:,8]*prior[v[:,5].astype(int)]
        order=np.argsort(-utility(rows))
        # Do not let one shape take over all local searches.
        chosen=[]
        for i in order:
            l=rows[i]
            if l[8]<=0:break
            if any(l[5]==r[5] and abs(l[0]-r[0])+abs(l[1]-r[1])<.15*(r[2]+r[3]) and abs(l[4]-r[4])<.5 for r in chosen):continue
            chosen.append(l)
            if len(chosen)>=6+3*self.quality:break
        if not chosen:return None
        elite=self.refine(np.array(chosen),7+self.quality*4,12+4*self.quality,.19)
        best=None;gain=0
        if prior is not None:elite=elite[np.argsort(-utility(elite))]
        for row in elite[:3]:
            l=layer_dict(row,self.w,self.h)
            tile=alpha_tile(l,self.w,self.h)
            score=self.improvement(tile,self.img,self.ref-self.img,self.ones)
            value=score if prior is None else score*prior[int(row[5])]
            if value>gain:best=l;gain=value
            if score>row[8]*.97:break
        if best:apply(self.img,alpha_tile(best,self.w,self.h))
        return best
    def improvement(self,tile,base,residual,T):
        r,a,c=tile
        change=(T[r]*a)[...,None]*(c-base[r])
        return float(np.sum(self.weights[r][...,None]*(2*residual[r]-change)*change))
    def reorder(self,ls):
        """Swap overlapping neighbors only if the visible composite improves."""
        layers=list(ls)
        tiles=[alpha_tile(l,self.w,self.h) for l in ls]
        canvas=np.empty_like(self.ref);canvas[:]=GROUND
        for t in tiles:apply(canvas,t)
        trans=self.ones.copy()
        for i in reversed(range(1+getattr(self,'fixed',0),len(ls))):
            a,A,c=tiles[i-1]; b,B,d=tiles[i]
            top=max(a[0].start,b[0].start);bottom=min(a[0].stop,b[0].stop)
            left=max(a[1].start,b[1].start);right=min(a[1].stop,b[1].stop)
            if top<bottom and left<right and np.any(c!=d):
                r=np.s_[top:bottom,left:right]
                def sub(ar,box):
                    return ar[top-box[0].start:bottom-box[0].start,left-box[1].start:right-box[1].start]
                change=(sub(A,a)*sub(B,b)*trans[r])[...,None]*(c-d)
                gain=np.sum(self.weights[r][...,None]*(2*(self.ref[r]-canvas[r])-change)*change)
                if gain>1.e-5:
                    canvas[r]+=change
                    layers[i-1],layers[i]=layers[i],layers[i-1]
                    tiles[i-1],tiles[i]=tiles[i],tiles[i-1]
            r,a,_=tiles[i]
            trans[r]*=1-a
        self.img=canvas
        return layers

    def sweep(self,ls,cb,coarse=False):
        if not ls:return ls
        # Freeze the prefix of each shape. Sweep back to front with updated
        # suffix transmittance so that fully occluded pixels have no penalty.
        prefix=np.empty((len(ls),self.h,self.w,3),np.float32)
        canvas=np.empty_like(self.ref);canvas[:]=GROUND
        for i,l in enumerate(ls):
            prefix[i]=canvas
            apply(canvas,alpha_tile(l,self.w,self.h))
        T=self.ones.copy();acc=np.zeros_like(self.ref)
        out=[]
        for i in reversed(range(len(ls))):
            if i%7==0:cb((len(ls)-i)/len(ls))
            base=prefix[i];old=ls[i]
            residual=self.ref-(acc+T[...,None]*base)
            prev=alpha_tile(old,self.w,self.h)
            gain=self.improvement(prev,base,residual,T)
            if i<getattr(self,'fixed',0):
                out.append(old)
                r,a,c=prev
                acc[r]+=(T[r]*a)[...,None]*c
                T[r]*=1-a
                continue
            self.prepare(base,residual,T)
            v=unpack(old,self.w,self.h)
            seeds=[v.copy()]
            if coarse or self.quality>=1:
                k=int(v[5])
                for other in ([2,1,7]+GLOW if k==0 else [0] if k in GLOW else [0,2,1] if k in [1,2,8,11] else [0,7,9,3]):
                    if other==k:continue
                    a=v.copy();a[5]=other
                    a[2]*=GEOM[k][2]/GEOM[other][2];a[3]*=GEOM[k][3]/GEOM[other][3]
                    seeds.append(a)
            rows=self.score(seeds)
            start=rows[np.argsort(-rows[:,8])[:(1 if coarse else 2)]]
            el=self.refine(start,6+self.quality*3,14,.095 if coarse else .065)
            trial=layer_dict(el[0],self.w,self.h)
            tile=alpha_tile(trial,self.w,self.h)
            score=self.improvement(tile,base,residual,T)
            if score>gain:gain=score;prev=tile;old=trial
            if gain<=.00001 and (i>0 or out):continue
            out.append(old)
            r,a,c=prev
            acc[r]+=(T[r]*a)[...,None]*c
            T[r]*=1-a
        self.img=acc+T[...,None]*GROUND
        return out[::-1]

def infer_wash(img):
    """Estimate a shared palette tint by finding repeated color differences.
    Native portraits frequently finish with one or more full-size translucent
    squares. Only apply a wash if distinct colors support the same mapping."""
    small=np.asarray(img.resize((189,279),Image.Resampling.BOX),np.int32)
    bins=small//5
    index=((bins[:,:,0]*52+bins[:,:,1])*52+bins[:,:,2]).ravel()
    counts=np.bincount(index)
    take=np.argsort(-counts)[:44]
    take=take[counts[take]>30]
    if len(take)<3:return img,[]
    colors=np.stack([np.bincount(index,small[:,:,j].ravel())[take] for j in range(3)],axis=1)/counts[take,None]/255
    weights=counts[take]/counts.sum()
    def score_bases(b,t):
        centers=b[:,None,:]+RGB[None,:,:]*t[:,None,None]
        distance=np.sqrt(np.min(np.sum((centers[:,:,None,:]-colors[None,None,:,:])**2,axis=-1),axis=1))
        outside=np.sum(np.maximum(0,b[:,None,:]-colors-.01)**2+np.maximum(0,colors-b[:,None,:]-t[:,None,None]-.01)**2,axis=2)
        return (np.exp(-(distance/.028)**2)-np.minimum(distance,.2)-110*outside)@weights
    candidates=[]
    for i,base in enumerate(colors):
        if base.max()>.48:continue
        for high in colors:
            diff=high-base
            if diff.min()<.49 or diff.max()>.982 or np.ptp(diff)>.085:continue
            t=diff.mean()
            if base.max()+t>1.015:continue
            candidates.append((*((base+high-t)/2),t))
    if not candidates:return img,[]
    arr=np.array(candidates)
    strengths=score_bases(arr[:,:3],arr[:,3])
    identity=score_bases(np.zeros((1,3)),np.ones(1))[0]
    goal=arr[np.argmax(strengths)]
    if strengths.max()<max(identity+.1,.17):return img,[]
    # Fit the desired affine map using two realizable 1% opacity steps.
    bias=goal[:3];t=goal[3]
    b=np.arange(0,int(np.ceil(100*(1-t)))+3)*.01
    a0=np.rint(100*(1-t/(1-b))).astype(int)
    a=np.clip(a0[:,None]+np.arange(-2,3),0,99).ravel()*.01
    b=np.repeat(b,5)
    T=((1-a)*(1-b))[:,None,None,None]
    B=RGB[None,:,None,:]*(a*(1-b))[:,None,None,None]+RGB[None,None,:,:]*b[:,None,None,None]
    errors=np.sum((B-bias)**2+(B+T-bias-t)**2,axis=-1)
    errors=np.where(ALLOWED[None,:,None]&ALLOWED[None,None,:],errors,np.inf)
    n,i,j=np.unravel_index(np.argmin(errors),errors.shape)
    actual=T[n,0,0,0]; offset=B[n,i,j]
    if score_bases(offset[None,:],np.array([actual]))[0]<max(.15,identity+.08):return img,[]
    layers=[]
    for k,alpha in ((i,a[n]),(j,b[n])):
        if alpha>.005:layers.append(dict(type='square',x=.5,y=.5,width=1.02,height=1.02,rotation=0,color=card.PALETTE[k],opacity=round(float(alpha),2)))
    inv=np.clip((np.asarray(img,np.float32)-255*offset)/actual+.5,0,255).astype('uint8')
    return Image.fromarray(inv),layers

def base_color(img,alternate=False):
    px=np.asarray(img.resize((84,124),Image.Resampling.BOX),np.float32).reshape(-1,3)/255
    distances=((px[:,None,:]-RGB[None,:,:])**2).sum(axis=2)
    prob=np.exp(-distances/.006).mean(axis=0)*ALLOWED
    # Favor a bright or mid-tone underpainting when darker shapes go above it.
    ranked=np.argsort(-(prob*(1+.55*RGB.mean(axis=1))))
    k=int(ranked[1 if alternate else 0])
    if prob[k]<.072:return None
    return dict(type='square',x=.5,y=.5,width=1.02,height=1.02,rotation=0,color=card.PALETTE[k],opacity=1.)

def _fit(image, limit, quality, focus, progress, initial, seed, predictor, alternate=False):
    """Fit a card to a pre-cropped PIL image. The callback may interrupt with an exception."""
    if not 1<=limit<=130:raise ValueError('Choose a layer limit from 1 to 130.')
    q={'draft':0,'balanced':1,'fine':2}[quality]
    rng=np.random.default_rng(seed)
    img=image.convert('RGB')
    ls=[dict(l) for l in (initial or [])]
    if ls:
        if len(ls)>limit:raise ValueError('The initial card exceeds the layer limit.')
        kit=card.new_card();kit['layers']=ls;card.validate(kit)
    wash=[]
    report=progress or (lambda *a:None)
    def send(frac,what,layers=None):
        report(float(frac),what,None if layers is None else [dict(l) for l in layers+wash])
    send(.0,'Mapping reference colors')
    def start(width):
        search=Search(img,width,focus,rng,q,predictor)
        search.load(ls)
        return search
    if not ls and limit>=14:img,wash=infer_wash(img)
    else:wash=[]
    limit-=len(wash)
    prev=0
    milestones=[(min(limit,14),[84,126,147][q]),(min(limit,52),[126,168,210][q]),(limit,[168,252,315][q])]
    for step,(amount,width) in enumerate(milestones):
        if len(ls)>=amount:continue
        search=start(width)
        if not ls and (wash or alternate):
            dominant=base_color(img,alternate)
            if dominant:
                ls.append(dominant)
                search.load(ls)
        if not ls:
            # Start on a full-canvas base. Further layers can shift its color.
            search.prepare(search.img,search.ref-search.img,search.ones)
            v=search.score([[search.w/2,search.h/2,search.w*1.025,search.h*1.025,0,1,0,0,0,0,0]])[0]
            ls.append(layer_dict(v,search.w,search.h))
            search.load(ls)
        while len(ls)<amount:
            trial=search.select()
            if trial is None:break
            ls.append(trial)
            prev=max(prev,.75*len(ls)/limit)
            send(prev,f'Placing shapes  ·  {len(ls)} / {limit}',ls if len(ls)%10==0 or len(ls)==2 else None)
        if amount<limit and (q>0 or step==0):
            ls=search.sweep(ls,lambda t:send(prev,'Balancing overlapping layers'),True)
            send(prev,f'Adjusted {len(ls)} layers',ls)
    best=list(ls)
    if not best:raise RuntimeError('No valid layers could be placed')
    # Rank complete candidates with the actual renderer at display size.
    ref,weight=setup(img,378,focus)
    def loss(layers):
        y=render.render(layers,KIT/'shapes',size=(378,558))
        z=y-ref
        return float(np.mean(weight*np.sum(z*z,axis=2)))
    score=loss(best)
    if initial and loss(initial)<score:best=[dict(l) for l in initial];score=loss(best)
    passes=[210] if q==0 else [315,378] if q==1 else [315,378,420]
    for j,width in enumerate(passes):
        search=start(width)
        send(.75+.23*j/len(passes),'Refining edges',best)
        ls=search.sweep(ls,lambda t:send(.75+.23*(j+.8*t)/len(passes),f'Refining edges  ·  pass {j+1} of {len(passes)}'))
        ls=search.reorder(ls)
        for _ in range(min(limit-len(ls),5)):
            trial=search.select()
            if trial is None:break
            ls.append(trial)
        val=loss(ls)
        if val<score:score=val;best=list(ls)
        else:ls=list(best)
    output=card.new_card();output['layers']=best+wash;card.validate(output)
    send(1,'Scoring complete fit',best)
    return best+wash

def fit(image, limit=130, quality='balanced', focus=None, progress=None, initial=None, seed=42, predictor=None):
    """Fit a card to a pre-cropped PIL image. The callback may interrupt with an exception.
    Balanced and fine compare independent fits, including a different base color.
    Progress layers remain the best full fit once the first pass has completed.
    """
    if focus is not None and (len(focus)!=4 or not np.isfinite(np.asarray(focus,dtype=float)).all()):
        raise ValueError('Provide a finite focus rectangle.')
    if quality not in ('draft','balanced','fine'):
        raise ValueError('Choose draft, balanced or fine.')
    attempts=1 if quality=='draft' or limit<30 or initial else (2 if quality=='balanced' else 3)
    emit=progress or (lambda *a:None)
    ref,weight=setup(image.convert('RGB'),378,focus)
    best=None; best_score=float('inf')
    for n in range(attempts):
        def report(f,msg,ls):
            if attempts>1:msg=f'Fit {n+1}/{attempts}  ·  '+msg
            emit(.995*(n+f)/attempts,msg,ls if n==0 else None)
        candidate=_fit(image,limit,quality,focus,report,initial,seed+n*2143,predictor,n%2)
        rgb=render.render(candidate,KIT/'shapes',size=(378,558))
        z=rgb-ref
        # The L1 term penalizes visible tint seams. L2 and edge differences
        # retain thin strokes and high-contrast shapes. Evaluate actual exports.
        energy=(z*z+.18*np.abs(z)).sum(axis=2)
        score=np.mean(weight*energy)
        for axis in (0,1):
            score+=.19*np.mean(np.abs(np.diff(z,axis=axis)))
        if score<best_score:
            best=candidate;best_score=score
            if n>0:emit(.995*(n+1)/attempts,'Updated best fit',best)
    emit(1.,'Native layers ready',best)
    return best

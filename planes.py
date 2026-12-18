"""Whole-image block-in with foreground occlusion and flat material colors."""
import math
import numpy as np
from PIL import Image,ImageFilter
from fit import Search,alpha_tile,apply,layer_dict,RGB,card,GROUND,GEOM,setup,MAPS,ALLOWED
from underpaint import blend
from common import native

def blurred(z,r):
    return np.asarray(Image.fromarray((np.clip(z,0,1)*255+.5).astype('uint8')).filter(ImageFilter.GaussianBlur(r)),'f')/255

def ellipse_rows(mask,allow,n,rng):
    # Hypothesize ellipses from visible portions of arcs. Future foreground
    # regions are unknown, so their edges supply no fitting points.
    h,w=mask.shape
    border=np.zeros_like(mask)
    for k in (0,1):
        for d in (-1,1):
            bound=np.roll(~allow,d,k)
            if k:bound[:,0 if d==1 else -1]=False
            else:bound[0 if d==1 else -1,:]=False
            border|=bound
    y,x=np.nonzero(border&mask)
    if len(x)<12:return []
    x=(x+.5)/w-.5;y=(y+.5-h*.5)/w
    u=np.stack([x,y],1)
    # Subsets along a contour help disambiguate several arcs of the same color.
    pivot=rng.integers(len(x),size=n)
    size=1+rng.random((n,1))*10
    q=rng.random((n,len(x)))/(1+size*((u[pivot,None]-u)**2).sum(2)*4)
    ids=np.argpartition(q,-7,axis=1)[:,-7:]
    mat=np.stack([x*x,2*x*y,y*y,x,y],axis=-1)[ids]
    a=mat.transpose(0,2,1)
    try:coeff=np.linalg.solve(a@mat+np.eye(5)*1e-8,a.sum(-1,keepdims=True))[:,:,0]
    except np.linalg.LinAlgError:return []
    xx,xy,yy,c,d=coeff.T
    den=xx*yy-xy**2
    keep=den>1e-6
    den=np.maximum(den,1e-6)
    cx=.5*(xy*d-yy*c)/den;cy=.5*(xy*c-xx*d)/den
    norm=1-.5*(cx*c+cy*d)
    delta=np.hypot(xx-yy,2*xy)
    r1=np.sqrt(np.abs(2*norm/(xx+yy+delta+1e-12)))
    r2=np.sqrt(np.abs(2*norm/(xx+yy-delta+1e-12)))
    theta=.5*np.arctan2(2*xy,xx-yy)
    keep&=(xx*norm>0)&(abs(cx)<.501)&(abs(cy)<h/w*.5)&(r1<.88)&(r2<.88)&(r1*r2>.0012)&(r1*r2<.6)
    inds=np.flatnonzero(keep)
    ans=[]
    for i in inds[:200]:
        ans.append([(cx[i]+.5)*w,cy[i]*w+h*.5,2*r1[i]*w,2*r2[i]*w,theta[i],0,0,0,0,0,0])
    return ans

class BlockSearch(Search):
    def score(self,rows):
        v=super().score(rows)
        # Evaluate full opaque cover instead of the least-squares translucent overlay.
        a=np.maximum(.01,v[:,7])
        solid=np.maximum(0,(2*a-1)/(a*a))
        # A soft glow can never form an opaque block, so it ranks last here.
        pref=np.array([1.13,.91,.93,.92,.55,.72,.68,.94,.98,1.08,.98,.98,.25][:len(MAPS)],dtype='f')
        v[:,8]*=solid*pref[v[:,5].astype(int)]
        return v
    def shape(self,want,free,quality=0):
        self.ref[:]=want[...,None]
        self.img[:]=0
        rim=(blurred((~free).astype(float),1.25)>.02)&want
        self.weights=np.ascontiguousarray(np.where(want,1.+rim*4,np.where(free,0.,11.)),'f')
        rows=self.candidates()
        if not len(rows):return
        if want.sum()>55:
            proposals=ellipse_rows(want,free,1850,self.rng)
            if proposals:rows=np.vstack([rows,self.score(proposals)])
        chosen=[]
        for i in np.argsort(-rows[:,8]):
            row=rows[i]
            if row[8]<=0:break
            if any(row[5]==q[5] and np.linalg.norm(row[:2]-q[:2])<max(2,.09*max(row[2:4])) for q in chosen):continue
            chosen.append(row)
            if len(chosen)>=7:break
        if not chosen:return
        best=self.refine(np.array(chosen),12+quality*2,11,.12)[0]
        if best[8]<6:return
        layer=layer_dict(best,self.w,self.h)
        layer.update(color='#ffffff',opacity=1.)
        region,a,_=alpha_tile(layer,self.w,self.h)
        if np.sum((a>.55)&want[region])<5:return
        return layer

def palette(im,flat):
    z=np.asarray(im,'f')/255
    v=z.reshape(-1,3)
    # Greedy support in full-image color space keeps small accents out of the block-in.
    t=.45 if flat else .19
    ids=(v*19+.5).astype('i')
    ids=ids[:,0]*400+ids[:,1]*20+ids[:,2]
    unique,counts=np.unique(ids,return_counts=True)
    colors=[]
    for k in unique[np.argsort(-counts)]:
        pick=v[ids==k]
        x=pick.mean(0)
        if len(pick)<len(v)*.005:break
        if colors and np.min(np.linalg.norm(np.array(colors)-x,axis=1))<t:continue
        colors.append(x)
        if len(colors)>=(3 if flat else 6):break
    if not colors:colors=[np.median(v,axis=0)]
    colors=np.array(colors)
    for _ in range(3):
        cluster=np.argmin(((v[:,None]-colors)**2).sum(-1),1)
        for k in range(len(colors)):
            if np.any(cluster==k):colors[k]=np.median(v[cluster==k],axis=0)
    cluster=cluster.reshape(z.shape[:2])
    area=np.bincount(cluster.ravel(),minlength=len(colors))/cluster.size
    corner=cluster[[0,0,-1,-1],[0,-1,0,-1]]
    rim=np.concatenate([cluster[0],cluster[-1],cluster[:,0],cluster[:,-1]])
    border=np.bincount(rim,minlength=len(colors))/len(rim)
    # A background usually touches a corner and disproportionately much of the rim.
    rating=.09*np.bincount(corner,minlength=len(colors))+border-.55*area
    base=int(np.argmax(np.where(area>.025,rating,-1)))
    order=[base]+[int(i) for i in np.argsort(-(.52*area+.52*border+.1*np.mean(colors,axis=1))) if i!=base and area[i]>.018]
    order=np.array(order)
    colors=colors[order]
    cluster=np.argmin(((z[:,:,None]-colors)**2).sum(-1),2)
    if flat and len(colors)>1:
        # Keep pale glints inside a solid surface out of the exterior negative space.
        near=np.linalg.norm(z-colors[0],axis=2)<.095
        cluster[(cluster==0)&~near]=1
    return colors,cluster

def paint(layer,color,flat=False):
    k=np.argmin(np.where(ALLOWED,((RGB-color)**2).sum(1),np.inf))  # E7_GREY narrows ALLOWED
    if np.linalg.norm(color-RGB[k])<(.069 if flat else .042):return [dict(layer,color=card.PALETTE[k],opacity=1.)]
    paints=blend(color)
    if len(paints)>2:
        first=RGB[:,None];span=RGB[None]-first
        fraction=np.round(np.clip(((color-first)*span).sum(-1)/((span*span).sum(-1)+1e-8),0.,1.),2)
        err=np.where(ALLOWED[:,None]&ALLOWED[None,:],((first+span*fraction[...,None]-color)**2).sum(-1),np.inf)
        i,j=np.unravel_index(err.argmin(),err.shape)
        if err[i,j]<.0035:paints=[(card.PALETTE[i],1.),(card.PALETTE[j],float(fraction[i,j]))]
    return [dict(layer,color=c,opacity=f) for c,f in paints if f>.005]

def blocks(plan,im,budget,seed,quality=0):
    width=126
    small=im.resize((width,width*31//21),Image.Resampling.BOX).filter(ImageFilter.MedianFilter(5))
    colors,cls=palette(small,plan.flat)
    s=BlockSearch(small,width,None,np.random.default_rng(seed),0,None)
    s.ref=s.ref.copy();s.img=np.zeros_like(s.ref)
    layers=paint(dict(type='square',x=.5,y=.5,width=1.04,height=1.04,rotation=0),colors[0],plan.flat)
    order=np.zeros_like(cls)
    progression=[]
    for i,c in enumerate(colors[1:],1):
        want=cls==i
        free=cls>=i
        total=want.sum()
        start=len(layers)
        # At a flat outer edge, fit the observed arcs before dealing with
        # features behind them. Occluded parts may extend below the next material.
        if plan.flat and i==1:
            edge=want&(blurred((cls==0).astype(float),1.25)>.02)
            for _ in range(4):
                need=edge&(order!=i)
                if need.sum()<24:break
                extra=(blurred(need.astype(float),4)>.035)&want
                mode=s.shape(need|extra,free,quality)
                if mode is None:break
                r,a,_=alpha_tile(mode,s.w,s.h)
                if (need[r]&(a>.5)).sum()<15:break
                paints=paint(mode,c,True)
                if len(layers)+len(paints)>budget-3:break
                layers.extend(paints)
                order[r][a>.5]=i
        for j in range(7 if plan.flat else 3):
            missed=want&(order!=i)
            if missed.sum()<max(8,total*.022):break
            l=s.shape(missed,free,quality)
            if l is None:break
            paints=paint(l,c,plan.flat)
            if len(layers)+len(paints)>budget-2*(len(colors)-1-i):break
            layers.extend(paints)
            r,a,_=alpha_tile(l,s.w,s.h)
            order[r][a>.5]=i
        progression.append((int(total),len(layers)-start,round(float(np.mean(order[want]==i)),3)))
    for _ in range(10):
        if len(layers)>=budget:break
        diff=np.linalg.norm(colors[cls]-colors[order],axis=2)**2
        loss=(diff*(cls!=order)).ravel()
        k=int(np.bincount(cls.ravel(),weights=loss,minlength=len(colors)).argmax())
        wanted=(cls==k)&(order!=k)
        if wanted.sum()<12:break
        l=s.shape(wanted,cls==k,quality)
        if not l:break
        paints=paint(l,colors[k],plan.flat)
        if len(layers)+len(paints)>budget:break
        layers.extend(paints)
        r,a,_=alpha_tile(l,s.w,s.h)
        order[r][a>.5]=k
    return layers

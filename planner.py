"""Spatial construction plan for editable portraits, independent of character or title."""
from pathlib import Path
import math
import os
import numpy as np
from PIL import Image,ImageFilter
from common import flat_art,find_focus,focus_at
from directions import interpret,guide

def allocate(weights,n):
    # Largest remainders keep rounded plans inside the actual remaining layer limit.
    target=np.asarray(weights,dtype='d')
    target*=n/target.sum()
    count=target.astype(int)
    count[np.argsort(count-target)[:n-int(count.sum())]]+=1
    return count.tolist()

class Plan:
    def __init__(self,image,prob=None,manual=None,request='',detector=None,isolate=False,effects=False):
        target,region,self.instructions=guide(image,request,prob,manual)
        self.target=target
        self.region=region;self.box=None;self.p=None;self.cache={}
        self.manual=manual;self.qwen=prob
        self.warning=''
        self.flat=flat_art(image)
        center=np.array([region[0]+region[2]/2,region[1]+region[3]/2])
        try:
            if detector is None:
                from landmarks import Detector
                detector=Detector()
            box,pts=detector.locate(image,manual,center)
            confidence=pts[11:23,2].mean()
            eye_center=np.mean(pts[11:23,:2],axis=0)
            if (confidence>.33 and min(box[2:4])>.045 and np.isfinite(pts).all()
                    and (manual is None or np.linalg.norm(np.asarray(manual)-eye_center)<.16)):
                self.p=pts.astype(float);self.box=box
        except (ImportError,OSError,RuntimeError,ValueError) as e:
            self.warning='Landmark detection unavailable. Using the local detail map. '+str(e)[:120]
        if self.p is not None:
            self.eye=(self.p[11:17,:2].mean(0),self.p[17:23,:2].mean(0))
            center=np.mean(self.eye,axis=0)
            self.region=focus_at(*(manual or center))
            if request and manual is None:
                self.target,region,self.instructions=guide(image,request,prob,tuple(center))
        self.affected=region.weights if hasattr(region,'weights') else None
        self.center=center
        self.isolation=None;self.character=None;self.intended=None
        if isolate:
            # The character alone over one color, effects painted over. "keep background" / "keep effects"
            # in the art direction opt out. isolate='layers' (v8): build from the untouched image, then
            # reassign background and effect layers (reallocate.py). isolate=True (v7): edit the reference.
            from character import analyse,intended
            keep=set(self.instructions.get('prefer',[]))
            remove=(effects or 'lightning' in self.instructions.get('skip',[])) and 'lightning' not in keep
            protect=[]
            if self.p is not None:
                # Eyes and mouth are never treated as effects (golden eyes look like flames to color rules).
                span=float(np.linalg.norm((self.eye[1]-self.eye[0])*[1,31/21]))
                protect=[(*self.eye[0],span*.42),(*self.eye[1],span*.42),(*self.p[24:28,:2].mean(0),span*.35)]
            self.character=analyse(self.target,tuple(center),'background' in keep,not remove,protect=protect)
            if os.getenv('E7_SCENE')=='1' and 'background' not in keep:
                from scene_planes import prepare
                prepare(self.character,self.target)
            self.isolation=dict(self.character['info'],method='layers' if isolate=='layers' else 'reference')
            self.intended=intended(self.target,self.character)
            painted=self.character['painted']
            if isolate!='layers':
                self.target=self.intended
            if isolate!='layers' and painted is not None and painted.mean()>.002:
                # Painted-over effects are a guess: fit them loosely so layers go to what is really there.
                base=np.ones((558,378),'f') if self.affected is None else np.asarray(self.affected.resize((378,558)),'f')
                self.affected=Image.fromarray((base*(1-.8*painted)).astype('f'))
        from fit import restrict_palette
        restrict_palette(None)  # every card starts with the whole palette (one worker may build several)
        if os.getenv('E7_GREY')=='1':
            # A black-and-white picture gets only black, white and grey: the colour entries put a blue band
            # in manga-scarf's hair and pink spots on its skin.
            from fit import achromatic,NEUTRAL
            ch=self.character or {}
            px=np.asarray(self.target.convert('RGB').resize((378,558),Image.Resampling.LANCZOS),'f')/255
            R,E=ch.get('R'),ch.get('E')
            mask=None if R is None else (R>.5)&(E<.3 if E is not None else True)
            grey,chroma=achromatic(px,mask)
            if grey:restrict_palette(NEUTRAL)
            if self.isolation is not None:self.isolation.update(grey=bool(grey),character_chroma_p95=round(chroma,1))
        self.visibility=[1.,1.]
        if self.p is not None:
            self.visibility=[self.visible(11),self.visible(17)]
        from sketch import sketch
        self.sketch,self.outlines=sketch(self.target)
        self.groups=self.masks(378)
        self.drawing=self.simplified()
    def visible(self,k):
        pts=self.p[k:k+6]
        inside=((pts[:,:2]>=0)&(pts[:,:2]<=1)).all(1).mean()
        return float(np.clip((pts[:,2].mean()-.24)*2.1,0.,1.)*np.clip(inside*1.6,0,1))
    def masks(self,w):
        if w in self.cache:return self.cache[w]
        h=w*31//21
        y,x=np.mgrid[:h,:w].astype('f')
        x=(x+.5)/w;y=(y+.5)/h
        def spot(center,radii,angle=0,power=1):
            cx,cy=map(float,center);rx,ry=map(float,radii)
            u=x-cx;v=(y-cy)*31/21
            a=math.cos(angle);b=math.sin(angle)
            d=((u*a+v*b)/max(rx,.018))**2+((v*a-u*b)/max(ry,.014))**2
            return np.exp(-d**power)
        if self.p is not None:
            pts=self.p
            delta=(self.eye[1]-self.eye[0])*[1,31/21]
            span=np.clip(np.linalg.norm(delta),.075,.68)
            a=math.atan2(delta[1],delta[0])
            wface=max(.18,min(1.33,self.box[2],span*3.1))
            ch=pts[2,:2]
            chin=spot(ch,[wface*.25,wface*.095],a)
            mouth=pts[24:28,:2].mean(0)
            mouth_radius=max(wface*.145,np.linalg.norm((pts[24,:2]-pts[26,:2])*[1,31/21])*.70)
            lips=spot(mouth,[mouth_radius,wface*.091],a,1.35)
            nose=spot(pts[23,:2],[wface*.099,wface*.119],a)
            eyes=[];brows=[]
            for j,k in enumerate((11,17)):
                data=pts[k:k+6,:2];d=(data-data.mean(0))*[1,31/21]
                xx=d[:,0]*math.cos(a)+d[:,1]*math.sin(a)
                yy=d[:,1]*math.cos(a)-d[:,0]*math.sin(a)
                rx=np.clip(max(np.ptp(xx)*.68,wface*.088),.035,wface*.28)
                ry=np.clip(max(np.ptp(yy)*.85,wface*.063),.022,wface*.18)
                center=self.eye[j]
                eyes.append(spot(center,[rx,ry],a,1.65)*self.visibility[j])
                brow=pts[5+j*3:8+j*3,:2].mean(0)
                offset=np.array([math.sin(a),-math.cos(a)*21/31])*wface*.097
                if np.linalg.norm(brow-center)>wface*.20:brow=center+offset
                brows.append(np.maximum(spot(brow,[rx*1.08,ry*.59],a),spot(center+offset,[rx,ry*.5],a)) * self.visibility[j])
            facecenter=self.center*.64+ch*.36
        else:
            a=0.;wface=.74;ch=self.center+[0,.22]
            eyes=[spot(self.center+[sgn*.122,0],[.17,.102]) for sgn in (-1,1)]
            brows=[spot(self.center+[sgn*.122,-.056],[.16,.058]) for sgn in (-1,1)]
            facecenter=self.center+[0,.07]
            lips=spot(self.center+[0,.147],[.155,.10]);nose=spot(self.center+[0,.083],[.093,.085])
            chin=spot(ch,[.18,.085])
        face=spot(facecenter,[wface*.47,wface*.53],a,1.65)
        head_center=self.center+np.array([math.sin(a),-math.cos(a)*21/31])*wface*.13
        head=spot(head_center,[wface*.77,wface*.86],a,1.65)
        hair=np.clip(head*(1.12-.98*face),0,1)
        skin=face+.45*chin
        # Experiment, off by default (E7_PARTS_PLAN=hair and/or skin): aim the hair and skin phases at the
        # body-part map instead of landmark ellipses. Measured on the 9 labelled portraits against v9:
        # judge 82.43 -> 82.57 (hair) / 82.50 (hair,skin), within noise, but character error 9.03 ->
        # 9.21 / 9.29 and face 6.40 -> 6.83 / 6.48: the hair phase spreads over all the hair and takes
        # layers from the face. Kept as a switch for later part-aware experiments.
        use=os.environ.get('E7_PARTS_PLAN','')
        P=self.parts(w,h) if use else None
        if P is not None:
            if 'hair' in use:hair=np.clip(P[1],0,1)
            if 'skin' in use:skin=skin+.6*np.clip(P[5],0,1)
        raw=self.target.resize((w,h),Image.Resampling.LANCZOS)
        z=np.asarray(raw,'f')/255
        smooth=np.asarray(raw.filter(ImageFilter.GaussianBlur(max(.7,w/148))),'f')/255
        fine=np.clip(np.linalg.norm(z-smooth,axis=2)*4.5,0,1)
        broad=np.asarray(raw.filter(ImageFilter.GaussianBlur(max(2,w/34))),'f')/255
        contour=np.clip(np.linalg.norm(smooth-broad,axis=2)*4,0,1)
        # Broad transitions anywhere in the crop define the silhouette, including
        # objects behind the head. Raw contrast alone misses pale contours.
        outer=np.clip(1.7*contour+.16,0,1)*(1.-.55*face)
        silhouette=np.maximum(outer,np.clip(head*(.38+.72*contour)*(1-.68*face)+.60*chin,0,1))
        from sketch import resize
        structure=resize(self.outlines,w,h)
        silhouette=np.maximum(silhouette,structure)
        features=np.maximum.reduce(eyes+[.66*b for b in brows]+[lips,nose])
        # Average detail is much less valuable on textured background and ornaments.
        base=1.42+.86*head+1.35*silhouette+1.2*face
        if self.flat:base+=1.3
        if self.qwen is not None:
            prior=sum(float(p)*np.exp(-.5*((y-(j+.5)/3)/.19)**2) for j,p in enumerate(self.qwen))
            base*=1+.21*prior
        if self.manual:base+=2*spot(self.manual,[.29,.17])
        guide=np.ones_like(base) if self.affected is None else np.asarray(self.affected.resize((w,h),Image.Resampling.BILINEAR))
        # A thin dark pencil line can carry more identity than a wide patch of shading.
        # Estimate those marks using local contrast on opposite sides in four directions.
        light=z.mean(2)
        ridge=np.zeros_like(light)
        radius=max(1,round(w/120))
        pad=np.pad(light,radius,mode='edge')
        for dx,dy in [(0,radius),(radius,0),(radius,radius),(radius,-radius)]:
            first=pad[radius+dy:radius+dy+h,radius+dx:radius+dx+w]
            second=pad[radius-dy:radius-dy+h,radius-dx:radius-dx+w]
            ridge=np.maximum(ridge,np.minimum(first,second)-light)
        ink=np.clip((ridge-.023)*10,0,1)*(.35+.65*head if self.flat else head)
        global_w=(base+features*7+4*lips+2*nose)*(1+fine*1.7+ink*2.7)*guide
        result=dict(structure=structure,silhouette=.70+.12*head+.42*silhouette,outer=outer,ink=ink,skin=skin,hair=hair,
          left=eyes[0],right=eyes[1],brow1=brows[0],brow2=brows[1],nose=nose,mouth=lips,
          contour=silhouette,identity=features+.28*face,finish=face+.64*features+.5*hair+.6*silhouette,
          head=head,face=face,features=features,global_w=global_w,guide=guide,edge=fine+1.85*ink)
        result={k:np.ascontiguousarray(v,'f') for k,v in result.items()}
        self.cache[w]=result
        return result
    def parts(self,w,h):
        """Body-part probabilities (9, h, w) from parts.py, or None. Reuses the map character.analyse made."""
        if not hasattr(self,'_parts'):
            P=(self.character or {}).get('P')
            if P is None:
                try:
                    import parts
                    P=parts.probabilities(self.target,(378,558)) if parts.available() else None
                except Exception:P=None
            self._parts=P
        if self._parts is None:return None
        if self._parts.shape[1:]==(h,w):return self._parts
        return np.stack([np.asarray(Image.fromarray(c).resize((w,h),Image.Resampling.BILINEAR),'f') for c in self._parts])
    def simplified(self):
        if self.flat:return self.target
        # Simplify distant decoration before fitting. Keep the original display crop for evaluation.
        g=self.groups
        amount=np.clip((1-np.maximum(g['head'],g['skin']))**2*.48,0,.72)
        soft=self.target.filter(ImageFilter.GaussianBlur(11))
        alpha=Image.fromarray(np.uint8(255*amount)).resize(self.target.size,Image.Resampling.BILINEAR)
        result=Image.composite(soft,self.target,alpha)
        # Keep observed, thin, dark contours legible after fitting and downsampling.
        ink=g['ink']*(.45*g['hair']+.52*g['mouth']+.12*g['face'])
        ink=Image.fromarray(np.uint8(np.clip(ink,0,1)*255)).resize(result.size,Image.Resampling.BILINEAR)
        return Image.fromarray(np.uint8(np.clip(np.asarray(result,'f')-np.asarray(ink,'f')[...,None]*.21,0,255)))
    def phases(self,count):
        l,r=self.visibility
        importance=self.instructions['prefer']
        cut=self.instructions['skip']
        specs=[
          ('silhouette','Silhouette and large color areas',34),
          ('skin','Face shape, jaw and skin tone',10),
          ('hair','Main hair shape and parting',10),
          ('left','First eye and upper lid',6*l),
          ('right','Second eye and upper lid',6*r),
          ('brow1','First brow',3*l),
          ('brow2','Second brow',3*r),
          ('nose','Nose and cheek plane',4),
          ('mouth','Mouth and expression',5),
          ('left','First iris, lashes and light',8*l),
          ('right','Second iris, lashes and light',8*r),
          ('contour','Whole silhouette and overlaps',9),
          ('hair','Distinctive hair contours',6),
          ('identity','Eye and expression corrections',7),
          ('finish','Final portrait details',10)]
        adjusted=[]
        for k,_,n in specs:
            topic={'left':'eyes','right':'eyes','brow1':'eyes','brow2':'eyes','contour':'silhouette',
                   'mouth':'face','nose':'face','identity':'face'}.get(k,k)
            adjusted.append(n*(.3 if topic in cut else 1.28 if topic in importance else 1.))
        return [(k,title,n) for (k,title,_),n in zip(specs,allocate(adjusted,count)) if n]
    def desc(self,n):
        return dict(locator='28 landmarks' if self.p is not None else 'detail fallback',
            region=self.region,eye_visibility=self.visibility,requests=self.instructions,
            budget=[dict(region=k,name=t,layers=m) for k,t,m in self.phases(n)],
            points=None if self.p is None else np.round(self.p,5).tolist())

"""Reference-relative, transparent quality rubric. A score is a comparison aid."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
import json,sys
from fit import render,KIT,setup
from critic import errors,energy,smooth
from common import as_card
ROOT=Path(__file__).parent
def read_rules():
    f=ROOT/'quality-rules.json'
    if getattr(sys,'frozen',False):
        override=Path(sys.executable).parent/f.name
        if override.exists():f=override
    data=json.loads(f.read_text(encoding='utf-8-sig'))
    for key in ('weights','maximum_drop'):
        obj=data[key]
        if set(obj)!={'silhouette','face','hair','color','smoothness'} or not all(isinstance(v,(int,float)) and 0<=v<=100 for v in obj.values()):
            raise ValueError('Check the five entries in '+key+' in quality-rules.json.')
    if sum(data['weights'].values())<=0 or not 0<=data['tie_points']<=1:raise ValueError('Invalid quality weights or tie tolerance.')
    return data

def reduce(a):
    im=Image.fromarray(np.uint8(np.clip(a*255+.5,0,255)))
    return np.asarray(im.resize((84,124),Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(1.05)),'f')/255
def weighted(a,w):
    return float((a*w).sum()/max(1e-8,w.sum()))
def similarity(a,b):
    # Compare simplified color masses and their boundaries at thumbnail scale.
    ma=energy(a);mb=energy(b)
    mass=np.linalg.norm(a-b,axis=2)/1.732
    edge=np.abs(ma-mb)
    return 100*float(np.exp(-3.1*mass.mean()-2.1*edge.mean()-.92*np.percentile(mass,90)))

class Judge:
    def __init__(self,plan):
        self.plan=plan;self.rules=read_rules()
        self.ref=setup(plan.target,378,None)[0]
        self.shape=reduce(self.ref)
        self.m=plan.groups
        self.edge=energy(self.ref)
        self.w=self.m['guide']
    def measure(self,layers):
        out=render.render(layers,KIT/'shapes',(378,558))
        a=self.ref;m=self.m;w=self.w
        delta=np.mean(abs(out-a),axis=2)
        extra,miss=errors(a,out)
        def local(mask):
            color=weighted(delta,mask*w)
            edges=weighted(.8*extra+miss,mask*w)
            return 100.*float(np.exp(-3*color-3.4*edges))
        scores=dict(silhouette=similarity(self.shape,reduce(out)),
                    face=local(.48*m['face']+1.65*m['features']+.48*m['mouth']),
                    hair=local(m['hair']+.16*m['structure']),
                    color=100.*float(np.exp(-3.75*weighted(delta,w*(1.+m['skin'])))),
                    smoothness=100.*float(np.exp(-13*weighted(extra,w*(.5+m['face']+.22*m['hair'])))))
        weights=self.rules['weights']
        total=sum(v*weights[k] for k,v in scores.items())/sum(weights.values())
        return dict(total=round(total,6),layers=len(layers),scores={k:round(v,6) for k,v in scores.items()})
    def toward(self,image):
        """The same rubric measured against another reference, such as the intended character-only picture."""
        import copy
        j=copy.copy(self)
        j.ref=setup(image,378,None)[0];j.shape=reduce(j.ref);j.edge=energy(j.ref)
        return j
    def choose(self,old,new,protect=True):
        if protect:
            for k,drop in self.rules['maximum_drop'].items():
                if new['scores'][k]<old['scores'][k]-drop:return False,'lost '+k
        gap=new['total']-old['total']
        if abs(gap)<=self.rules['tie_points'] and new['layers']!=old['layers']:
            return new['layers']<old['layers'],'near tie, fewer layers preferred'
        return gap>0,'weighted score'


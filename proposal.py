"""Visual proposal model. Scores residual patches before native candidate search."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).parent.resolve()
WEIGHTS=HERE/'models'/'shapes-v1.npz'
SIDE=20
def normalize(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim==3:x=np.mean(np.abs(x),axis=-1)
    if not x.size:return np.zeros(SIDE*SIDE,dtype='f')
    # Preserve the residual contrast even when the target stroke is translucent.
    a=Image.fromarray(np.ascontiguousarray(x))
    x=np.asarray(a.resize((SIDE,SIDE),Image.Resampling.BILINEAR),dtype=np.float32)
    x=x-x.min()
    return (x/max(float(x.max()),1e-6)).ravel()
class Predictor:
    def __init__(self,path=WEIGHTS):
        with np.load(path,allow_pickle=False) as ds:
            self.names=ds['classes'].tolist()
            self.w,self.b,self.v,self.c=[ds[k].copy() for k in ('w','b','v','c')]
        self.calls=0
    def __call__(self,patch):
        self.calls+=1
        z=np.maximum(normalize(patch)@self.w+self.b,0)@self.v+self.c
        return [self.names[i] for i in np.argsort(-z)]

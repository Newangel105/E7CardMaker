"""Character landmarks for spatial budget planning. Local CPU inference only."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
BASE=Path(__file__).parent.resolve()
class Detector:
    def __init__(self):
        if (BASE/'landmark-deps').is_dir():sys.path.insert(0,str(BASE/'landmark-deps'))
        import onnxruntime as rt
        opt=rt.SessionOptions();opt.intra_op_num_threads=3;opt.inter_op_num_threads=1
        self.face,self.marks=[rt.InferenceSession(str(BASE/'models'/f),sess_options=opt,providers=['CPUExecutionProvider']) for f in ('face-v11.onnx','landmarks-w18.onnx')]
    def detect(self,image,d=640,scale=1.):
        w,h=image.size
        s=d/max(w,h)*scale
        W,H=round(w*s),round(h*s)
        x,y=(d-W)//2,(d-H)//2
        rgb=Image.new('RGB',(d,d),(114,114,114));rgb.paste(image.resize((W,H),Image.Resampling.BILINEAR),(x,y))
        logits=self.face.run(None,{'images':np.ascontiguousarray(np.asarray(rgb,'f').transpose(2,0,1)[None]/255)})[0][0]
        if logits.shape[0]!=5:logits=logits.T
        cand=logits[:,logits[4].argsort()[::-1][:25]].T
        box=max(cand,key=lambda b:float(b[4]*(b[2]*b[3])**.23))
        cx,cy,bw,bh,confidence=box.tolist()
        return ((cx-x)/W,(cy-y)/H,bw/W,bh/H,confidence)
    def points(self,image,box,mult=1.25):
        w,h=image.size
        x,y,bw,bh,_=box
        side=max(bw*w,bh*h)*mult
        left=x*w-side*.5;top=y*h-side*.5
        a=image.transform((256,256),Image.Transform.AFFINE,(side/256,0,left,0,side/256,top),Image.Resampling.BILINEAR)
        pix=(np.asarray(a,'f')/255-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        heat=self.marks.run(None,{'image':np.ascontiguousarray(pix.transpose(2,0,1)[None])})[0][0]
        values=heat.reshape(28,-1)
        iy,ix=np.divmod(values.argmax(axis=1),64)
        xx,yy=ix.astype('f'),iy.astype('f')
        for k,(i,j) in enumerate(zip(iy,ix)):
            if 1<=i<63 and 1<=j<63:
                yy[k]+=np.sign(heat[k,i+1,j]-heat[k,i-1,j])*.25
                xx[k]+=np.sign(heat[k,i,j+1]-heat[k,i,j-1])*.25
        return np.column_stack(((left+xx*side/64)/w,(top+yy*side/64)/h,values.max(axis=1)))
    def locate(self,im,manual=None,prior=None):
        box=self.detect(im)
        if box[4]<.44:
            more=self.detect(im,512,.7)
            if more[4]>box[4]:box=more
        opts=[]
        if box[4]>.09 and box[2]>.07:
            opts.append(box)
        if box[4]<.47:
            opts.extend([(.5,.46,1.,.63,.02),(.5,.34,.7,.47,.02)])
            if prior is not None:opts.append((prior[0],prior[1]+.045,.65,.44,.03))
        best=-1;winner=None
        for b in opts:
            points=self.points(im,b)
            conf=np.clip(points[[*range(11,24),25,27],2],0,1).mean()
            eyes=points[11:23,:2].mean(0)
            score=float(conf+.075*b[4])
            if manual is not None:score-=np.linalg.norm(eyes-np.asarray(manual))*.9
            if score>best:best=score;winner=(b,points)
        if winner is None:raise ValueError('No reliable face found.')
        return winner

def portrait_crop(image,detector=None):
    """Frame the strongest reliable portrait without going past a source edge."""
    box,pts=(detector or Detector()).locate(image)
    if box[4]<.12 or pts[11:23,2].mean()<.35 or not np.isfinite(pts).all():
        raise ValueError('Could not locate a face reliably. Drag and zoom to frame it manually.')
    w,h=image.size
    ex,ey=pts[11:23,:2].mean(0)
    width=min(w,h*21/31)
    zoom=round(float(np.clip(width/max(1.,box[2]*w*1.14,box[3]*h*.86),1,3.8)),2)
    cw=width/zoom;ch=cw*31/21
    def pan(size,c,eye,pos):
        return float(np.clip((eye*size-pos*c)/(size-c),0,1)) if size-c>.01 else .5
    return [zoom,pan(w,cw,ex,.49),pan(h,ch,ey,.44)]

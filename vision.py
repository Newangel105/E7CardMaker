"""Local GGUF multimodal inference with the installed Windows llama.cpp ABI.
Run in a child process. No network, remote calls or generation outside the grid."""
import os,sys,hashlib,time,json
from pathlib import Path
from PIL import Image,ImageOps
HERE=Path(__file__).resolve().parent
ENGINE=Path('D:/EpicSevenAI/engine')
QDIR=ENGINE/'training/Qwen4-E7'
import e7runtime as f
import ctypes as C
import numpy as np
from e7runtime import P,S,I,B,Z,F,fn
DLL=f.DLL/'mtmd.dll'
if hashlib.sha256(DLL.read_bytes()).hexdigest().lower()!='31a95f32273750afd2cd3bd3c05739d27fd3c5107d39a4d5eab6ea024c7a0ed5':
    raise RuntimeError('Vision DLL changed. Check the installed mtmd.h ABI before running.')
mm=C.CDLL(str(DLL))
def api(name,r,*args):
    return fn('mtmd_'+name,r,*args,lib=mm)
Params=f.struct('Params',[(B,'gpu'),(P,'device'),(B,'timings'),(I,'threads'),(S,'image_marker media_marker'),(I,'flash'),(B,'warmup'),(I,'min max'),(P,'cb user'),(I,'batch'),(P,'progress data')])
Txt=f.struct('Txt',[(S,'text'),(Z,'size'),(B,'special parse')])
default=api('context_params_default',Params)
project=api('init_from_file',P,S,P,Params)
support=api('support_vision',B,P)
create_image=api('bitmap_init',P,I,I,P)
destroy_image=api('bitmap_free',None,P)
chunks=api('input_chunks_init',P)
free_chunks=api('input_chunks_free',None,P)
marker=api('default_marker',S)
encode=api('tokenize',I,P,P,P,P,Z)
n_tokens=api('helper_get_n_tokens',Z,P)
evaluate=api('helper_eval_chunks',I,P,P,P,I,I,I,B,P)
release=api('free',None,P)
PROMPT='Locate the midpoint of the visible eyes in this portrait. Divide the image into three equal horizontal bands. Answer only A (upper third), B (middle third), or C (lower third).'
class Vision:
    def __init__(self,visual=None,combined=None):
        self.ll=f.Frozen(ctx=512,threads=6,adapter=combined or QDIR/'E7-Qwen4-35B-A3B-output-LoRA.gguf')
        ll=self.ll
        if visual:
            self.extra=f.load_lora(ll.model,os.fsencode(visual))
            if not self.extra or f.apply_lora(ll.c,(P*2)(ll.ad,self.extra),2,(F*2)(1.,1.))!=0:
                raise RuntimeError('Cannot apply the visual adapter')
        prm=default()
        prm.gpu=prm.timings=prm.warmup=False
        prm.threads=6
        prm.min=16
        prm.max=96
        self.ctx=project(os.fsencode(f.Q.parent/'mmproj-BF16.gguf'),ll.model,prm)
        if not self.ctx or not support(self.ctx):
            raise RuntimeError('Qwen4 projector failed to load with this runtime')
        self.ids=np.asarray([ll.tokens(i).item() for i in 'ABC'],np.int32)
    def ask(self,image,question,choices='AB'):
        """Scores for a multiple-choice question about the image, one per choice letter."""
        ids=np.asarray([self.ll.tokens(i).item() for i in choices],np.int32)
        _,logits,_=self.predict(image,question,ids)
        return logits
    def predict(self,image,question=PROMPT,ids=None):
        ll=self.ll
        ids=self.ids if ids is None else ids
        im=image.convert('RGB')
        im.thumbnail((288,320),Image.Resampling.LANCZOS)
        raw=np.ascontiguousarray(im,dtype='uint8')
        bitmap=create_image(*im.size,raw.ctypes.data)
        if not bitmap:raise ValueError('Cannot create vision input')
        group=chunks()
        try:
            s=f.prompt(marker().decode()+'\n'+question).encode()
            text=Txt(s,len(s),False,True)
            err=encode(self.ctx,group,C.byref(text),(P*1)(bitmap),1)
            n=n_tokens(group)
            if err or n>490: raise ValueError(f'Cannot encode image. Status {err}, tokens {n}')
            f.clear(ll.mem,True)
            ll.hidden=None
            ll.expected=1
            pos=I()
            err=evaluate(self.ctx,ll.c,group,0,0,128,True,C.byref(pos))
            if err: raise ValueError(f'Vision decode failed. Status {err}')
            logits=np.ctypeslib.as_array(f.out_fn[1](ll.c,-1),shape=(ll.nv,)).copy()
            if ll.hidden is None or not np.isfinite(logits).all():raise ValueError('Missing Qwen output')
            return ll.hidden[-1].copy(),logits[ids].copy(),int(n)
        finally:
            free_chunks(group)
            destroy_image(bitmap)
    def close(self):
        release(self.ctx)
        self.ll.close()

def run():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('images',nargs='+',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--output',type=Path)
    opts=parser.parse_args()
    start=time.time()
    model=Vision(opts.weights)
    try:
        for i,path in enumerate(opts.images):
            with Image.open(path) as src:
                im=ImageOps.exif_transpose(src).convert('RGB')
            h,z,n=model.predict(im)
            p=np.exp(z-z.max());p/=p.sum()
            record=dict(file=path.name,band=int(z.argmax()),probs=p.tolist(),tokens=n,seconds=round(time.time()-start,2))
            if opts.output:
                opts.output.mkdir(exist_ok=True,parents=True)
                np.savez(opts.output/(path.stem+'.npz'),h=h,z=z,ids=model.ids)
            print(json.dumps(record),flush=True)
    finally:model.close()
if __name__=='__main__':run()

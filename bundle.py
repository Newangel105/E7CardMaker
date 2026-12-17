"""Read the E7-specific model data from regular GGUF v3 adapter metadata."""
from pathlib import Path
import base64,io,struct,hashlib,zipfile
import numpy as np
from proposal import Predictor,normalize
from common import card
MODEL_NAME='E7-Portrait-Qwen4-v2.gguf'
DEFAULT=Path(__file__).parent.resolve()/'models'/MODEL_NAME
def metadata(path):
    path=Path(path)
    if path.stat().st_size>64*1024*1024:
        raise ValueError('Choose the small E7 adapter, not a base model shard.')
    def readfmt(f,fmt):
        return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    def string(f):
        n=readfmt(f,'Q')
        if n>1500000:raise ValueError('Unexpected GGUF metadata length')
        return f.read(n).decode('utf-8')
    data={}
    with path.open('rb') as f:
        if f.read(4)!=b'GGUF' or readfmt(f,'I')!=3 or readfmt(f,'Q')!=2:
            raise ValueError('Expected an E7 Portrait GGUF adapter.')
        n=readfmt(f,'Q')
        if n>48:raise ValueError('Unrecognized E7 metadata.')
        for _ in range(n):
            key=string(f);typ=readfmt(f,'I')
            if typ==8:v=string(f)
            elif typ in (4,5,6):v=readfmt(f,{4:'I',5:'i',6:'f'}[typ])
            else:raise ValueError('Expected a local E7 Portrait adapter.')
            data[key]=v
        keys={'general.type':'adapter','general.architecture':'qwen4exp','adapter.type':'lora','e7.format':'portrait-v2'}
        if any(data.get(k)!=v for k,v in keys.items()):raise ValueError('This GGUF does not include an E7 shape model.')
        for name,shape in [('output.weight.lora_a',(2048,24)),('output.weight.lora_b',(24,248320))]:
            if string(f)!=name or readfmt(f,'I')!=2 or tuple(readfmt(f,'Q') for _ in range(2))!=shape or readfmt(f,'I')!=1:
                raise ValueError('Unexpected Qwen4 adapter tensor.')
            if readfmt(f,'Q')!=(0 if name.endswith('_a') else 24*2048*2):raise ValueError('Invalid tensor offset')
        start=((f.tell()+31)//32)*32
        if start+24*2*(2048+248320)!=path.stat().st_size:raise ValueError('Incomplete model file.')
        f.seek(start)
        if hashlib.sha256(f.read()).hexdigest()!=data['e7.tensor_hash']:raise ValueError('Weights failed the integrity check.')
    return data

class Bundle:
    def __init__(self,path=DEFAULT):
        self.path=Path(path).resolve()
        data=metadata(self.path)
        self.name=data['general.name'];self.calls=0;self.heads=[]
        for key in ('native','channel'):
            raw=base64.b64decode(data['e7.'+key],validate=True)
            if hashlib.sha256(raw).hexdigest()!=data['e7.'+key+'_hash']:raise ValueError('Damaged shape model.')
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                if len(z.infolist())!=5 or sum(t.file_size for t in z.infolist())>500000:raise ValueError('Invalid shape data.')
            pred=Predictor(io.BytesIO(raw))
            arrays=(pred.w,pred.b,pred.v,pred.c)
            # The heads rank the 12 shapes they were trained on. Newer kits append shapes
            # (glow in v2026.12.17.1), so the trained names must be the kit's first 12.
            if pred.names!=list(card.SHAPES)[:12] or any(t.shape!=s or not np.isfinite(t).all() for t,s in zip(arrays,[(400,112),(112,),(112,12),(12,)])):raise ValueError('Incompatible shape head.')
            self.heads.append(pred)
    def __call__(self,patch):
        self.calls+=1
        x=normalize(patch);scores=np.zeros(12)
        for coeff,m in zip((.70,.30),self.heads):
            z=np.maximum(x@m.w+m.b,0)@m.v+m.c
            a=np.exp(z-z.max());scores+=coeff*a/a.sum()
        return [self.heads[0].names[i] for i in np.argsort(-scores)]

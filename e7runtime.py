"""CPU output-layer LoRA. Reads this local build's llama.cpp ABI. Never writes the model."""
import ctypes as C, os, hashlib, sys, time, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent.resolve()
from paths import base_dir
DLL=ROOT/'runtime'
if not DLL.exists():DLL=Path.home()/'.unsloth/llama.cpp/build/bin/Release'
folder=base_dir()
if not folder:raise FileNotFoundError('Install the pinned Qwen4 base and projector in the setup window.')
Q=folder/'UD-IQ3_XXS'
MODEL=Q/'Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
assert hashlib.sha256((DLL/'llama.dll').read_bytes()).hexdigest()=='0e080ebc4b62dae6b237253c49f01e6f89086ab4511e063dbd66bf520a42ef2d','Check llama.h for the changed runtime before rebuilding the bindings'
C.windll.kernel32.SetErrorMode(0x0001|0x0002)
handle=os.add_dll_directory(str(DLL))
lib=C.CDLL(str(DLL/'llama.dll'))
gg=C.CDLL(str(DLL/'ggml.dll'))
P,I,F,B,Z,S=C.c_void_p,C.c_int32,C.c_float,C.c_bool,C.c_size_t,C.c_char_p
def struct(cls_name,fields):
    return type(cls_name,(C.Structure,),{'_fields_':[(k,t) for t,keys in fields for k in keys.split()]})
M=struct('M',[(P,'devices overrides'),(I,'n_gpu_layers split_mode load_mode lazy_mode main_gpu'),(P,'tensor_split callback userdata kv_overrides'),(B,'vocab_only check_tensors extra_bufts no_host no_alloc load_mtp'),(I,'cpu_host_buffer')])
CParams=struct('CParams',[(I,'n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq threads batchthreads ctx_type rope_scaling pooling attention flash'),(F,'freq_base freq_scale ext_factor attn_factor beta_fast beta_slow'),(I,'origctx'),(P,'cb_eval cb_user'),(I,'type_k type_v'),(Z,'moe_cache'),(F,'moe_share'),(I,'kv_resident'),(P,'abort_fn abort_data'),(B,'embeddings offload_kqv no_perf op_offload swa_full kv_unified'),(P,'samplers'),(Z,'nsampler'),(P,'other')])
Batch=struct('Batch',[(I,'n_tokens'),(P,'token embd pos n_seq_id seq_id logits')])
def fn(name,ret,*args,lib=lib):
    f=getattr(lib,name)
    f.restype=ret
    f.argtypes=args
    return f
pm=fn('llama_model_default_params',M)
pc=fn('llama_context_default_params',CParams)
init=fn('llama_backend_init',None)
load=fn('llama_model_load_from_file',P,S,M)
vocab=fn('llama_model_get_vocab',P,P)
n_vocab=fn('llama_vocab_n_tokens',I,P)
n_embd=fn('llama_model_n_embd',I,P)
tokenize=fn('llama_tokenize',I,P,S,I,P,I,B,B)
create=fn('llama_init_from_model',P,P,CParams)
get_memory=fn('llama_get_memory',P,P)
clear=fn('llama_memory_clear',None,P,B)
decode=fn('llama_decode',I,P,Batch)
out_fn=[fn('llama_get_'+x+'_ith',C.POINTER(F),P,I) for x in ('embeddings','logits')]
free=fn('llama_free',None,P)
model_free=fn('llama_model_free',None,P)
load_lora=fn('llama_adapter_lora_init',P,P,S)
apply_lora=fn('llama_set_adapters_lora',I,P,P,Z,P)
ggb=C.CDLL(str(DLL/'ggml-base.dll'))
get_name=fn('ggml_get_name',S,P,lib=ggb)
get_nbytes=fn('ggml_nbytes',Z,P,lib=ggb)
get_data=fn('ggml_backend_tensor_get',None,P,P,Z,Z,lib=ggb)
callback=C.CFUNCTYPE(B,P,B,P)
class Frozen:
    def __init__(self,ctx=512,threads=6,adapter=None):
        # CPU-only backends. Zen 3 supports the AVX2/FMA Haswell implementation.
        self.cpu=fn('ggml_backend_load',P,S,lib=gg)(os.fsencode(DLL/'ggml-cpu-haswell.dll'))
        assert self.cpu
        init()
        p=pm()
        p.n_gpu_layers=0
        p.load_mode=1
        p.lazy_mode=2
        p.extra_bufts=False
        p.no_host=True
        p.load_mtp=False
        self.model=load(os.fsencode(MODEL),p)
        if not self.model:raise RuntimeError('Model loading failed')
        self.v=vocab(self.model)
        self.nv=n_vocab(self.v)
        self.d=n_embd(self.model)
        assert self.d==2048 and self.nv==248320,(self.d,self.nv)
        a=pc()
        a.n_ctx=ctx
        a.n_batch=a.n_ubatch=128
        a.threads=a.batchthreads=threads
        # qwen4exp uses a wider 8192-dimensional recurrent state. Capture
        # only the final 2048-dimensional projection input via the public callback.
        def capture(t,ask,userdata):
            if ask:
                return get_name(t)==b'result_norm'
            n=get_nbytes(t)
            if n!=self.expected*2048*4: return False
            v=np.empty((self.expected,2048),dtype=np.float32)
            get_data(t,v.ctypes.data,0,n)
            self.hidden=v
            return True
        self.cb=callback(capture)
        a.cb_eval=C.cast(self.cb,P)
        a.embeddings=False
        a.offload_kqv=False
        a.op_offload=False
        a.pooling=0
        self.c=create(self.model,a)
        if not self.c:raise RuntimeError('Context creation failed')
        self.mem=get_memory(self.c)
        if adapter:self.attach(adapter)
    def attach(self,path,scale=1.):
        self.ad=load_lora(self.model,os.fsencode(path))
        assert self.ad,'Could not load adapter'
        assert apply_lora(self.c,(P*1)(self.ad),1,(F*1)(scale))==0
    def tokens(self,text):
        s=text.encode('utf-8')
        out=np.zeros(len(s)+24,np.int32)
        n=tokenize(self.v,s,len(s),out.ctypes.data,len(out),False,True)
        assert n>0
        return out[:n].copy()
    def features(self,ids,start=0,reset=True):
        if reset:clear(self.mem,True)
        ids=np.asarray(ids,dtype=np.int32,order='C')
        for off in range(0,len(ids),128):
            t=ids[off:off+128]
            flags=np.ones(len(t),np.int8)
            batch=Batch(len(t),t.ctypes.data,None,None,None,None,flags.ctypes.data)
            self.expected=len(t)
            self.hidden=None
            code=decode(self.c,batch)
            if code!=0:raise ValueError(('decode',code,off))
            for j in range(max(start-off,0),len(t)):
                assert self.hidden is not None, 'no final hidden state'
                h=self.hidden[j].copy()
                z=np.ctypeslib.as_array(out_fn[1](self.c,j),shape=(self.nv,)).copy()
                if not(np.isfinite(h).all() and np.isfinite(z).all()):raise ValueError('Nonfinite output')
                yield h,z
    def close(self):
        free(self.c)
        model_free(self.model)
def prompt(text):
    return '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think></think>'

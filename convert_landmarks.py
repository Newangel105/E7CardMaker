"""Convert the verified hysts W18 safetensors to a CPU ONNX graph. See NOTICES.md."""
import sys,json,struct
from pathlib import Path
import numpy as np
root=Path(__file__).parent.resolve()
sys.path.insert(0,str(root/'landmark-deps'))
from onnx import helper as H,numpy_helper as N,TensorProto,checker,save
data=(root/'models/hr.safetensors').read_bytes()
offset=8+struct.unpack('<Q',data[:8])[0]
meta=json.loads(data[8:offset])
nodes=[];init=[];seen=set()
def const(k,array):
    if k not in seen:
        init.append(N.from_array(np.ascontiguousarray(array),k));seen.add(k)
    return k
def weight(k):
    info=meta[k]
    start,end=info['data_offsets'];assert info['dtype']=='F32'
    return const(k,np.frombuffer(data,dtype='<f4',count=(end-start)//4,offset=start+offset).reshape(info['shape']))
def op(name,*xs,**args):
    v=f'a{len(nodes)}'
    nodes.append(H.make_node(name,list(xs),[v],**args))
    return v
def conv(x,key,norm=None,stride=1,act=True):
    k=meta[key+'.weight']['shape'][2]//2
    params=[weight(key+'.weight')]
    if key+'.bias' in meta:params.append(weight(key+'.bias'))
    y=op('Conv',x,*params,strides=[stride]*2,pads=[k]*4)
    if norm:
        y=op('BatchNormalization',y,*[weight(norm+'.'+r) for r in ('weight','bias','running_mean','running_var')],epsilon=1e-5)
    return op('Relu',y) if act else y
def layer(x,key,**kwargs):return conv(x,key+'.0',key+'.1',**kwargs)
def enlarge(x,factor):
    if factor==1:return x
    scales=const('factor'+str(factor),np.array([1,1,factor,factor],'f'))
    return op('Resize',x,'',scales,mode='linear',coordinate_transformation_mode='half_pixel')
def block(x,key,big=False):
    a=conv(x,key+'.conv1',key+'.bn1')
    b=conv(a,key+'.conv2',key+'.bn2',act=big)
    if big:b=conv(b,key+'.conv3',key+'.bn3',act=False)
    if key+'.downsample.0.weight' in meta:x=layer(x,key+'.downsample',act=False)
    return op('Relu',op('Add',x,b))
x='image'
for i in ('1','2'):x=conv(x,'backbone.conv'+i,'backbone.bn'+i,2)
for i in range(4):x=block(x,'backbone.layer1.'+str(i),True)
br=[layer(x,'backbone.transition1.0'),layer(x,'backbone.transition1.1.0',stride=2)]
for count,reps in [(2,1),(3,4),(4,3)]:
    if count>2:br.append(layer(br[-1],f'backbone.transition{count-1}.{count-1}.0',stride=2))
    for j in range(reps):
        key=f'backbone.stage{count}.{j}'
        for k in range(count):
            for m in range(4):br[k]=block(br[k],f'{key}.branches.{k}.{m}')
        out=[]
        for i in range(count):
            total=None
            for k,x in enumerate(br):
                suffix=f'{key}.fuse_layers.{i}.{k}'
                if k>i:x=enlarge(layer(x,suffix,act=False),2**(k-i))
                if k<i:
                    for m in range(i-k):x=layer(x,suffix+'.'+str(m),stride=2,act=m<i-k-1)
                total=x if total is None else op('Add',total,x)
            out.append(op('Relu',total))
        br=out
y=op('Concat',*[enlarge(x,2**i) for i,x in enumerate(br)],axis=1)
y=layer(y,'keypoint_head.final_layer')
y=conv(y,'keypoint_head.final_layer.3',act=False)
def desc(n,shape):return H.make_tensor_value_info(n,TensorProto.FLOAT,shape)
missing=[k for k in meta if k not in seen and k!='__metadata__' and not k.endswith('tracked')]
assert not missing,missing[:4]
g=H.make_graph(nodes,'hysts-W18',[desc('image',[1,3,256,256])],[desc(y,[1,28,64,64])],init)
m=H.make_model(g,opset_imports=[H.make_opsetid('',17)],ir_version=9)
checker.check_model(m)
save(m,str(root/'models/landmarks-w18.onnx'))
print('Converted',len(nodes),'operations,',len(init),'tensors')

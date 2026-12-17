"""Train only the utility scorer. Hold out the entire Psyche card and all its variants."""
from common import *
from retention import MODEL,infer,score
from planner import Plan
from landmarks import Detector
import json,time,os
from fit import setup
rng=np.random.default_rng(77403)
root=Path(os.environ.get('E7_TRAINING_ENGINE','D:/EpicSevenAI/engine'))
dist=root/'input/examples'
training=sorted((root/'output/video-studies').glob('*/card.json'))+[dist/'kita.json']
validation=[dist/'psyche.json']
detector=Detector()
def pairs(files,n):
    X=[];Y=[]
    for path in files:
        ls=card.read(path)['layers']
        target=native(ls,(840,1240))
        plan=Plan(target,detector=detector)
        start,_=setup(target,168,None)
        for rep in range(n):
            # Mask a random subset of the clean layers, vary opacity and pose a little,
            # then insert spurious native marks with the same geometry distribution.
            kept=rng.random(len(ls))>.35
            kept[0]=True
            cases=[]
            for i,l in enumerate(ls):
                if not kept[i]:continue
                a=dict(l)
                if i and rep%3:
                    a['x']=float(np.clip(a['x']+rng.normal(0,.0023),0,1))
                    a['y']=float(np.clip(a['y']+rng.normal(0,.0017),0,1))
                    a['opacity']=round(float(np.clip(a['opacity']*rng.uniform(.86,1.08),.01,1)),2)
                cases.append((i,a,1))
            for _ in range(min(130-len(cases),max(3,len(ls)//3))):
                i=int(rng.integers(len(ls)))
                a=dict(ls[i])
                a['x']=float(np.clip(a['x']+rng.normal(0,.087),0,1))
                a['y']=float(np.clip(a['y']+rng.normal(0,.063),0,1))
                if rng.random()<.54:a['color']=str(rng.choice(card.PALETTE))
                if rng.random()<.56:a['opacity']=round(float(rng.uniform(.035,.39)),2)
                # Synthetic extras never leak into the clean target.
                cases.append((rng.uniform(1,len(ls)+1),a,0))
            cases.sort(key=lambda c:c[0])
            z=start.copy()
            if rep%4:
                z=setup(target.filter(ImageFilter.GaussianBlur(float(rng.uniform(.2,3.8)))),168,None)[0]
                z=np.clip(z+rng.normal(0,.014,(1,1,3)).astype('f'),0,1)
            features=score([k[1] for k in cases],z,plan,training=True)
            visible=features[:,5]>.006
            X.extend(features[visible]);Y.extend(np.array([k[2] for k in cases])[visible])
        print(path.parent.name,path.name,len(X),flush=True)
    return np.asarray(X,'f'),np.asarray(Y,'f')
x,y=pairs(training,22)
test,truth=pairs(validation,7)
mu=x.mean(0);sd=x.std(0).clip(.01)
a=np.clip((x-mu)/sd,-5,5)
w=rng.normal(0,.18,(x.shape[1],18)).astype('f');b=np.zeros(18,'f')
v=rng.normal(0,.21,18).astype('f');c=np.array(0.,'f')
weights=(mu,sd,w,b,v,c)
params=[w,b,v,c];mom=[0]*4;vel=[0]*4
for step in range(1,901):
    idx=rng.integers(len(y),size=192)
    u=a[idx];r=y[idx];h=np.tanh(u@w+b)
    g=(1/(1+np.exp(-(h@v+c)))-r)/len(r)
    g*=np.where(r>0,.5/y.mean(),.5/(1-y.mean()))
    back=g[:,None]*v*(1-h*h)
    for j,d in enumerate([u.T@back+.0006*w,back.sum(0),h.T@g+.0006*v,g.sum()]):
        mom[j]=.9*mom[j]+.1*d;vel[j]=.999*vel[j]+.001*d*d
        params[j]-=.007*(mom[j]/(1-.9**step))/np.sqrt(vel[j]/(1-.999**step)+1.e-7)
p=infer(test,weights)
metrics=dict(train_visible=len(x),test_visible=len(test),held_out='Psyche',train_sources=len(training),
    accuracy=float(np.mean((p>=.5)==truth)),majority=float(max(truth.mean(),1-truth.mean())),
    retained_recall=float(np.mean(p[truth==1]>=.5)),extra_recall=float(np.mean(p[truth==0]<.5)),
    objective='Distinguish retained construction layers from inserted synthetic patches. Not a portrait likeness score.')
print(metrics)
out=dict(zip(['center','scale','w','b','v','c'],[v.tolist() for v in weights]))
out.update(metrics=metrics,version=1)
MODEL.parent.mkdir(exist_ok=True)
MODEL.write_text(json.dumps(out),encoding='utf-8')
MODEL.with_name('retention-metrics.json').write_text(json.dumps(metrics,indent=2))


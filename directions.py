"""Local artist controls. Interpret supported phrases and weight the native fitting objective."""
import re
from common import np,Image,ImageFilter,find_focus,focus_at
WORDS={
'lightning':r'light(?:n?ing)?s?|electric(?:ity|al)?|sparks?|bolts?|glow(?:ing)?|vfx|effects?|fx|flares?|aura|flames?|thunder|energy',
'background':r'backgrounds?|backdrop|scenery|bg',
'face':r'face|facial|expression|portrait|jaw|chin|cheeks?|mouth|lips?|nose',
'eyes':r'eyes?|pupils?|irises?|gaze|eyebrows?|brows?|lashes',
'hair':r'hair(?:line)?|bangs?|ponytail|fringe|locks?',
'skin':r'skin|complexion|skin tone|arms?|shoulders?',
'silhouette':r'silhou?e?t+t?e?s?|silhuete|outlines?|contours?|silouette|edges?|silhouette',
}
IGNORE=r"(?:ignore|ignoring|remove|skip|hide|omit|avoid|without|drop|suppress|reduce|no|less|disregard|exclude|don'?t (?:draw|include|use|render|add|focus on)|deprioriti[sz]e)"
PRIORITY=r'(?:focus(?:ing)?(?: on)?|emphasi[sz]e|keep|prioriti[sz]e|preserve|detail|more|except|concentrate(?: on)?|prefer|accentuate)'
def interpret(text):
    # Recognize phrases in reading order. Never send text to a shell or remote model.
    text=text.lower().replace('’',"'").replace('lightening','lightning')
    terms=[('skip',IGNORE),('prefer',PRIORITY)]+list(WORDS.items())
    regex='|'.join('(?P<'+k+r'>\b(?:'+v+r')\b)' for k,v in terms)+r'|(?P<reset>[.;!\n])'
    mode='default';out={}
    for m in re.finditer(regex,text):
        k=m.lastgroup
        if k in ('skip','prefer','reset'):
            mode=k if k!='reset' else 'default'
        else:
            action=mode
            tail=text[m.end():]
            if re.match(r'\s*(?:off|removed|ignored|unimportant)\b',tail):action='skip'
            if action=='default':action='prefer'
            out[k]=action
    return {s:[k for k in WORDS if out.get(k)==s] for s in ('skip','prefer')}
def summary(data):
    pieces=[]
    if data['skip']:pieces.append('Reduce '+', '.join(data['skip']))
    if data['prefer']:pieces.append('Prioritize '+', '.join(data['prefer']))
    return '   •   '.join(pieces)
def smooth(v,r):
    return np.asarray(Image.fromarray((np.clip(v,0,1)*255+.5).astype('uint8')).filter(ImageFilter.GaussianBlur(r)),dtype='f')/255
def effects(im):
    """Estimate luminous electric streaks. Preserve isolated catchlights and warm midtones."""
    base=im.resize((378,558),Image.Resampling.LANCZOS)
    px=np.asarray(base,dtype='f')/255
    red,green,blue=px.transpose(2,0,1)
    warm=(red>.84)&(green>.465)&(red-blue>.2)&(green>blue+.045)
    cold=(blue>.88)&(green>.70)&(red<.64)&(blue-red>.24)
    bright=np.maximum.reduce([red,blue,green])
    intensity=np.minimum.reduce([red,blue,green])
    nearby=smooth((warm|cold).astype(float),4)
    seed=warm|cold|((intensity>.71)&(nearby>.075))
    tight=smooth(seed,5)
    bloom=smooth(seed,18)
    mask=np.maximum(np.clip((tight-.055)*4.6,0,1),np.clip((bloom-.115)*4,0,1))
    mask=np.maximum(mask,((bright>.95)&(bloom>.055)&seed).astype('f'))
    mask=smooth(mask,2.2)
    if np.mean(mask)<.002:return im,np.zeros_like(mask)
    # Interpolate low-frequency surrounding tones through luminous regions using a
    # confidence-weighted image pyramid. The source bytes and comparison stay unchanged.
    confidence=(1-mask)**4
    rgb=px.copy()
    for radius in (58,29,14,7):
        den=smooth(confidence,radius)
        estimated=np.stack([smooth(px[:,:,i]*confidence,radius)/np.maximum(.008,den) for i in range(3)],axis=-1)
        if radius==58:default=np.median(px[mask<.18],axis=0) if (mask<.18).any() else np.array([.25,.18,.16])
        else:default=rgb
        mix=np.clip((den-.025)*6,0,1)[:,:,None]
        rgb=np.clip(estimated*mix+default*(1-mix),0,1).astype('f')
    fill=Image.fromarray(np.uint8(rgb*255+.5)).resize(im.size,Image.Resampling.BICUBIC)
    alpha=Image.fromarray(np.uint8(mask*255+.5)).resize(im.size,Image.Resampling.BILINEAR)
    return Image.composite(fill,im,alpha),mask
class Focus(tuple):
    def __new__(cls,region,weights):
        obj=super().__new__(cls,region);obj.weights=Image.fromarray(weights.astype('f'));return obj
def guide(im,text,probs=None,manual=None):
    observed=interpret(text)
    down=set(observed['skip']);up=set(observed['prefer'])
    if 'lightning' in down:target,mask=effects(im)
    else:target=im;mask=np.zeros((558,378),'f')
    region=focus_at(*manual) if manual else find_focus(target,probs)
    if not down and not up:return im,region,observed
    cx=region[0]+region[2]/2;cy=region[1]+region[3]/2
    yy,xx=np.mgrid[:558,:378]
    x=(xx+.5)/378-cx;y=(yy+.5)/558-cy
    face=np.exp(-((x/.33)**2+((y-.06)/.215)**2))
    eyes=np.exp(-((x/.29)**4+(y/.095)**2))
    head=np.exp(-((x/.48)**2+((y+.05)/.315)**2))
    cur=target.resize((378,558))
    pix=np.asarray(cur,dtype='f')/255
    red,green,blue=pix.transpose(2,0,1)
    skin=np.clip((red-blue+.01)*4.5,0,1)*np.clip((red-.12)*4,0,1)*np.clip((red-green+.055)*6,0,1)
    hair=np.clip((head-.62*face)*1.6,0,1)*np.clip(1.3-.85*skin,.2,1)
    blurred=np.asarray(cur.filter(ImageFilter.GaussianBlur(2.4)),dtype='f')/255
    contour=np.clip(np.linalg.norm(pix-blurred,axis=2)*4.7,0,1)
    fore=np.clip(head+skin*.67,0,1)
    parts={'face':face,'eyes':eyes,'hair':hair,'skin':skin,'silhouette':contour*(.35+.65*fore),'background':1-fore}
    if 'lightning' in up:parts['lightning']=effects(im)[1]
    weight=np.ones_like(mask)
    for k in up:
        if k in parts:weight+=parts[k]*(1.85 if k=='eyes' else 1.15)
    for k in down:
        if k in parts:weight*=1-.88*parts[k]
    if 'lightning' in down:
        # Smooth fill still receives a small constraint, preventing stray colored edges.
        weight*=1-.95*mask
    observed.update(suppressed_pct=round(float(mask.mean()*100),2))
    return target,Focus(region,np.clip(weight,.025,7)),observed

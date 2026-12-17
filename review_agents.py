"""Automatic surface, contour, and layer review. Each proposal is independently rendered and judged."""
from common import as_card
from judging import Judge
import paint_agent,contour_agent,surface_agent,lines_agent
import numpy as np
def simple(v):
    if isinstance(v,dict):return {str(k):simple(z) for k,z in v.items()}
    if isinstance(v,(list,tuple)):return [simple(z) for z in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v
def run(plan,layers,notify=None,judge=None,quality='balanced'):
    if judge is None:judge=Judge(plan)
    current=layers
    initial=accepted=judge.measure(current)
    log=[]
    for name,label,proposal in [('surface','Unifying paint on smooth surfaces',surface_agent.revise),
                                ('contour','Recovering missing contours',contour_agent.revise),
                                ('lines','Comparing alternative lines and fills',lambda p,l:lines_agent.revise(p,l,judge,quality)),
                                ('paint','Ranking shading against important features',paint_agent.revise)]:
        if notify:notify(label)
        trial,report=proposal(plan,list(current))
        as_card(trial)
        if len(trial)>len(current):raise ValueError('Review exceeded construction budget')
        measured=judge.measure(trial)
        allowed,reason=judge.choose(accepted,measured)
        if allowed and not judge.choose(initial,measured)[0]:allowed=False;reason='original retained by guard'
        if trial==current:allowed=False;reason='no safe replacement'
        log.append(dict(check=name,accepted=allowed,reason=reason,proposed=measured,details=report))
        if allowed:current=trial;accepted=measured
    return current,simple(dict(initial=initial,final=accepted,rules=judge.rules,checks=log))

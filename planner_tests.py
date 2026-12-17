"""Regression tests for the budget planner without study material or a Qwen install."""
import unittest
from planner import Plan,allocate
from construct import construct
from common import *
from landmarks import portrait_crop
from directions import interpret
class Stub:
    def __init__(self,right=.95):self.right=right
    def locate(self,im,*args):
        points=np.array([[.50,.40,.96]]*28)
        points[2,:2]=[.5,.67]
        points[11:17,0]=.31;points[17:23,0]=.69
        points[17:23,2]=self.right
        points[23:28,1]=.54
        return (.5,.42,.68,.52,.9),points
class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.im=Image.new('RGB',(840,1240),(180,135,105))
    def test_exact_budget(self):
        for v in (1.,.04):
            plan=Plan(self.im,detector=Stub(v))
            for n in range(131):
                phases=plan.phases(n)
                self.assertEqual(sum(m for _,_,m in phases),n)
                self.assertTrue(all(m>0 for _,_,m in phases))
            keys=[k for k,_,_ in plan.phases(130)]
            self.assertEqual('right' in keys,v==1.)
            self.assertLess(keys.index('mouth'),keys.index('finish'))
            self.assertLess(keys.index('hair'),keys.index('left'))
    def test_directions(self):
        self.assertEqual(interpret('Ignore lightning, focus on eyes and hair'),dict(prefer=['eyes','hair'],skip=['lightning']))
        plan=Plan(self.im,request='reduce background. focus on eyes',detector=Stub())
        self.assertTrue(np.all(np.isfinite(plan.groups['global_w'])))
    def test_manual(self):
        plan=Plan(self.im,manual=[.2,.9],detector=Stub())
        self.assertIsNone(plan.p)
        self.assertTrue(np.allclose(plan.center,[.2,.9]))
    def test_crop(self):
        for size in [(500,150),(150,500),(480,480)]:
            zoom,x,y=portrait_crop(Image.new('RGB',size),Stub())
            self.assertTrue(1<=zoom<=3.8 and 0<=x<=1 and 0<=y<=1)
    def test_visibility_cost(self):
        from economy import cost,contributions
        from fit import render,KIT,setup
        p=Plan(self.im,detector=Stub())
        ls=[dict(type='circle',x=.3+i*.06,y=.31+i*.02,width=.64,height=.55,rotation=14*i,
                  color=card.PALETTE[2*i],opacity=.84) for i in range(7)]
        ls[2]=dict(ls[1],opacity=1.)
        ref,_=setup(self.im,378,None)
        score=cost(ref,p)
        def loss(sequence):return score(render.render(sequence,KIT/'shapes',(378,558)))
        initial=loss(ls)
        audit=contributions(ls,ref,p)
        for i,r in enumerate(audit):
            direct=loss(ls[:i]+ls[i+1:])-initial
            self.assertAlmostEqual(r['loss_increase'],direct,delta=.000002)
    def test_guide(self):
        from sketch import sketch
        from PIL import ImageDraw
        ImageDraw.Draw(self.im).ellipse((30,70,510,480),fill='white')
        guide,w=sketch(self.im)
        self.assertEqual(guide.size,(504,744))
        self.assertGreater(w.max(),.15)
    def test_close_tie_and_guard(self):
        from judging import Judge
        plan=Plan(self.im,detector=Stub())
        j=Judge(plan)
        scores=dict.fromkeys(j.rules['weights'],70.)
        a=dict(layers=70,scores=scores,total=70.)
        b=dict(layers=69,scores=scores,total=69.99)
        self.assertTrue(j.choose(a,b)[0])
        b.update(scores=dict(scores,face=69.),total=71.)
        self.assertFalse(j.choose(a,b)[0])
    def test_ranker(self):
        from retention import score
        from fit import setup
        p=Plan(self.im,detector=Stub())
        test=[dict(type='circle',x=.6,y=.55,width=.55,height=.55,rotation=14,color='#000000',opacity=.78)]
        s=score(test,setup(self.im,378,None)[0],p)
        self.assertTrue(len(s)==1 and np.isfinite(s).all() and 0<=s[0]<=1)
    def test_small(self):
        p=Plan(self.im,detector=Stub(.03))
        for n in (1,10,12,25,30):
            progress=[]
            out,desc,_=construct(p,n,'draft',None,lambda x,*_:progress.append(x))
            self.assertTrue(1<=len(out)<=n)
            as_card(out)
            self.assertEqual(progress,sorted(progress))
if __name__=='__main__':unittest.main()

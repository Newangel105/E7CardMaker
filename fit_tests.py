"""Smoke and regression tests for the Windows fitter. Uses synthetic native shapes."""
import unittest
import numpy as np
from PIL import Image
from fit import card,render,KIT,GROUND,alpha_tile,apply,fit,setup

class FitterTests(unittest.TestCase):
    def setUp(self):
        self.layers=[]
        for i,k in enumerate(card.SHAPES):
            self.layers.append(dict(type=k,x=.01+(i%4)*.32,y=.06+(i//4)*.87/max(1,(len(card.SHAPES)-1)//4),width=.275,height=.195,
                                    rotation=i*27.3,color=card.PALETTE[(2*i)%26],opacity=round(.69+i*.02,2)))
        self.ref=Image.fromarray(np.uint8(.5+255*render.render(self.layers,KIT/'shapes')))
    def test_mask_tile(self):
        canvas=np.empty((558,378,3),np.float32);canvas[:]=GROUND
        for layer in self.layers:apply(canvas,alpha_tile(layer,378,558))
        np.testing.assert_array_equal(canvas,render.render(self.layers,KIT/'shapes',(378,558)))
    def test_validation(self):
        for limit in (0,-2,131):
            with self.assertRaises(ValueError):fit(self.ref,limit=limit)
        with self.assertRaises(ValueError):fit(self.ref,limit=2,initial=self.layers)
        with self.assertRaises(ValueError):fit(self.ref,focus=(0,0,float('nan'),1))
        with self.assertRaises(ValueError):fit(self.ref,quality='x')
    def test_early_stop(self):
        def stop(*args):
            raise InterruptedError
        with self.assertRaises(InterruptedError):fit(self.ref,progress=stop)
    def test_same_seed(self):
        record=[];predictions=[]
        def progress(f,text,layers):
            record.append(f)
            if layers:
                c=card.new_card();c['layers']=layers;card.validate(c)
        def predictor(patch):
            self.assertTrue(patch.ndim==2 and patch.max()<=1.00001 and patch.min()>=0)
            predictions.append(True)
            return list(card.SHAPES)
        kwargs=dict(quality='draft',limit=10,seed=5,predictor=predictor)
        layers=fit(self.ref,progress=progress,**kwargs)
        self.assertTrue(len(layers)<=10 and predictions)
        self.assertEqual(record,sorted(record))
        self.assertEqual(record[-1],1.)
        self.assertEqual(layers,fit(self.ref,**kwargs))
    def test_resume_no_regression(self):
        ls=fit(self.ref,quality='draft',limit=len(self.layers),initial=self.layers)
        ref,w=setup(self.ref,378,None)
        def loss(layers):
            return np.mean(w*np.sum((render.render(layers,KIT/'shapes',(378,558))-ref)**2,axis=-1))
        self.assertLessEqual(loss(ls),loss(self.layers))
    def test_solid(self):
        for rgb in [(235,231,232),(255,255,255),(0,0,0)]:
            out=fit(Image.new('RGB',(84,124),rgb),limit=14,quality='draft')
            self.assertTrue(1<=len(out)<=14)

if __name__=='__main__':unittest.main()

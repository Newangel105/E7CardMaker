"""Synthetic tests for the optional scene, form and colour modes."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
from common import native, as_card
from fit import RGB
from form_candidates import propose
from reallocate import reallocate
from scene_planes import base_layers,choose,coverage,prepare


def ground(rgb):
    return dict(R=np.zeros((558,378),'f'),bg_layer=(np.array(rgb,dtype='f'),1.),bg=np.array(rgb,dtype='f'))


class PlaneTests(unittest.TestCase):
    def test_mix_needs_benefit(self):
        for c in RGB:
            self.assertIsNone(choose(c,c,RGB))
        scene=np.float32([.34,.76,.82])
        pair,shown=choose(scene,np.float32([1,1,1]),RGB)
        a=ground([1,1,1])
        a.update(scene_layers=pair,bg=shown)
        layers=base_layers(a)
        self.assertEqual(len(layers),2)
        as_card(layers)
        for size in [(378,558),(840,1240)]:
            pix=np.asarray(native(layers,size))
            self.assertLess(float(np.max(abs(pix-shown*255))),1.)
        self.assertEqual(coverage(layers,a)['within_12_pct'],100.)

    def test_explicit_background_unchanged(self):
        a=dict(R=None,M=None)
        prepare(a,Image.new('RGB',(84,124),'white'))
        self.assertEqual(a,dict(R=None,M=None))
        self.assertFalse(base_layers(a))
        self.assertIsNone(coverage([],a))
        p=SimpleNamespace(instructions=dict(prefer=['background']),flat=False)
        self.assertEqual(propose(p,130)[0],[])

    def test_skip_missing_map_and_small_budget(self):
        p=SimpleNamespace(parts=lambda w,h:None,flat=False)
        for n in (33,130):
            self.assertFalse(propose(p,n)[0])

    def test_keep_anchor_group_when_replacing_backdrop(self):
        a=ground([0,0,0])
        a.update(painted=None,E=np.zeros_like(a['R']))
        a['R'][:,100:250]=1.
        old=base_layers(ground([1,1,1]))[0]
        fill=dict(old,type='circle',width=.25,height=.45,color='#eba27f')
        tint=dict(fill,color='#ff65bb',opacity=.17)
        plan=SimpleNamespace(character=a,intended=None)
        def identity(start,ref,importance,limit,q,rng,predictor,frozen,notify):
            self.assertEqual(frozen,3)
            return start,{}
        with patch('joint.improve',side_effect=identity):
            result,log=reallocate([old,fill,tint],plan,3,1,None,anchors=3,anchor_bg=1)
        self.assertEqual(log['locked_after'],3)
        self.assertEqual(result[1:],[fill,tint])
        self.assertEqual(result[0]['color'],'#000000')

    def test_no_room_for_tint(self):
        a=ground([0,0,0])
        a.update(painted=None,E=np.zeros_like(a['R']),scene_layers=[(RGB[0],1.),(RGB[1],.5)])
        old=base_layers(ground([1,1,1]))
        result,log=reallocate(old,SimpleNamespace(character=a),1,1,None)
        self.assertEqual(result,old)
        self.assertEqual(log['dropped'],0)


if __name__=='__main__':unittest.main()


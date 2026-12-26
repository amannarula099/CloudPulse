import unittest
import numpy as np
from cloudvision.detector import Detection, decode, preprocess
from cloudvision.tracker import Tracker
from cloudvision.counting import CounterLines, Line

def detection(x=40,y=40,cls=2): return Detection(np.array([x,y-10,x+10,y],float),.9,cls)

class DetectorTests(unittest.TestCase):
    def test_preprocess(self):
        f=np.zeros((200,400,3),np.uint8); f[:]=[10,20,30]
        x,s=preprocess(f)
        self.assertEqual(x.shape,(1,3,416,416)); self.assertTrue(x.flags.c_contiguous)
        np.testing.assert_array_equal(x[0,:,0,0],[10,20,30]); self.assertEqual(x[0,0,-1,0],114)
        self.assertEqual(s,1.04)
    def test_decode_rescale_and_strides(self):
        for index,stride in [(0,8),(2704,16),(3380,32)]:
            raw=np.zeros((1,3549,85),np.float32)
            raw[0,index,:4]=[2,3,np.log(2),np.log(4)]; raw[0,index,4]=1; raw[0,index,7]=.9
            d=decode(raw,.5,(1000,1000,3))[0]
            np.testing.assert_allclose(d.box,np.array([1,1,3,5])*stride/.5,atol=1e-4)
    def test_strongest_class_and_invalid(self):
        r=np.zeros((1,3549,85),np.float32); r[0,0,4]=1; r[0,0,7]=.8; r[0,0,5]=.9
        self.assertEqual(decode(r,1,(416,416)),[])
        r[0,0,5]=0; r[0,0,2]=np.inf
        self.assertEqual(decode(r,1,(416,416)),[])
        self.assertEqual(decode(np.zeros_like(r),1,(416,416)),[])

class TrackerTests(unittest.TestCase):
    def test_empty_expiry(self):
        t=Tracker(max_age=.5); self.assertEqual(t.update([],0),[])
        t.update([detection()],.1); self.assertFalse(t.update([],.2)[0].observed)
        self.assertEqual(t.update([],.7),[])
        self.assertEqual(t.update([detection()],.8)[0].id,2)
    def test_gate_and_label_continuity(self):
        t=Tracker(min_hits=2); t.update([detection()],0)
        tracks=t.update([detection(41,40,7)],.1)
        self.assertEqual(tracks[0].id,1); self.assertEqual(tracks[0].class_id,2); self.assertTrue(tracks[0].confirmed)
        t.update([detection(800,800)],.2); self.assertEqual(len(t.tracks),2)
    def test_timestamp(self):
        t=Tracker(); t.update([],1)
        with self.assertRaises(ValueError): t.update([],0)

class CountingTests(unittest.TestCase):
    def setUp(self):
        self.counter=CounterLines([Line('road',(.2,.5),(.8,.5),'down')],band=.02,max_gap=.5)
        self.t=Tracker(min_hits=1).update([detection()],0)[0]
    def observe(self,x,y,time,observed=True):
        self.t.observed_box=np.array([x-5,y-10,x+5,y]); self.t.observed=observed
        return self.counter.update([self.t],time,100,100)
    def test_down_and_repeat(self):
        self.observe(50,40,0); self.assertEqual(self.observe(50,60,.1)[0]['direction'],'down')
        self.assertEqual(self.observe(50,40,.2),[]); self.assertEqual(sum(self.counter.totals.values()),1)
    def test_up(self):
        self.observe(50,60,0); self.assertEqual(self.observe(50,40,.1)[0]['direction'],'up')
    def test_jitter(self):
        for i,y in enumerate([49,51,50,49,51]): self.assertEqual(self.observe(50,y,i*.1),[])
    def test_segment(self):
        self.observe(90,40,0); self.assertEqual(self.observe(90,60,.1),[])
    def test_prediction(self):
        self.observe(50,40,0); self.assertEqual(self.observe(50,60,.1,False),[])
    def test_gap(self):
        self.observe(50,40,0); self.assertEqual(self.observe(50,60,1),[])
    def test_unconfirmed(self):
        self.t.confirmed=False; self.observe(50,40,0); self.t.confirmed=True
        self.assertEqual(self.observe(50,60,.1),[])
    def test_invalid_line(self):
        with self.assertRaises(ValueError): Line('bad',(0,0),(float('nan'),1),'up')


class AdditionalRegressionTests(unittest.TestCase):
    def test_velocity_prediction(self):
        tracker=Tracker(min_hits=2)
        for i in range(6): tracker.update([detection(40+i*2)],i*.1)
        last=tracker.tracks[0].box[0]
        predicted=tracker.update([],.6)[0]
        self.assertGreater(predicted.box[0],last)
        self.assertFalse(predicted.observed)
        self.assertEqual(tracker.update([detection(54)],.7)[0].id,1)
    def test_clip_and_nms(self):
        r=np.zeros((1,3549,85),np.float32)
        for i in (0,1):
            r[0,i,:4]=[2-i,2,np.log(8),np.log(8)]
            r[0,i,4]=1; r[0,i,7]=.9-i*.1
        result=decode(r,1,(40,40,3))
        self.assertEqual(len(result),1)
        np.testing.assert_array_equal(result[0].box,[0,0,40,40])
    def test_band_anchor_and_gap(self):
        c=CounterLines([Line('r',(.2,.5),(.8,.5),'down')],band=.02,max_gap=.5)
        t=Tracker(min_hits=1).update([detection()],0)[0]
        for time,y in [(0,40),(.1,50),(.2,51)]:
            t.observed_box=detection(45,y).box; c.update([t],time,100,100)
        t.observed_box=detection(45,60).box
        self.assertEqual(len(c.update([t],.3,100,100)),1)
        c=CounterLines([Line('r',(.2,.5),(.8,.5),'down')],max_gap=.5)
        for time,y in [(0,40),(.4,50),(.8,50),(1,60)]:
            t.observed_box=detection(45,y).box; c.update([t],time,100,100)
        self.assertEqual(c.events,[])

if __name__=='__main__': unittest.main()

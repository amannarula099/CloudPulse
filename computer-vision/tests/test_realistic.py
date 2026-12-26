import json
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
from cloudvision.detector import Detection
from cloudvision.tracker import Tracker
from cloudvision.legacy_tracker import Tracker as LegacyTracker
from cloudvision import cache


def trajectory(frame, vehicle=0, speed=15, scale=1):
    # 1080p source geometry, moving and expanding boxes, deterministic jitter.
    w = 100 + frame*.35; h = 75 + frame*.25
    x = 500 + vehicle*118 + frame*2 + np.sin(frame*2+vehicle)*1.5
    y = 100 + frame*speed + np.cos(frame*1.7+vehicle)*1.5
    return Detection(np.array([x-w/2,y-h/2,x+w/2,y+h/2])*scale,.9,7 if frame%11==5 else 2)

class RealisticTests(unittest.TestCase):
    def test_motion_sizes_jitter_and_gaps(self):
        for speed in (5,15,25):
            for scale in (.5,1,2):
                with self.subTest(speed=speed,scale=scale):
                    t=Tracker(); ids=set()
                    for f in range(36):
                        tracks=t.update([] if f in (12,13,25) else [trajectory(f,speed=speed,scale=scale)],f/30)
                        ids.update(x.id for x in tracks if x.observed)
                    self.assertEqual(ids,{1}); self.assertTrue(t.tracks[0].confirmed)
                    self.assertEqual(t.tracks[0].class_id,2)
                    self.assertGreater(t.tracks[0].state[5],speed*30*scale*.8)

    def test_nearby_vehicles_keep_individual_ids(self):
        t=Tracker(); identity={}
        for f in range(36):
            detections=[trajectory(f,v,speed=15+v) for v in (0,1) if not(v==0 and f in (14,15))]
            if f%2: detections.reverse()
            tracks=t.update(detections,f/30)
            for d in detections:
                observed=[x for x in tracks if x.observed and np.array_equal(x.observed_box,d.box)]
                self.assertEqual(len(observed),1)
                vehicle=int((d.box[0]+d.box[2])/2>600+f*2)
                identity.setdefault(vehicle,observed[0].id)
                self.assertEqual(identity[vehicle],observed[0].id)
        self.assertEqual(len(set(identity.values())),2)
        self.assertEqual(t.next_id,3)

    def test_overlapping_parallel_boxes(self):
        t=Tracker()
        for f in range(30):
            a=trajectory(f); b=trajectory(f)
            b.box+=np.array([65,6,65,6])
            ds=[a,b] if f%2 else [b,a]
            tracks=t.update(ds,f/30)
            seen=sorted((x for x in tracks if x.observed),key=lambda x:x.observed_box[0])
            self.assertEqual(len(seen),2)
            if f==0: ids=[x.id for x in seen]
            self.assertEqual([x.id for x in seen],ids)
        self.assertEqual(t.next_id,3)

    def test_label_evidence_can_change_after_sustained_observations(self):
        t=Tracker()
        for f in range(15):
            d=trajectory(f); d.class_id=2 if f<4 else 7
            tracks=t.update([d],f/30)
            self.assertEqual(tracks[0].id,1)
            if f==4: self.assertEqual(tracks[0].class_id,2)
        self.assertEqual(tracks[0].class_id,7)

    def test_legacy_fragmentation_reproduced(self):
        old=LegacyTracker(); new=Tracker()
        for f in range(36):
            ds=[trajectory(f,speed=25)]
            old.update(ds,f/30); new.update(ds,f/30)
        self.assertGreater(old.next_id,10)
        self.assertEqual(new.next_id,2)

    def test_tentative_expiry_and_confirmed_gap(self):
        t=Tracker(); t.update([trajectory(0)],0)
        self.assertEqual(t.update([],.16),[])
        for f in range(1,6): t.update([trajectory(f)],f/30+.2)
        self.assertTrue(t.tracks[0].confirmed)
        self.assertFalse(t.update([],.5)[0].observed)
        self.assertEqual(t.update([],1.2),[])

    def test_distant_vehicle_rejected(self):
        t=Tracker()
        for f in range(10): t.update([trajectory(f)],f/30)
        d=trajectory(10); d.box+=np.array([1000,0,1000,0])
        self.assertEqual([x.id for x in t.update([d],10/30) if x.observed],[2])

    def test_cache_roundtrip_and_provenance(self):
        # Temporary files stay inside the project, per session boundaries.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'outputs') as folder:
            p=Path(folder); (p/'source').write_bytes(b'video'); (p/'model').write_bytes(b'model')
            args=SimpleNamespace(video=p/'source',model=p/'model',confidence=.3,nms_iou=.45,crops=None)
            meta=cache.metadata(args,[0.,1/30],1920,1080)
            cache.save(p/'cache.json',meta,[[trajectory(0)],[]])
            result=cache.load(p/'cache.json',meta)
            np.testing.assert_array_equal(result[0][0].box,trajectory(0).box)
            self.assertEqual(result[1],[])
            for field in ('model_sha256','source_sha256','confidence','preprocessing','timestamps'):
                wrong=dict(meta); wrong[field]='changed'
                with self.assertRaises(ValueError): cache.load(p/'cache.json',wrong)

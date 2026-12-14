"""Focused regression and end-to-end checks. No hardware required."""
import csv
import json
import math
import struct
import tempfile
import time
import unittest
from pathlib import Path
import cv2
import numpy as np
from edge_model import TemporalGateNet
from tracker_core import *
from train_edge_model import evaluate

ROOT=Path(__file__).resolve().parent
(ROOT/"logs").mkdir(exist_ok=True)
class TrackingTests(unittest.TestCase):
    def test_parser_fragmentation_corruption_and_resync(self):
        p=MVF1Parser()
        data=MAGIC+struct.pack(HEADER_FORMAT,1,8,8,64,30.,0.,0)+bytes(range(64))
        broken=MAGIC+struct.pack(HEADER_FORMAT,1,8,8,2_000_000,30.,0.,0)
        stream=b"text\n"+broken+data+data
        out=[]
        for i in range(0,len(stream),7):out.extend(p.feed(stream[i:i+7]))
        self.assertEqual(len(out),2);self.assertEqual(out[0].pixels,bytes(range(64)))
    def test_static_scene_does_not_generate_trajectory(self):
        t=EdgeTracker3D()
        g=np.full((120,160),45,np.uint8)
        for i in range(40):self.assertIsNone(t.process(Frame.from_gray(g,i*.04)).xyz)
    def test_largest_central_motion_and_identity_lock(self):
        lock=TargetLock()
        def d(x,area):return Detection(x,60,int(x-10),50,20,20,area,.8,motion=.5)
        a,b,c=d(80,200),d(140,500),d(315,900)
        first=lock.update([a,b,c],320,240)
        self.assertIs(first,b)
        second=lock.update([d(81,800),d(144,480)],320,240)
        self.assertAlmostEqual(second.cx,144)
    def test_occlusion_breaks_path_and_reacquires(self):
        t=EdgeTracker3D()
        for i in range(60):t.process(synthetic_frame(320,240,i))
        for i in range(20):
            f=synthetic_frame(320,240,0);f.timestamp=(60+i)/25;t.process(f)
        states=[t.process(synthetic_frame(320,240,i)) for i in range(80,110)]
        self.assertTrue(any(s.xyz for s in states));self.assertGreaterEqual(t.track_serial,2)
        self.assertIn(None,t.path)
    def test_scale_unknown_and_calibration_validation(self):
        t=EdgeTracker3D()
        for i in range(30):s=t.process(synthetic_frame(320,240,i))
        self.assertFalse(s.metric);self.assertIsNotNone(s.xyz)
        with self.assertRaises(ValueError):t.set_calibration(float("nan"),62)
        with self.assertRaises(ValueError):t.set_calibration(.1,0)
        t.calibrate_depth(1.2)
        self.assertTrue(t.metric);self.assertEqual(len(t.path),0)
        t.reset();self.assertTrue(t.metric)
    def test_end_to_end_projected_trajectory(self):
        model=TemporalGateNet.load(ROOT/"models/contour_gate_v2.json")
        tracker=EdgeTracker3D(.16,62,model);tracker.metric=True
        errors=[];count=0;start=time.perf_counter()
        for i in range(260):
            s=tracker.process(synthetic_frame(320,240,i))
            if s.xyz is not None:
                tt=(i-12)/25
                truth=(.32*math.sin(tt*1.5),.17*math.cos(tt*1.2),1.25+.3*math.sin(tt*.9))
                errors.append(float(np.linalg.norm(np.array(s.xyz)-truth)));count+=1
        metrics={"detected_frames":count,"frames":260,"synthetic_xyz_mae":float(np.mean(errors)),
                 "processing_ms_mean":(time.perf_counter()-start)*1000/260}
        (ROOT/"logs/pipeline_test.json").write_text(json.dumps(metrics,indent=2))
        self.assertGreater(count,230);self.assertLess(metrics["synthetic_xyz_mae"],.14)
    def test_model_load_rejects_old_schema(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";p.write_text('{"features":8}')
            with self.assertRaises(ValueError):TemporalGateNet.load(p)
    def test_synthetic_model_beats_fixed_gate_on_unseen_sequences(self):
        m=TemporalGateNet.load(ROOT/"models/contour_gate_v2.json")
        result=evaluate(m,20000,12)
        self.assertLess(result["learned_gate"]["mae_m"],result["constant_gate_0.35"]["mae_m"])
    def test_video_write_decode(self):
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/"test.avi")
            writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"MJPG"),25.,(160,120))
            self.assertTrue(writer.isOpened())
            for i in range(30):writer.write(cv2.cvtColor(synthetic_frame(160,120,i).gray,cv2.COLOR_GRAY2BGR))
            writer.release();cap=cv2.VideoCapture(path);count=0
            while True:
                ok,img=cap.read()
                if not ok:break
                count+=1
            cap.release();self.assertEqual(count,30)

if __name__=="__main__":unittest.main(verbosity=2)

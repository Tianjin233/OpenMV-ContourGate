"""Evaluate coverage and sparse 2D overlap on cached grayscale video frames."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from tracker_core import EdgeTracker3D, Frame
from edge_model import TemporalGateNet


def evaluate(cache, labels, output):
    cv2.setNumThreads(1)
    with labels.open(encoding="utf-8-sig") as f:
        boxes = {(r["video_id"],int(r["frame"])): [float(r[k])/2 for k in ("x640","y640","w640","h640")]
                 for r in csv.DictReader(f) if r["visibility"]=="visible"}
    model=TemporalGateNet.load(Path(__file__).parent/"models/board.json")
    results=[]
    for idx,path in enumerate(sorted(cache.glob("VID_*.npz")),1):
        tracker=EdgeTracker3D(model=model)
        tracker.segmenter.scene=1 if idx<=34 else 2 if idx<=51 else 3
        tracker.segmenter.small=True
        tracker.segmenter.sensitivity=18.
        with np.load(path) as data:
            frames,pts=data["gray"],data["pts"]
        for i,(gray,ts) in enumerate(zip(frames,pts)):
            s=tracker.process(Frame.from_gray(gray,float(ts)))
            box=boxes.get((path.stem,i))
            iou=None
            if box:
                iou=0.
                if s.xyz:
                    x,y,w,h=box
                    d=s.detection
                    inter=max(0,min(x+w,d.x+d.w)-max(d.x,x))*max(0,min(y+h,d.y+d.h)-max(d.y,y))
                    iou=inter/(w*h+d.w*d.h-inter)
            results.append([path.stem,i,s.status,iou,s.raw_depth,s.depth_m])
    with output.open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["video","frame","status","sparse_iou","raw_z","filtered_z"])
        writer.writerows(results)
    scores=[r[3] for r in results if r[3] is not None]
    print(json.dumps(dict(clips=len(set(r[0] for r in results)),frames=len(results),
        tracked=sum(r[2]=="TRACKING" for r in results),visible=len(scores),
        iou_50=sum(x>=.5 for x in scores),mean_iou=float(np.mean(scores))),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","labels","output"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    evaluate(args.cache,args.labels,args.output)

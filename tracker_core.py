"""Motion contours, single-target association and calibrated camera-frame lift."""
from __future__ import annotations
import math
import struct
import time
from dataclasses import dataclass, field
from collections import deque
import cv2
import numpy as np
from geometry import nominal, observe, validate_camera, ShapeScale
from edge_model import TemporalDepthFilter

MAGIC=b"MVF1"; HEADER_FORMAT=">BHHIffB"; HEADER_SIZE=22

@dataclass
class Frame:
    width:int
    height:int
    pixels:bytes
    fps:float=0.
    target_speed_px_ms:float=0.
    object_count:int=0
    timestamp:float=0.
    @property
    def gray(self): return np.frombuffer(self.pixels,np.uint8).reshape(self.height,self.width)
    @classmethod
    def from_gray(cls,gray,timestamp=None,fps=0.):
        h,w=gray.shape
        return cls(w,h,gray.tobytes(),fps,timestamp=time.monotonic() if timestamp is None else timestamp)

@dataclass
class Detection:
    cx:float
    cy:float
    x:int
    y:int
    w:int
    h:int
    pixels:int
    confidence:float=0.
    contour:object=None
    motion:float=0.

@dataclass
class TrackState:
    frame:Frame
    detection:Detection|None
    xyz:tuple|None
    depth_m:float|None
    depth_confidence:float
    fps:float
    locked:bool
    lost_frames:int
    path:list
    status:str="SEARCH"
    track_id:int=0
    metric:bool=False
    raw_depth:float|None=None
    processing_ms:float=0.

class MVF1Parser:
    """Legacy stream parser retained for recordings and earlier board programs."""
    def __init__(self,max_payload=1_000_000):
        self.buffer=bytearray(); self.max_payload=max_payload
    def feed(self,data):
        self.buffer.extend(data); result=[]
        while True:
            start=self.buffer.find(MAGIC)
            if start<0:
                if len(self.buffer)>3: del self.buffer[:-3]
                break
            if start: del self.buffer[:start]
            if len(self.buffer)<HEADER_SIZE: break
            ver,w,h,n,fps,speed,count=struct.unpack(HEADER_FORMAT,self.buffer[4:22])
            if (ver!=1 or w<8 or h<8 or n!=w*h or n>self.max_payload
                or not math.isfinite(fps) or not math.isfinite(speed)):
                del self.buffer[:4]; continue
            if len(self.buffer)<HEADER_SIZE+n: break
            result.append(Frame(w,h,bytes(self.buffer[22:22+n]),fps,speed,count,time.monotonic()))
            del self.buffer[:22+n]
        return result

class MotionSegmenter:
    def __init__(self):
        self.reset()
        self.min_area_ratio=.0015
        self.sensitivity=24.
        self.small=False
        self.roi=None
        self.scene=0
    def reset(self):
        self.background=None; self.previous=None; self.shape=None; self.warmup=0
        self.camera_moved=False; self.mask=None
    def update(self,frame):
        gray=frame.gray
        self.camera_moved=False
        blurred=cv2.GaussianBlur(gray,(3,3) if self.small else (5,5),0)
        if self.background is None or self.shape!=gray.shape:
            self.background=blurred.astype(np.float32); self.previous=gray.copy()
            self.shape=gray.shape; self.warmup=0 if self.small else 8; self.mask=np.zeros_like(gray)
            return []
        # Estimate global image displacement from sparse background features.
        corners=None if self.scene else cv2.goodFeaturesToTrack(self.previous,50,.02,10)
        if not self.scene and corners is not None and len(corners)>=10:
            nxt,good,_=cv2.calcOpticalFlowPyrLK(self.previous,gray,corners,None,winSize=(15,15),maxLevel=2)
            if nxt is not None:
                valid=good.ravel().astype(bool)
                delta=(nxt-corners).reshape(-1,2)[valid]
                if len(delta)>=8:
                    median=np.median(delta,axis=0)
                    agreement=np.mean(np.linalg.norm(delta-median,axis=1)<1.5)
                    if np.linalg.norm(median)>2.2 and agreement>.65:
                        self.background=blurred.astype(np.float32); self.warmup=8
                        self.camera_moved=True
        delta=cv2.absdiff(gray,self.previous); self.previous=gray.copy()
        if self.warmup:
            cv2.accumulateWeighted(blurred,self.background,.2)
            self.warmup-=1; self.mask=np.zeros_like(gray); return []
        # Compensate a global lighting offset before background subtraction.
        bg=cv2.convertScaleAbs(self.background)
        offset=float(np.median(blurred.astype(np.int16)-bg.astype(np.int16)))
        aligned=np.clip(bg.astype(np.float32)+offset,0,255).astype(np.uint8)
        diff=cv2.absdiff(blurred,aligned)
        mask=(diff>=self.sensitivity).astype(np.uint8)*255
        k=np.ones((3,3),np.uint8)
        if self.scene:
            zones=(((45,86),(319,86),(319,149),(45,149)),
                   ((35,57),(319,97),(319,142),(35,102)),
                   ((38,57),(319,87),(319,131),(38,101)))
            polygon=np.array(zones[self.scene-1])*[frame.width/320,frame.height/180]
            region=cv2.fillPoly(np.zeros_like(mask),[polygon.astype(np.int32)],255)
            mask=cv2.bitwise_and(mask,region)
        if self.roi:
            x0,y0,x1,y1=self.roi
            mask[:y0]=0
            mask[y1:]=0
            mask[:,:x0]=0
            mask[:,x1:]=0
        if not self.small:
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k,iterations=1 if self.small else 2)
        self.mask=mask
        if np.count_nonzero(mask)>gray.size*(.10 if self.scene else .55): return []
        candidates=[]
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area=cv2.contourArea(c)
            x,y,w,h=cv2.boundingRect(c)
            if self.scene:
                if not 12<=area*57600/gray.size<=700 or max(w,h)>frame.width*.172: continue
            elif self.small:
                if not gray.size*.0002<=area<=gray.size*.025: continue
            elif not gray.size*self.min_area_ratio<=area<=gray.size*.45: continue
            if min(w,h)<(2 if self.small else 4): continue
            m=cv2.moments(c)
            if m["m00"]<=0: continue
            cx,cy=m["m10"]/m["m00"],m["m01"]/m["m00"]
            hull_area=max(1.,cv2.contourArea(cv2.convexHull(c)))
            solidity=area/hull_area
            fill=area/max(1,w*h)
            edge=(x<=1 or y<=1 or x+w>=frame.width-1 or y+h>=frame.height-1)
            quality=float(np.clip(solidity*min(1,fill/.5)*(0.25 if edge else 1.),.05,1.))
            motion=float(np.mean(delta[y:y+h,x:x+w]>12))
            candidates.append(Detection(cx,cy,x,y,w,h,int(round(area+cv2.arcLength(c,True)*.5+1)),quality,c,motion))
        # Update only background pixels; exclude the complete foreground region.
        update=cv2.bitwise_not(cv2.dilate(mask,k,iterations=4))
        if not self.scene: cv2.accumulateWeighted(blurred,self.background,.006,mask=update)
        return candidates

class TargetLock:
    def __init__(self): self.reset()
    def reset(self):
        self.current=None; self.velocity=np.zeros(2); self.lost=0
        self.age=0; self.changed=False; self.track_id=0
    @property
    def locked(self): return self.current is not None and self.lost<=5
    def update(self,candidates,w,h,dt=.05):
        self.changed=False; chosen=None
        if self.current is not None and self.lost<8:
            p=self.current
            expected=np.array([p.cx,p.cy])+self.velocity*dt*(self.lost+1)
            scored=[]
            for d in candidates:
                distance=np.linalg.norm(np.array([d.cx,d.cy])-expected)
                ratio=max(1,d.pixels)/max(1,p.pixels)
                if distance<max(w*.12,p.w,p.h)+self.lost*4 and .2<ratio<5:
                    scored.append((distance+abs(math.log(ratio))*12,d))
            if scored: chosen=min(scored,key=lambda v:v[0])[1]
        if chosen is None and (self.current is None or self.lost>=8):
            moving=[d for d in candidates if d.motion>=.025]
            central=[d for d in moving if abs(d.cx/w-.5)<.4 and abs(d.cy/h-.5)<.4]
            if central or moving:
                chosen=max(central or moving,key=lambda d:d.pixels)
                self.track_id+=1; self.changed=True; self.velocity[:]=0
        if chosen is None:
            self.lost+=1
            if self.lost>12: self.current=None
            return None
        if self.current is not None and not self.changed:
            measured=(np.array([chosen.cx,chosen.cy])-np.array([self.current.cx,self.current.cy]))/max(.01,dt*(1+self.lost))
            self.velocity=.65*self.velocity+.35*measured
        self.current=chosen; self.lost=0; self.age+=1
        return chosen

class EdgeTracker3D:
    def __init__(self,object_size_m=.1,hfov_deg=70.8,model=None):
        self.object_size_m=object_size_m; self.hfov_deg=hfov_deg
        self.camera=nominal(hfov_deg,55.6 if hfov_deg==70.8 else None)
        self.shape=ShapeScale()
        self.metric=False; self.scale=1.; self.ai_enabled=True
        self.segmenter=MotionSegmenter(); self.lock=TargetLock()
        self.filter=TemporalDepthFilter(model); self.model=model
        self.path=deque(maxlen=1200); self.last_time=None; self.last_depth=None
        self.last_state=None; self.ref_height=None; self.track_serial=0
    def clear_path(self):
        self.path.clear(); self.filter.reset(); self.last_depth=None; self.shape.anchor=None
    def reset(self):
        self.segmenter.reset(); self.lock.reset(); self.clear_path()
        self.last_time=None; self.ref_height=None; self.last_state=None
    def set_calibration(self,object_size_m,hfov_deg,metric=True):
        if not math.isfinite(object_size_m) or not .001<=object_size_m<=20: raise ValueError("目标高度范围 0.001–20 米")
        if not math.isfinite(hfov_deg) or not 20<=hfov_deg<=150: raise ValueError("水平视场范围 20–150 度")
        self.camera=nominal(hfov_deg,55.6 if hfov_deg==70.8 else None)
        self.object_size_m=object_size_m; self.hfov_deg=hfov_deg
        self.metric=metric; self.scale=1.; self.clear_path()
    def set_camera(self, values, height=0.):
        camera=validate_camera(values)
        if not math.isfinite(height) or (height and not .001<=height<=20):
            raise ValueError("目标高度应为 0.001 至 20 米")
        self.camera=camera
        self.hfov_deg=math.degrees(2*math.atan(160/camera[0]))
        self.metric=height>0
        if height: self.object_size_m=height
        self.clear_path()

    def calibrate_depth(self,distance,reference=None):
        state=reference or self.last_state
        if not state or state.status!="TRACKING" or state.detection is None:
            raise ValueError("请先完整锁定目标")
        if not math.isfinite(distance) or not .02<=distance<=100:
            raise ValueError("距离必须为 0.02–100 米")
        d=state.detection
        obs=observe(self.camera,d.cx,d.cy,d.w,d.h,d.pixels,state.frame.width,state.frame.height)
        self.set_camera(self.camera,distance*obs[2])
        self.shape.anchor=obs[2:]

    def process(self,frame):
        start=time.perf_counter()
        stamp=frame.timestamp
        dt=max(.01,min(.3,stamp-self.last_time)) if self.last_time is not None else .05
        if self.last_time is not None and stamp-self.last_time>.7:
            self.lock.current=None; self.filter.reset(); self.path.append(None)
        self.last_time=stamp
        candidates=self.segmenter.update(frame)
        if self.segmenter.camera_moved:
            self.lock.current=None; self.filter.reset(); self.path.append(None)
        d=self.lock.update(candidates,frame.width,frame.height,dt)
        xyz=None; z=None; raw=None; gate=0.
        status="CAMERA_MOVED" if self.segmenter.camera_moved else "WARMUP" if self.segmenter.warmup else "SEARCH"
        if d is not None:
            if self.lock.changed:
                self.track_serial+=1
                self.filter.reset()
                self.path.append(None)
                self.shape.anchor=None
            region=self.segmenter.roi or (0,0,frame.width,frame.height)
            x0,y0,x1,y1=region
            if d.x<=x0+1 or d.y<=y0+1 or d.x+d.w>=x1-1 or d.y+d.h>=y1-1:
                status="CLIPPED"
                self.path.append(None)
                self.filter.reset()
            else:
                try:
                    obs=observe(self.camera,d.cx,d.cy,d.w,d.h,d.pixels,frame.width,frame.height)
                    raw,q=self.shape.update(obs,self.object_size_m if self.metric else 0,d.confidence)
                    self.filter.model=self.model if self.ai_enabled else None
                    z,gate=self.filter.update(raw,dt,q,d.h)
                    xyz=(obs[0]*z,obs[1]*z,z)
                    status="TRACKING"
                    self.path.append(xyz)
                    self.last_depth=z
                except ValueError:
                    status="GEOMETRY_INVALID"
                    self.path.append(None)
                    self.filter.reset()
        elif self.lock.lost==1:
            self.path.append(None)
            self.filter.reset()
        state=TrackState(frame,d,xyz,z,gate,frame.fps,self.lock.locked,self.lock.lost,
                         list(self.path),status,self.track_serial,self.metric,raw,
                         (time.perf_counter()-start)*1000)
        self.last_state=state
        return state

def synthetic_frame(width,height,index):
    # First 12 frames are a clean background. Later target follows a projected
    # 3D curve; no ground-truth coordinates enter the tracking algorithm.
    gray=np.full((height,width),38,np.uint8)
    for x in range(0,width,40): cv2.line(gray,(x,0),(x,height-1),44,1)
    if index>=12:
        t=(index-12)/25
        z=1.25+.3*math.sin(t*.9)
        X=.32*math.sin(t*1.5); Y=.17*math.cos(t*1.2)
        fx=width/(2*math.tan(math.radians(62)/2))
        c=(int(width/2+fx*X/z),int(height/2-fx*Y/z))
        r=max(4,int(fx*.16/(2*z)))
        cv2.circle(gray,c,r,214,-1)
        cv2.circle(gray,(c[0]-r//3,c[1]-r//3),max(1,r//4),240,-1)
    return Frame.from_gray(gray,index/25,25.)

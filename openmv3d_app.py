"""OpenMV3DTracker desktop: hardware, demo, replay, calibration and recording."""
from __future__ import annotations
import argparse
import csv
import ctypes
import json
import logging
import math
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageGrab
import studio_ui
from geometry import nominal, validate_camera
from studio_ui import BG, PANEL, MUTED, ACCENT, TEXT, RUST
from edge_model import TemporalGateNet
from openmv_link import OpenMVLink, ports
from tracker_core import EdgeTracker3D, Frame, synthetic_frame

ASSETS=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
HOME=Path(sys.executable).resolve().parent if getattr(sys,"frozen",False) else Path(__file__).resolve().parent
LOGS=HOME/"logs"
STATUS={"GEOMETRY_INVALID":"内参异常，请检查标定","TRACKING":"正在追踪","SEARCH":"等待主运动目标","WARMUP":"背景初始化，请保持镜头稳定",
        "CAMERA_MOVED":"相机发生移动，重建背景","CLIPPED":"目标碰到画面边缘，暂停三维测量"}
FIELDS=["time_s","track_id","status","unit","X","Y","Z","raw_depth","center_x_px","center_y_px",
        "bbox_width_px","bbox_height_px","contour_area_px","contour_quality","ai_observation_weight","processing_ms"]

class TrajectoryCanvas(tk.Canvas):
    def __init__(self,parent):
        super().__init__(parent,bg="#F5F6F1",highlightthickness=0)
        self.path=[]; self.metric=False; self.yaw=.6; self.pitch=.4; self.zoom=1.; self.drag=None
        self.bind("<Configure>",lambda e:self.render())
        self.bind("<ButtonPress-1>",lambda e:setattr(self,"drag",(e.x,e.y)))
        self.bind("<B1-Motion>",self.rotate)
        self.bind("<MouseWheel>",self.wheel)
        self.bind("<Double-Button-1>",self.home_view)
    def rotate(self,e):
        if self.drag:
            dx,dy=e.x-self.drag[0],e.y-self.drag[1]
            self.yaw+=dx*.008; self.pitch=max(-1.4,min(1.4,self.pitch+dy*.008))
            self.drag=(e.x,e.y); self.render()
    def wheel(self,e):
        self.zoom=max(.3,min(5,self.zoom*(1.1 if e.delta>0 else 1/1.1))); self.render()
    def home_view(self,e=None):
        self.yaw=.6; self.pitch=.4; self.zoom=1.; self.render()
    def set_path(self,path,metric):
        self.path=path; self.metric=metric; self.render()
    def render(self):
        self.delete("all")
        w,h=self.winfo_width(),self.winfo_height()
        if w<20 or h<20:return
        valid=[p for p in self.path if p is not None]
        span=max(.5,max((max(abs(v) for v in p) for p in valid),default=1.))
        step=10**math.floor(math.log10(span/4))
        for m in (1,2,5,10):
            if step*m>=span/4: step*=m; break
        extent=max(step*3,span*1.1)
        cy,sy,cp,sp=math.cos(self.yaw),math.sin(self.yaw),math.cos(self.pitch),math.sin(self.pitch)
        def orient(p):
            x,y,z=p; a=x*cy-z*sy; b=x*sy+z*cy
            return np.array([a,y*cp+b*sp])
        corners=[orient(p) for p in [(x,y,z) for x in(-extent,extent) for y in(-extent/2,extent/2) for z in(0,extent)]]
        arr=np.array(corners); low=arr.min(0); high=arr.max(0); center=(low+high)/2
        scale=min((w-70)/max(1e-6,high[0]-low[0]),(h-80)/max(1e-6,high[1]-low[1]))*self.zoom
        def project(p):
            a=orient(p)-center
            return (w/2+a[0]*scale,h/2-a[1]*scale+12)
        def line(a,b,color,width=1,**kw):self.create_line(*project(a),*project(b),fill=color,width=width,**kw)
        for i in range(-3,4): line((i*step,0,0),(i*step,0,extent),"#D2DCD6")
        for i in range(4):
            line((-extent,0,i*step),(extent,0,i*step),"#D2DCD6")
            p=project((0,0,i*step))
            self.create_text(p[0]+8,p[1]+10,text=f"{i*step:g}",fill=MUTED,font=("Segoe UI",8))
        for p,color,name in [((step*2,0,0),"#AA512C","X"),((0,step*2,0),"#4B8064","Y"),((0,0,step*2),"#416E9D","Z")]:
            line((0,0,0),p,color,2,arrow=tk.LAST); q=project(p)
            self.create_text(q[0]+12,q[1]-10,text=name,fill=color,font=("Segoe UI",11,"bold"))
        segment=[]
        for point in self.path:
            if point is None:
                if len(segment)>2:self.create_line(*segment,fill=ACCENT,width=2)
                segment=[]
            else:
                segment.extend(project(point))
        if len(segment)>2:self.create_line(*segment,fill=ACCENT,width=2)
        if valid:
            px,py,pz=valid[-1]
            line((px,0,pz),(px,py,pz),RUST,1,dash=(3,3))
            x,y=project(valid[-1]); self.create_oval(x-5,y-5,x+5,y+5,fill="#C85A2D",outline="")
        unit="米，已输入尺度" if self.metric else "相对单位，首个目标 Z = 1"
        self.create_text(16,14,text="相机坐标  X 右 · Y 上 · Z 前",anchor="nw",fill=TEXT,font=("Microsoft YaHei UI",10))
        self.create_text(16,h-25,text=f"{unit}  |  拖动旋转 · 滚轮缩放 · 双击复位",anchor="nw",fill=MUTED,font=("Microsoft YaHei UI",9))

class OpenMV3DApp:
    def __init__(self,root,args):
        self.root=root; self.args=args
        root.title("OpenMV 3D Studio · H7 Plus")
        root.geometry(f"{min(1340,root.winfo_screenwidth()-35)}x{min(844,root.winfo_screenheight()-95)}"); root.minsize(1020,610); root.configure(bg=BG)
        LOGS.mkdir(parents=True,exist_ok=True)
        self.errors=[]; root.report_callback_exception=self.callback_error
        self.model_error=""
        try:self.model=TemporalGateNet.load(ASSETS/"models/board.json")
        except Exception as e:self.model=None; self.model_error=str(e)
        self.tracker=EdgeTracker3D(model=self.model)
        self.frames=queue.Queue(maxsize=1); self.events=queue.Queue()
        self.stop_event=threading.Event(); self.worker=None; self.source="idle"; self.epoch=0
        self.demo_index=0; self.last_demo=0.; self.records=[]; self.recording=None
        self.last_state=None; self.photo=None; self.first_stamp=None; self.last_arrival=0.
        self.frame_count=0; self.total_points=0; self.rate=0.; self.last_gray=None; self.last_rgb=None
        self.demo_saved=None
        self.port=tk.StringVar(value=args.port); self.status=tk.StringVar(value="连接 OpenMV，或点击演示")
        self.unit=tk.StringVar(value="相对三维 · 待尺度标定"); self.xyz=tk.StringVar(value="X  —     Y  —     Z  —")
        self.stats=tk.StringVar(value="画面 —   接收 — fps   处理 — ms")
        self.size=tk.StringVar(value="0.10"); self.fov=tk.StringVar(value="70.8"); self.use_ai=tk.BooleanVar(value=self.model is not None)
        self.metric=tk.BooleanVar(value=False); self.threshold=tk.DoubleVar(value=24.)
        self.assets=ASSETS
        self.region_start=None
        self.profile="手册初值"
        studio_ui.build(self,TrajectoryCanvas); self.load_settings(); self.refresh_ports()
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.after(20,self.tick)
        if args.demo:root.after(150,self.start_demo)
        elif args.autoconnect:root.after(150,self.connect)
        if args.smoke_seconds:root.after(int(args.smoke_seconds*1000),self.finish_smoke)

    def callback_error(self,typ,value,tb):
        logging.exception("Tk callback error",exc_info=(typ,value,tb))
        self.errors.append(str(value)); self.status.set("操作失败："+str(value))
    def update_lens(self):
        a,b=self.tracker.camera[:2]
        self.lens_label.set(f"{self.profile}    fx {a:.1f}   fy {b:.1f} px")
        self.unit.set("米制估计" if self.tracker.metric else "相对坐标 · 首次完整锁定 Z = 1")
    def load_settings(self):
        try:
            data=json.loads((HOME/"camera_qvga.json").read_text(encoding="utf-8"))
            self.tracker.set_camera(data["camera"])
            self.profile=str(data["source"])
            self.size.set(str(data["height_m"]))
        except (OSError,KeyError,TypeError,ValueError):
            self.tracker.set_camera(nominal())
            self.profile="手册初值"
        self.update_lens()
    def save_settings(self):
        if self.source=="demo" or self.demo_saved is not None:
            return
        data={"camera":self.tracker.camera,"source":self.profile,"height_m":float(self.size.get())}
        (HOME/"camera_qvga.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    def apply_camera(self,cam,h,label):
        self.tracker.set_camera(cam,h)
        self.profile=label
        self.metric.set(bool(h))
        if h: self.size.set(str(h))
        self.clear_path()
        self.update_lens()
        self.save_settings()
        self.status.set("已应用标定参数 · "+label)
    def roi_start(self,e):
        if self.last_rgb is not None:
            self.region_start=(e.x,e.y)
    def roi_move(self,e):
        if self.region_start:
            self.preview.delete("selection")
            self.preview.create_rectangle(*self.region_start,e.x,e.y,outline="#FBAB55",width=2,tags="selection")
    def roi_finish(self,e):
        if not self.region_start:return
        x,y=self.region_start
        self.region_start=None
        self.preview.delete("selection")
        if self.last_rgb is None:return
        h,w=self.last_rgb.shape[:2]
        ox,oy,s=self.preview_transform
        x0,x1=sorted(max(0,min(w,round((u-ox)/s))) for u in (x,e.x))
        y0,y1=sorted(max(0,min(h,round((v-oy)/s))) for v in (y,e.y))
        if min(x1-x0,y1-y0)>=12:self.set_roi((x0,y0,x1,y1))
    def set_roi(self,region):
        self.scene.current(0)
        self.tracker.segmenter.scene=0
        self.tracker.segmenter.roi=region
        self.reset_background()
        self.status.set("已限制追踪范围，等待目标进入" if region else "已恢复全画幅")
    def refresh_ports(self):
        try:
            found=ports(); names=[p.device for p in found];self.portbox["values"]=names
            if names and self.port.get() not in names:self.port.set(names[0])
            self.status.set("可用串口  "+", ".join(p.device for p in found)+"     在相机画面中拖动鼠标可限定追踪区域" if found else "未发现 USB 串口；演示和回放仍可使用")
        except Exception as e:self.status.set("端口枚举失败："+str(e))
    def restore_demo(self):
        if self.demo_saved is not None:
            size,cam,metric,self.profile=self.demo_saved
            self.size.set(size)
            self.metric.set(metric)
            self.tracker.set_camera(cam,float(size) if metric else 0)
            self.demo_saved=None
            self.update_lens()
    def stop_source(self):
        self.stop_record()
        self.stop_event.set(); self.epoch+=1; self.source="idle"
        self.restore_demo()
        self.mode_label.configure(text="未连接");self.connect_btn.configure(state="normal")
        self.status.set("已断开 · 保留当前轨迹供导出")
    def begin_source(self,kind):
        if self.worker and self.worker.is_alive():
            self.stop_source();self.status.set("正在释放上一个连接，请稍候重试")
            return False
        self.restore_demo()
        self.tracker.segmenter.roi=None
        if kind=="demo":
            self.scene.current(0)
            self.tracker.segmenter.scene=0
            self.tracker.segmenter.small=False
            self.small.set(False)
        self.last_rgb=None
        self.region_start=None
        self.stop_record(); self.stop_event=threading.Event();self.epoch+=1
        self.source=kind; self.records=[]; self.tracker.reset();self.first_stamp=None
        self.last_state=None;self.last_arrival=0;self.rate=0;self.last_gray=None
        self.plot.set_path([],self.tracker.metric);self.xyz.set("X  —     Y  —     Z  —")
        return True
    def connect(self):
        if not self.port.get():self.status.set("未找到 OpenMV 串口，请连接设备后刷新");return
        if not self.begin_source("usb"):return
        self.mode_label.configure(text="USB · "+self.port.get());self.connect_btn.configure(state="disabled")
        self.status.set("正在启动 OpenMV 采集，约需 2 秒…")
        epoch=self.epoch;stop=self.stop_event
        self.worker=threading.Thread(target=self.usb_worker,args=(self.port.get(),epoch,stop),daemon=True);self.worker.start()
    def queue_frame(self,epoch,frame):
        try:self.frames.put_nowait((epoch,frame))
        except queue.Full:
            try:self.frames.get_nowait()
            except queue.Empty:pass
            try:self.frames.put_nowait((epoch,frame))
            except queue.Full:pass
    def usb_worker(self,port,epoch,stop):
        link=None
        try:
            link=OpenMVLink(port);link.start(ASSETS/"openmv/main.py")
            self.events.put((epoch,"status","已连接 "+link.architecture.split("[")[0]+" · 固件 "+'.'.join(map(str,link.firmware))+"    在画面上拖动鼠标限定追踪区域"))
            started=time.monotonic();last=started;text_poll=started
            while not stop.is_set():
                gray=link.read_frame()
                now=time.monotonic()
                if gray is not None:
                    self.queue_frame(epoch,Frame.from_gray(gray,now));last=now
                else:stop.wait(.015)
                if now-text_poll>1:
                    message=link.read_text();text_poll=now
                    if "Traceback" in message or "Error:" in message:raise RuntimeError(message[-500:])
                if now-last>10:raise TimeoutError("设备已连接但没有图像；请重插 USB 或检查传感器")
        except Exception as e:
            logging.exception("USB stream")
            self.events.put((epoch,"error","连接失败："+' '.join(str(e).split())[-220:]))
        finally:
            if link:
                try:
                    if link.architecture.startswith("OMV"):
                        link.start_code("exec(open('main.py').read())")
                except Exception:
                    logging.exception("Unable to resume board")
                try:link.close()
                except Exception:pass
            self.events.put((epoch,"done",""))
    def start_demo(self):
        if not self.begin_source("demo"):return
        self.demo_index=0;self.last_demo=0
        self.demo_saved=(self.size.get(),self.tracker.camera,self.metric.get(),self.profile)
        self.metric.set(True);self.size.set(".16");self.fov.set("62")
        self.tracker.set_calibration(.16,62,True)
        self.profile="合成相机"
        self.update_lens()
        self.mode_label.configure(text="演示 · 合成画面");self.status.set("演示数据，非实机测量")
    def open_video(self):
        path=filedialog.askopenfilename(title="选择本地视频",filetypes=[("视频","*.avi *.mp4 *.mov *.mkv"),("所有文件","*.*")])
        if not path or not self.begin_source("replay"):return
        self.mode_label.configure(text="回放 · "+Path(path).name)
        self.worker=threading.Thread(target=self.video_worker,args=(path,self.epoch,self.stop_event),daemon=True);self.worker.start()
    def video_worker(self,path,epoch,stop):
        cap=cv2.VideoCapture(path)
        try:
            if not cap.isOpened():raise ValueError("无法打开视频")
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or not 1<=fps<=240:fps=25.
            n=0;start=time.monotonic()
            while not stop.is_set():
                ok,bgr=cap.read()
                if not ok:break
                gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                if gray.shape[1]>640:gray=cv2.resize(gray,(640,int(gray.shape[0]*640/gray.shape[1])))
                self.queue_frame(epoch,Frame.from_gray(gray,n/fps,fps));n+=1
                stop.wait(max(0,start+n/fps-time.monotonic()))
            self.events.put((epoch,"status","回放结束"))
        except Exception as e:self.events.put((epoch,"error",str(e)))
        finally:cap.release();self.events.put((epoch,"done",""))

    def tick(self):
        try:
            while True:
                epoch,kind,text=self.events.get_nowait()
                if epoch!=self.epoch:continue
                if text:self.status.set(text)
                if kind=="error":
                    self.errors.append(text);self.stop_record();self.source="idle";self.mode_label.configure(text="连接失败")
                if kind=="done":
                    self.connect_btn.configure(state="normal")
                    if self.source=="replay":
                        self.stop_record()
                        self.source="idle"
        except queue.Empty:pass
        now=time.monotonic()
        if self.source=="demo" and now-self.last_demo>=.04:
            self.last_demo=now
            self.accept_frame(synthetic_frame(320,240,self.demo_index));self.demo_index+=1
        try:
            epoch,frame=self.frames.get_nowait()
            if epoch==self.epoch:self.accept_frame(frame)
        except queue.Empty:pass
        self.root.after(15,self.tick)
    def accept_frame(self,frame):
        self.tracker.ai_enabled=bool(self.use_ai.get() and self.model is not None)
        self.tracker.segmenter.sensitivity=round(self.threshold.get())
        state=self.tracker.process(frame);self.last_state=state;self.last_gray=frame.gray.copy()
        self.frame_count+=1
        now=time.monotonic()
        if self.last_arrival:
            rate=1/max(.001,now-self.last_arrival); self.rate=rate if not self.rate else .85*self.rate+.15*rate
        self.last_arrival=now
        if self.first_stamp is None:self.first_stamp=frame.timestamp
        t=frame.timestamp-self.first_stamp
        d=state.detection;xyz=state.xyz
        if xyz:self.total_points+=1
        row=[round(t,5),state.track_id,state.status,"m" if state.metric else "relative",
             *(xyz or ("","","")),state.raw_depth if state.raw_depth is not None else "",
             d.cx if d else "",d.cy if d else "",d.w if d else "",d.h if d else "",d.pixels if d else "",
             d.confidence if d else "",state.depth_confidence,round(state.processing_ms,3)]
        self.records.append(row)
        if len(self.records)>50000:del self.records[:1000]
        rgb=cv2.cvtColor(frame.gray,cv2.COLOR_GRAY2RGB)
        if d is not None:
            if d.contour is not None:cv2.drawContours(rgb,[d.contour],-1,(56,203,188),1)
            cv2.rectangle(rgb,(d.x,d.y),(d.x+d.w,d.y+d.h),(56,203,188),1)
            cv2.drawMarker(rgb,(int(d.cx),int(d.cy)),(255,211,128),cv2.MARKER_CROSS,10,1)
            cv2.putText(rgb,f"ID {state.track_id}",(d.x,max(14,d.y-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,211,128),1)
        self.last_rgb=rgb
        if not self.region_start:self.render_preview()
        self.plot.set_path(state.path,state.metric)
        u="m" if state.metric else "u"
        self.xyz.set("X %+6.3f   Y %+6.3f   Z %6.3f %s"%(*xyz,u) if xyz else "X  —     Y  —     Z  —")
        self.unit.set(("米制估计 · 固定相机 / 恒定目标高度" if state.metric else "相对三维 · 使用标定后才输出米制坐标")+
                      (" · AI 已启用" if self.tracker.ai_enabled else " · 几何滤波"))
        self.stats.set(f"{frame.width} × {frame.height}  ·  接收 {self.rate:.1f} fps  ·  处理 {state.processing_ms:.1f} ms  ·  "+STATUS[state.status])
        if self.recording:
            writer,csvfile,csvwriter,directory,shape=self.recording
            if (frame.width,frame.height)!=shape:self.stop_record();self.status.set("画面尺寸改变，已结束录制")
            else:writer.write(cv2.cvtColor(frame.gray,cv2.COLOR_GRAY2BGR));csvwriter.writerow(row)
    def render_preview(self):
        canvas=self.preview;canvas.delete("all")
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if self.last_rgb is None:
            for x in range(int(w/2)%24,w,24):
                for y in range(int(h/2)%24,h,24):
                    canvas.create_line(x,y,x+2,y,fill="#CDD6CF")
            x,y=w/2,h/2-40
            for a,b in ((-1,-1),(-1,1),(1,-1),(1,1)):
                canvas.create_line(x+a*17,y+b*23,x+a*30,y+b*23,x+a*30,y+b*10,fill=ACCENT,width=2)
            canvas.create_oval(x-12,y-12,x+12,y+12,outline=ACCENT,width=2)
            canvas.create_oval(x-4,y-4,x+4,y+4,fill=RUST,outline="")
            canvas.create_text(w/2,h/2+12,text="连接相机或打开视频",fill=TEXT,font=("Microsoft YaHei UI",14,"bold"))
            canvas.create_text(w/2,h/2+44,text="固定镜头，留出空背景，再让目标进入画面",fill=MUTED,font=("Microsoft YaHei UI",10))
            return
        image=Image.fromarray(self.last_rgb)
        scale=min(max(1,w)/image.width,max(1,h)/image.height)
        image=image.resize((max(1,int(image.width*scale)),max(1,int(image.height*scale))),Image.Resampling.NEAREST)
        self.preview_transform=((w-image.width)/2,(h-image.height)/2,scale)
        self.photo=ImageTk.PhotoImage(image)
        canvas.create_image(w/2,h/2,image=self.photo,anchor="center")
        roi=self.tracker.segmenter.roi
        x0,y0,s=self.preview_transform
        if roi:
            a,b,c,d=roi
            canvas.create_rectangle(x0+a*s,y0+b*s,x0+c*s,y0+d*s,outline="#FBB76A",width=2,dash=(6,3))
        tag="实机" if self.source=="usb" else "合成演示" if self.source=="demo" else "视频回放"
        canvas.create_rectangle(8,8,95,34,fill="#F5F6F1",outline="")
        canvas.create_text(51,21,text=tag,fill=ACCENT,font=("Microsoft YaHei UI",10))
    def reset_background(self):
        self.stop_record();self.tracker.reset();self.records=[];self.first_stamp=None
        self.last_state=None
        self.plot.set_path([],self.tracker.metric);self.status.set("背景已重置：请保持相机固定并让目标暂时离开画面")
    def clear_path(self):
        self.stop_record();self.tracker.clear_path();self.records=[];self.first_stamp=None
        self.plot.set_path([],self.tracker.metric);self.status.set("已清空轨迹")
    def calibrate_distance(self):
        if self.source not in ("usb","replay") or not self.last_state or self.last_state.xyz is None:
            self.status.set("请先让完整目标入镜并锁定，再输入到相机的已知距离");return
        reference=self.last_state
        value=simpledialog.askfloat("已知距离标定","目标中心沿镜头方向的距离 Z（米）：",minvalue=.02,maxvalue=100)
        if value is None:return
        try:
            if self.last_state is None or self.last_state.track_id!=reference.track_id or not self.last_state.xyz:
                raise ValueError("目标已丢失，请重新标定")
            self.tracker.calibrate_depth(value,reference);self.metric.set(True);self.size.set(f"{self.tracker.object_size_m:.8g}")
            self.stop_record();self.records=[];self.first_stamp=None;self.save_settings()
            self.status.set("距离标定成功；目标转动或形变会影响尺寸测距")
        except ValueError as e:messagebox.showerror("标定失败",str(e))
    def export_csv(self,path=None):
        if not self.records:self.status.set("暂无轨迹记录");return
        if path is None:path=filedialog.asksaveasfilename(defaultextension=".csv",initialfile="trajectory.csv",filetypes=[("CSV","*.csv")])
        if not path:return
        with open(path,"w",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f);writer.writerow(FIELDS);writer.writerows(self.records)
        self.status.set("已导出："+str(path))
    def save_frame(self):
        if self.last_rgb is None:return
        path=filedialog.asksaveasfilename(defaultextension=".png",initialfile="openmv_frame.png",filetypes=[("PNG","*.png")])
        if path:Image.fromarray(self.last_rgb).save(path)
    def toggle_record(self):
        if self.recording:self.stop_record();return
        if self.last_gray is None:self.status.set("收到画面后可开始录制");return
        directory=LOGS/("session_"+time.strftime("%Y%m%d_%H%M%S"))
        directory.mkdir(parents=True,exist_ok=True)
        h,w=self.last_gray.shape;fps=max(1,min(60,self.rate or 25))
        video=cv2.VideoWriter(str(directory/"video.avi"),cv2.VideoWriter_fourcc(*"MJPG"),fps,(w,h))
        if not video.isOpened():self.status.set("无法创建视频文件");return
        f=(directory/"trajectory.csv").open("w",encoding="utf-8-sig",newline="")
        writer=csv.writer(f);writer.writerow(FIELDS)
        (directory/"metadata.json").write_text(json.dumps({"source":self.source,"fps_nominal":fps,
            "coordinate":"camera: X right, Y up, Z forward","metric":self.tracker.metric,
            "camera_qvga":self.tracker.camera,"profile":self.profile,
            "target_height_m":self.tracker.object_size_m if self.tracker.metric else None,"hfov_deg":self.tracker.hfov_deg,
            "note":"CSV timestamps preserve received timing; AVI uses nominal frame rate."},indent=2),encoding="utf-8")
        self.recording=(video,f,writer,directory,(w,h));self.rec_btn.configure(text="停止录制")
        self.status.set("正在录制："+str(directory))
    def stop_record(self):
        if not self.recording:return
        writer,f,_,directory,_=self.recording;writer.release();f.close();self.recording=None
        self.rec_btn.configure(text="开始录制");self.status.set("录制完成："+str(directory))
    def finish_smoke(self):
        if self.args.screenshot:
            self.root.update()
            user32=ctypes.windll.user32
            user32.GetParent.argtypes=[ctypes.c_void_p];user32.GetParent.restype=ctypes.c_void_p
            hwnd=user32.GetParent(self.root.winfo_id())
            ImageGrab.grab(window=hwnd).save(self.args.screenshot)
        if self.args.report:
            report={"source":self.source,"frames":self.frame_count,"points":self.total_points,"errors":self.errors,
                    "preview_loaded":self.photo is not None,"model_loaded":self.model is not None,
                    "receive_fps":self.rate,
                    "processing_ms":self.last_state.processing_ms if self.last_state else None}
            Path(self.args.report).write_text(json.dumps(report,indent=2),encoding="utf-8")
        self.close()
    def close(self):
        self.stop_source()

        if self.worker and self.worker.is_alive():self.worker.join(timeout=4)
        self.root.destroy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--demo",action="store_true");ap.add_argument("--port",default="")
    ap.add_argument("--autoconnect",action="store_true");ap.add_argument("--smoke-seconds",type=float,default=0)
    ap.add_argument("--screenshot");ap.add_argument("--report")
    args=ap.parse_args();LOGS.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=str(LOGS/"application.log"),level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    cv2.setNumThreads(1)
    root=tk.Tk();OpenMV3DApp(root,args);root.mainloop()

if __name__=="__main__":main()

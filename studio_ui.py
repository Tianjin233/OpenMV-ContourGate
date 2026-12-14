"""Light instrument panel for the USB preview and trajectory workspace."""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
import cv2
from geometry import nominal,validate_camera
import calibration
from board_bundle import bundle

BG="#F3F3EF"
PANEL="#FFFDF9"
TEXT="#1F302F"
MUTED="#596D69"
ACCENT="#12675B"
LINE="#D5DCD6"
RUST="#AB4E2A"
FONT="Microsoft YaHei UI"


def button(parent,label,command,primary=False):
    return ttk.Button(parent,text=label,command=command,style="Primary.TButton" if primary else "TButton")


def build(app, plot_class):
    style=ttk.Style()
    style.theme_use("clam")
    style.configure(".",font=(FONT,10),background=BG,foreground=TEXT)
    style.configure("TButton",background=PANEL,bordercolor=LINE,lightcolor=PANEL,darkcolor=PANEL,
                    padding=(11,6),relief="flat",width=0)
    style.map("TButton",background=[("active","#E0ECE5")],foreground=[("disabled","#91A19D")])
    style.configure("Primary.TButton",background=ACCENT,foreground="white",bordercolor=ACCENT,
                    darkcolor=ACCENT,lightcolor=ACCENT)
    style.map("Primary.TButton",background=[("active","#094D44"),("disabled","#90AAA1")])
    for name in ("TEntry","TCombobox"):
        style.configure(name,fieldbackground=PANEL,foreground=TEXT,padding=5,bordercolor=LINE)
    style.configure("Horizontal.TScale",troughcolor=LINE,background=ACCENT,borderwidth=0)
    style.map("TCheckbutton",background=[("active",BG)])
    app.root.option_add("*TCombobox*Listbox.font",(FONT,10))
    top=tk.Frame(app.root,bg=PANEL,padx=22,pady=12)
    top.pack(fill="x")
    logo=tk.Canvas(top,width=40,height=40,bg=PANEL,highlightthickness=0)
    logo.pack(side="left",padx=(0,10))
    for x,y,dx,dy in [(3,3,1,1),(37,3,-1,1),(3,37,1,-1),(37,37,-1,-1)]:
        logo.create_line(x+9*dx,y,x,y,x,y+9*dy,fill=ACCENT,width=3)
    logo.create_line(6,26,14,17,20,23,32,11,fill=ACCENT,width=2)
    logo.create_oval(27,7,35,15,fill=RUST,outline=PANEL)
    tk.Label(top,text="ContourGate",font=("Segoe UI",19,"bold"),bg=PANEL,fg=TEXT).pack(side="left")
    tk.Label(top,text="三维轨迹工作台",font=(FONT,11),bg=PANEL,fg=MUTED).pack(side="left",padx=14)
    app.mode_label=tk.Label(top,text="尚未连接",font=(FONT,10,"bold"),bg=PANEL,fg=ACCENT)
    app.mode_label.pack(side="right")
    tk.Label(top,text="OPENMV  /  H7 PLUS     OV5640",font=("Consolas",10),bg=PANEL,fg=MUTED).pack(side="right",padx=18)
    tk.Frame(app.root,bg=LINE,height=1).pack(fill="x")
    tools=ttk.Frame(app.root,padding=(22,12))
    tools.pack(fill="x")
    app.portbox=ttk.Combobox(tools,textvariable=app.port,width=8,state="readonly")
    app.portbox.pack(side="left")
    button(tools,"刷新",app.refresh_ports).pack(side="left",padx=6)
    app.connect_btn=button(tools,"连接相机",app.connect,True)
    app.connect_btn.pack(side="left")
    button(tools,"断开",app.stop_source).pack(side="left",padx=6)
    ttk.Separator(tools,orient="vertical").pack(side="left",fill="y",padx=10)
    button(tools,"打开视频",app.open_video).pack(side="left",padx=4)
    button(tools,"演示",app.start_demo).pack(side="left")
    button(tools,"标定与尺度",lambda:camera_dialog(app),True).pack(side="right")
    button(tools,"导出轨迹",app.export_csv).pack(side="right",padx=7)
    foot=tk.Frame(app.root,bg="#E1E9E2",padx=22,pady=8)
    foot.pack(side="bottom",fill="x")
    tk.Label(foot,textvariable=app.status,bg="#E1E9E2",fg=ACCENT,font=(FONT,9),anchor="w").pack(fill="x")
    controls=ttk.Frame(app.root,padding=(22,12,22,14))
    controls.pack(side="bottom",fill="x")
    app.small=tk.BooleanVar()
    def change():
        app.tracker.segmenter.small=app.small.get()
        app.threshold.set(18 if app.small.get() else 24)
        app.reset_background()
    ttk.Checkbutton(controls,text="小目标",variable=app.small,command=change).pack(side="left")
    ttk.Checkbutton(controls,text="神经滤波",variable=app.use_ai).pack(side="left",padx=16)
    ttk.Label(controls,text="差分阈值").pack(side="left")
    ttk.Scale(controls,from_=10,to=65,variable=app.threshold,length=138).pack(side="left",padx=10)
    readout=ttk.Label(controls,width=4,font=("Consolas",11,"bold"))
    readout.pack(side="left")
    def threshold_changed(*_):
        readout.configure(text=str(round(app.threshold.get())))
    app.threshold.trace_add("write",threshold_changed)
    threshold_changed()
    scene=ttk.Combobox(controls,width=10,state="readonly",values=("全场景","水平轨道","近斜面","远斜面"))
    scene.current(0)
    def scene_changed(_):
        app.tracker.segmenter.scene=scene.current()
        app.tracker.segmenter.roi=None
        app.small.set(bool(scene.current()))
        change()
    scene.bind("<<ComboboxSelected>>",scene_changed)
    scene.pack(side="left",padx=10)
    app.scene=scene
    app.lens_label=tk.StringVar()
    ttk.Label(controls,textvariable=app.lens_label,foreground=MUTED).pack(side="right")
    body=tk.Frame(app.root,bg=BG)
    body.pack(fill="both",expand=True,padx=22)
    body.columnconfigure(0,weight=55,uniform="view")
    body.columnconfigure(1,weight=45,uniform="view")
    body.rowconfigure(0,weight=1)
    def pane(col,title,tag):
        box=tk.Frame(body,bg=PANEL,highlightbackground=LINE,highlightthickness=1,padx=14,pady=12)
        box.grid(row=0,column=col,sticky="nsew",padx=(0,7) if not col else (7,0))
        head=tk.Frame(box,bg=PANEL)
        head.pack(fill="x",pady=(0,10))
        tk.Label(head,text=title,bg=PANEL,fg=TEXT,font=(FONT,12,"bold")).pack(side="left")
        tk.Label(head,text=tag,bg=PANEL,fg=MUTED,font=("Consolas",10)).pack(side="right")
        return box
    left=pane(0,"相机画面","01   /   IMAGE")
    right=pane(1,"空间轨迹","02   /   XYZ")
    bottom=tk.Frame(left,bg=PANEL)
    bottom.pack(side="bottom",fill="x")
    for label,command in [("重建背景",app.reset_background),("保存画面",app.save_frame),("开始录制",app.toggle_record)]:
        b=button(bottom,label,command)
        b.pack(side="left",padx=(0,7))
    app.rec_btn=b
    button(bottom,"全画幅",lambda:app.set_roi(None)).pack(side="right")
    tk.Label(left,textvariable=app.stats,bg=PANEL,fg=MUTED,font=(FONT,9),anchor="w").pack(side="bottom",fill="x",pady=9)
    app.preview=tk.Canvas(left,width=1,height=1,bg="#E8ECE7",highlightthickness=0,cursor="crosshair")
    app.preview.pack(fill="both",expand=True)
    app.preview.bind("<Configure>",lambda e:app.render_preview())
    app.preview.bind("<ButtonPress-1>",app.roi_start)
    app.preview.bind("<B1-Motion>",app.roi_move)
    app.preview.bind("<ButtonRelease-1>",app.roi_finish)
    row=tk.Frame(right,bg=PANEL)
    row.pack(side="bottom",fill="x")
    button(row,"视角复位",lambda:app.plot.home_view()).pack(side="left")
    button(row,"清空轨迹",app.clear_path).pack(side="left",padx=7)
    button(row,"已知距离标定",app.calibrate_distance).pack(side="right")
    tk.Label(right,textvariable=app.unit,font=(FONT,9),fg=MUTED,bg=PANEL,anchor="w").pack(side="bottom",fill="x",pady=(2,9))
    tk.Label(right,textvariable=app.xyz,bg=PANEL,fg=ACCENT,font=("Consolas",14,"bold"),anchor="w").pack(side="bottom",fill="x",pady=(6,0))
    app.plot=plot_class(right)
    app.plot.configure(width=1,height=1)
    app.plot.pack(fill="both",expand=True)



def camera_dialog(app):
    if app.source=="demo":
        app.status.set("演示使用合成相机，请断开演示后再标定")
        return
    win=tk.Toplevel(app.root,bg=BG,padx=20,pady=16)
    win.title("标定与尺度")
    win.transient(app.root)
    win.grab_set()
    win.resizable(False,False)
    ttk.Label(win,text="相机内参",font=(FONT,14,"bold")).pack(anchor="w")
    ttk.Label(win,text="以 320 × 240 为基准，焦距和主点使用像素单位。",foreground=MUTED).pack(anchor="w",pady=5)
    fields=ttk.Frame(win)
    fields.pack(fill="x")
    entries=[]
    for i,key in enumerate(("fx","fy","cx","cy","k1","k2","p1","p2")):
        v=tk.StringVar()
        entries.append(v)
        ttk.Label(fields,text=key).grid(row=i//4*2,column=i%4,sticky="w")
        ttk.Entry(fields,textvariable=v,width=13).grid(row=i//4*2+1,column=i%4,padx=(0,8),pady=(1,5))
    info=tk.StringVar()
    source=[None,None]
    def populate(camera,label):
        for entry,value in zip(entries,camera):
            entry.set(f"{value:.10g}")
        source[:]=[tuple(e.get() for e in entries),label]
        info.set(label)
    populate(app.tracker.camera,app.profile)
    ttk.Label(win,textvariable=info,foreground=ACCENT).pack(anchor="w",pady=4)
    views=[]
    row=ttk.Frame(win)
    row.pack(fill="x",pady=6)
    def capture():
        try:
            if app.source!="usb":
                raise ValueError("请先连接实机")
            calibration.collect(views,app.last_gray)
            info.set(f"已采集 {len(views)} 个视角，移动棋盘后继续")
        except (ValueError,cv2.error) as exc:
            info.set(str(exc)[:45])
    def fit():
        try:
            cam,rms=calibration.solve(views)
            populate(cam,f"棋盘格 · {len(views)} 个视角 · RMS {rms:.3f} px")
        except (ValueError,cv2.error) as exc:
            info.set(str(exc)[:48])
    button(row,"采集当前视图",capture).pack(side="left")
    button(row,"计算内参",fit).pack(side="left",padx=8)
    button(row,"恢复手册参数",lambda:populate(nominal(),"手册初值")).pack(side="right")
    ttk.Label(win,text="使用 10 × 7 方格的平面棋盘，采集至少 8 个不同视角。\n让棋盘覆盖中心和边缘，并分别向左右、上下倾斜。",foreground=MUTED).pack(anchor="w",pady=6)
    ttk.Separator(win).pack(fill="x",pady=8)
    metric=tk.BooleanVar(value=app.tracker.metric)
    size=tk.StringVar(value=app.size.get())
    row=ttk.Frame(win)
    row.pack(fill="x")
    ttk.Checkbutton(row,text="用目标正面高度估算米制坐标",variable=metric).pack(side="left")
    ttk.Label(row,text="高度 (m)").pack(side="left",padx=(20,4))
    ttk.Entry(row,textvariable=size,width=10).pack(side="left")
    ttk.Label(win,text="默认首个完整目标 Z = 1。更换目标或改变朝向后需重新定标。",foreground=MUTED).pack(anchor="w",pady=8)
    def values():
        cam=validate_camera([float(v.get()) for v in entries])
        label=source[1] if tuple(e.get() for e in entries)==source[0] else "手动内参"
        h=float(size.get()) if metric.get() else 0.
        if metric.get() and not .001<=h<=20:
            raise ValueError("请输入 0.001 至 20 米的目标高度")
        return cam,h,label
    def apply(export=False):
        try:
            cam,h,label=values()
            if export:
                code=bundle(app.assets,cam,h,app.threshold.get())
                path=filedialog.asksaveasfilename(parent=win,title="保存独立板端脚本",initialfile="main.py",defaultextension=".py")
                if path:
                    Path(path).write_text(code,encoding="utf-8")
                    info.set("已导出含当前内参与尺度的独立脚本")
                return
            app.apply_camera(cam,h,label)
            win.destroy()
        except (ValueError,OSError) as e:
            messagebox.showerror("无法应用",str(e),parent=win)
    row=ttk.Frame(win)
    row.pack(fill="x",pady=(12,0))
    button(row,"导出板端脚本",lambda:apply(True)).pack(side="left")
    button(row,"应用并保存",apply,True).pack(side="right")
    button(row,"取消",win.destroy).pack(side="right",padx=8)

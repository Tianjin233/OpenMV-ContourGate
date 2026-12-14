"""Automated UI recording/export/replay check, no dialog or human clicks."""
import argparse
import csv
import json
import tkinter as tk
if __name__ != "__main__":
    import unittest
    raise unittest.SkipTest("Run test_ui_integration.py separately on a desktop")
from pathlib import Path
from unittest.mock import patch
from openmv3d_app import OpenMV3DApp, LOGS

root=tk.Tk()
args=argparse.Namespace(port="",demo=False,autoconnect=False,smoke_seconds=0,screenshot=None,report=None)
app=OpenMV3DApp(root,args)
app.start_demo()
result={}; directory=None

def start_record():
    app.toggle_record()
    global directory
    directory=app.recording[3] if app.recording else None

def export_and_replay():
    app.stop_record()
    app.export_csv(LOGS/"ui_export_test.csv")
    result["csv_rows"]=len(list(csv.reader((LOGS/"ui_export_test.csv").open(encoding="utf-8-sig"))))-1
    result["recording_created"]=bool(directory and (directory/"video.avi").stat().st_size>10000)
    app.stop_source()
    result["before_replay_frames"]=app.frame_count
    with patch("openmv3d_app.filedialog.askopenfilename",return_value=str(directory/"video.avi")):
        app.open_video()

def finish():
    result["replayed_frames"]=app.frame_count-result["before_replay_frames"]
    result["errors"]=app.errors
    result["demo_calibration_restored"]=not app.tracker.metric
    (LOGS/"ui_integration.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    app.close()
    if not(result["csv_rows"]>20 and result["recording_created"] and result["replayed_frames"]>20 and not result["errors"]):
        raise AssertionError(result)

root.after(1300,start_record)
root.after(3200,export_and_replay)
root.after(6500,finish)
root.mainloop()

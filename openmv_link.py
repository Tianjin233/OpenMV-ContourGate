"""Independent USB debugger client using OpenMV's documented packet format.

Wire constants referenced from OpenMV v4.5.9 tools/pyopenmv.py (MIT).
Implementation below is original; no IDE process or copied library is used.
"""
from __future__ import annotations
import struct
import time
from pathlib import Path
import cv2
import numpy as np
import serial
from serial.tools import list_ports


def ports():
    return sorted(list_ports.comports(), key=lambda p:(p.vid != 0x37C5,p.device))


class OpenMVLink:
    def __init__(self, port):
        self.serial=serial.Serial(port,921600,timeout=.15,write_timeout=2)
        self.firmware=None
        self.architecture=""
        self.last_frame_time=None

    def command(self, code, length=0, payload=None):
        self.serial.write(struct.pack("<BBI",0x30,code,length))
        if payload is not None: self.serial.write(payload)

    def read_exact(self, length, timeout=2.):
        end=time.monotonic()+timeout
        buf=bytearray()
        while len(buf)<length and time.monotonic()<end:
            buf.extend(self.serial.read(length-len(buf)))
        if len(buf)!=length:
            raise TimeoutError(f"OpenMV USB incomplete packet: {len(buf)}/{length}")
        return bytes(buf)

    def start(self, script_path):
        self.start_code(Path(script_path).read_text(encoding="utf-8-sig"))

    def start_code(self, source):
        self.serial.reset_input_buffer()
        self.command(0x80,12)
        self.firmware=struct.unpack("<III",self.read_exact(12))
        if not (1<=self.firmware[0]<=20): raise ValueError("Not an OpenMV firmware response")
        self.command(0x83,64)
        self.architecture=self.read_exact(64).split(b"\0")[0].decode(errors="replace")
        self.command(0x06)  # stop existing script, no filesystem changes
        # Stopping a running script triggers MicroPython's soft reboot. Allow
        # that transition to finish before uploading the next script.
        time.sleep(.65)
        self.read_text()  # expected KeyboardInterrupt/old logs belong to stop
        self.command(0x0D,4,struct.pack("<I",1))
        script=source.encode("utf-8")
        self.command(0x05,len(script),script)
        time.sleep(.15)

    def read_frame(self):
        self.command(0x81,12)
        w,h,fmt=struct.unpack("<III",self.read_exact(12))
        if w==0 or h==0: return None
        if not (8<=w<=2048 and 8<=h<=2048): raise ValueError("Invalid framebuffer dimensions")
        count=fmt if fmt>2 else w*h*fmt
        if not 1<=count<=4_194_304: raise ValueError("Invalid framebuffer length")
        self.command(0x82,count)
        data=self.read_exact(count)
        if fmt==1: gray=np.frombuffer(data,np.uint8).reshape(h,w).copy()
        elif fmt==2:
            raw=np.frombuffer(data,np.uint16).reshape(h,w)
            rgb=np.stack((((raw>>11)&31)*255//31,((raw>>5)&63)*255//63,(raw&31)*255//31),axis=-1).astype(np.uint8)
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        else: gray=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape!=(h,w): raise ValueError("Invalid framebuffer image")
        return gray

    def read_text(self):
        self.command(0x8E,4)
        length=struct.unpack("<I",self.read_exact(4))[0]
        if length>16384: raise ValueError("Unexpected OpenMV text buffer length")
        if length:
            self.command(0x8F,length)
            return self.read_exact(length).decode("utf-8",errors="replace")
        return ""

    def close(self):
        if self.serial.is_open: self.serial.close()

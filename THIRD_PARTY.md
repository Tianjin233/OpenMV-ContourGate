# Third-party notices
Application code and ContourGate weights in this project were authored for this user's project. Reference paper implementations and weights are not included in the application.

Runtime dependencies:
- Python 3.11 and Tk/Tcl (PSF / Tcl licenses).
- NumPy 2.2.6 (BSD-3-Clause; bundled numerical libraries have their own notices).
- OpenCV Python 4.12.0.88 (OpenCV Apache-2.0 and wrapper MIT; FFmpeg and bundled codec notices in LICENSE-3RD-PARTY).
- Pillow 11.3.0 (HPND and bundled library notices).
- pyserial 3.5 (BSD-3-Clause).
- PyInstaller 6.16.0 used as packaging tool (GPL with bootloader exception).

Redistributed license texts are collected in licenses/. Preserve them and the _internal folder when copying the release.
The wire-level OpenMV debugger command IDs were referenced from the public MIT-licensed OpenMV tools/pyopenmv.py, v4.5.9:
https://github.com/openmv/openmv/blob/v4.5.9/tools/pyopenmv.py
No source functions from that file were copied; openmv_link.py implements the public packet protocol independently.
OpenMV project copyright: Ibrahim Abdelkader and Kwabena W. Agyeman.

# OpenMV4 H7 Plus | OpenMV3DTracker capture endpoint
# The PC terminal uses the public USB framebuffer protocol, independently of IDE.
# Volatile capture script for the desktop preview.
import sensor
import time

sensor.reset()
sensor.set_pixformat(sensor.GRAYSCALE)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1500)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)
try:
    sensor.set_auto_exposure(False)
except Exception:
    pass

print("OPENMV3D_CAPTURE_READY")
while True:
    sensor.snapshot()
    time.sleep_ms(15)

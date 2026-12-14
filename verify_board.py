"""Run generated and live QVGA checks in RAM. No image or identifier saved."""
import argparse
import json
import time
import statistics
from pathlib import Path
from board_bundle import bundle
from openmv_link import OpenMVLink

ROOT = Path(__file__).parent


def sample(link, script, period, generated):
    link.start_code(script)
    logs = ""
    until = time.monotonic()+period
    while time.monotonic() < until:
        logs += link.read_text()
        if "Traceback" in logs:
            raise RuntimeError(logs[-600:])
        if generated and "TEST_END" in logs:
            break
        time.sleep(.025)
    rows = [json.loads(line[5:]) for line in logs.split("\n")[:-1] if line.startswith("CG3D ")]
    if "CG3D_READY" not in logs or len(rows) < 15:
        raise RuntimeError(logs[-500:])
    counts = {s:sum(r["status"]==s for r in rows) for s in set(r["status"] for r in rows)}
    assert all((r["status"]=="TRACKING") == bool(r["xyz"]) for r in rows)
    if generated:
        assert {"TRACKING","SEARCH","CLIPPED"} <= counts.keys(), counts
        assert "TEST_END" in logs
    tracking = [r["processing_us"] for r in rows if r["status"]=="TRACKING"]
    return dict(samples=len(rows), states=counts, last_frame=rows[-1]["frame"],
                fps_median=statistics.median(r["fps"] for r in rows),
                processing_ms_median=statistics.median(r["processing_us"] for r in rows)/1000,
                tracking_ms_median=statistics.median(tracking)/1000 if tracking else None,
                min_free_heap=min(r["heap_free"] for r in rows))


def run(port):
    link = OpenMVLink(port)
    original = bundle(ROOT)
    generated = original.replace("background.replace(sensor.snapshot())","background.clear()")
    generated = generated.replace("while True:", "while frame_number < 200:")
    generated = generated.replace("    img = sensor.snapshot()", """    img = sensor.snapshot()
    img.clear()
    if 16 <= frame_number < 140:
        side = int(40+8*math.sin(frame_number*.05))
        img.draw_rectangle((60+frame_number,85,side,side),color=210,fill=True)
    elif frame_number > 165:
        img.draw_rectangle((306,90,14,45),color=210,fill=True)""")
    generated += "\nprint('TEST_END')\nwhile True: time.sleep_ms(100)\n"
    try:
        a = sample(link,generated,15,True)
        b = sample(link,original,10,False)
        return dict(firmware=link.firmware,generated=a,live=b)
    except BaseException:
        link.start_code("exec(open('main.py').read())")
        raise
    finally:
        link.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port")
    args = ap.parse_args()
    print(json.dumps(run(args.port), indent=2))

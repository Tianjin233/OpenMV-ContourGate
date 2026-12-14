"""Build a self-contained OpenMV RAM script from the same sources as main.py."""
from pathlib import Path
import math
from geometry import nominal, validate_camera


def bundle(root, camera=None, height=0., threshold=24):
    camera = validate_camera(camera if camera is not None else nominal())
    if not math.isfinite(height) or (height and not .001 <= height <= 20):
        raise ValueError("Invalid target size")
    if not 10 <= threshold <= 65:
        raise ValueError("Invalid threshold")
    parts = []
    for name in ("contour_gate_weights", "contour_gate_runtime", "geometry", "main"):
        source = (Path(root)/(name+".py")).read_text(encoding="utf-8-sig")
        parts.append("\n".join(line for line in source.splitlines()
                               if not line.startswith(("from geometry import ", "from contour_gate_"))))
    source = "\n".join(parts)
    return (source.replace("CAMERA = nominal()", "CAMERA = " + repr(camera))
            .replace("OBJECT_HEIGHT_M = 0.0", "OBJECT_HEIGHT_M = " + repr(float(height)))
            .replace("DIFFERENCE_THRESHOLD = 24", "DIFFERENCE_THRESHOLD = " + str(round(threshold))))


if __name__ == "__main__":
    import argparse
    from openmv_link import OpenMVLink
    import time
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port")
    args = ap.parse_args()
    link = OpenMVLink(args.port)
    try:
        link.start_code(bundle(Path(__file__).parent))
        output = ""
        until = time.monotonic()+9
        while time.monotonic()<until:
            output += link.read_text()
            if "Traceback" in output:
                raise RuntimeError(output)
            if "CG3D_READY" in output and "CG3D " in output:
                print(output)
                break
            time.sleep(.05)
        else:
            raise TimeoutError(output)
    finally:
        link.close()

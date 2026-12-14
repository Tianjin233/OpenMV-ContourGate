"""Shared scalar camera model and silhouette scale estimator for MicroPython."""
import math

# WT H7 Plus manual, p. 3. Full QVGA frame, no digital crop.
def nominal(hfov=70.8, vfov=55.6):
    fx = 160 / math.tan(hfov * math.pi / 360)
    fy = 120 / math.tan(vfov * math.pi / 360) if vfov else fx
    return (fx, fy, 159.5, 119.5, 0., 0., 0., 0.)


def validate_camera(values):
    if len(values) != 8:
        raise ValueError("Expected fx, fy, cx, cy, k1, k2, p1, p2")
    cam = tuple(float(v) for v in values)
    fx, fy, cx, cy, k1, k2, p1, p2 = cam
    if not all(math.isfinite(v) for v in cam) or not (
        40 <= fx <= 2000 and 40 <= fy <= 2000 and 0 <= cx < 320 and 0 <= cy < 240
        and abs(k1) <= 2 and abs(k2) <= 3 and max(abs(p1), abs(p2)) <= .2
    ):
        raise ValueError("Invalid QVGA camera parameters")
    for u in (0, 160, 319):
        for v in (0, 120, 239):
            ray(cam, u, v)
    return cam


def ray(cam, u, v):
    fx, fy, cx, cy, k1, k2, p1, p2 = cam
    xd, yd = (u - cx) / fx, (v - cy) / fy
    if not (k1 or k2 or p1 or p2):
        return xd, yd
    x, y = xd, yd
    for _ in range(8):
        xx, yy, xy = x*x, y*y, x*y
        r = xx + yy
        s = 1 + r * (k1 + r*k2)
        if s < .25 or s > 4:
            raise ValueError("Unstable lens coefficients")
        nx = (xd - 2*p1*xy - p2*(r + 2*xx)) / s
        ny = (yd - 2*p2*xy - p1*(r + 2*yy)) / s
        if abs(x-nx) + abs(y-ny) < .0001:
            return nx, ny
        x, y = nx, ny
    xx, yy, xy = x*x, y*y, x*y
    r = xx + yy
    s = 1 + r * (k1 + r*k2)
    if abs(x*s + 2*p1*xy + p2*(r + 2*xx) - xd) > .005 or abs(y*s + 2*p2*xy + p1*(r + 2*yy) - yd) > .005:
        raise ValueError("Lens correction did not converge")
    return x, y


def observe(cam, u, v, w, h, area, width=320, height=240):
    sx, sy = 320 / width, 240 / height
    u, v = (u+.5)*sx-.5, (v+.5)*sy-.5
    x, y = ray(cam, u, v)
    a, b = w*sx*.5, h*sy*.5
    angular_w = ray(cam, u+a, v)[0] - ray(cam, u-a, v)[0]
    angular_h = ray(cam, u, v+b)[1] - ray(cam, u, v-b)[1]
    if min(angular_h, angular_w, area) <= 0:
        raise ValueError("Degenerate silhouette")
    area_scale = math.sqrt(angular_w * angular_h * area / (w*h))
    return (x, -y, angular_h, max(angular_w, angular_h), area_scale)


class ShapeScale:
    """Anchor projected height, long side and sqrt(area) on the same track."""
    def __init__(self):
        self.anchor = None

    def update(self, obs, height_m, quality):
        if self.anchor is None:
            self.anchor = obs[2:]
        h, length, area = self.anchor
        rh, rl, ra = obs[2]/h, obs[3]/length, obs[4]/area
        # When the vertical span rotates out of agreement, rely on the other
        # two cues. Suppress area loss when the mask becomes fragmented.
        disagreement = abs(rl-ra) / max(rl, ra)
        wh = .32 / (1 + 40 * ((rh-rl)/max(rh, rl))**2)
        wa = .52 * max(.15, quality) / (1 + 12 * disagreement**2)
        wl = .36
        ratio = (wh*rh + wl*rl + wa*ra) / (wh+wl+wa)
        reliability = max(.05, quality / (1 + 12*disagreement**2))
        return (height_m/h if height_m else 1.) / ratio, reliability

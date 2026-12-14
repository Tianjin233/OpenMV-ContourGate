"""ContourGate v2 learns observation reliability, not metric depth."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np

FEATURES, HIDDEN = 8, 16
SCHEMA = "contour_gate_v2"

def features(obs, pred, previous_obs, velocity, dt, quality, height_px):
    innovation = (obs - pred) / .15
    return np.asarray([
        np.clip(innovation, -5, 5),
        np.clip((obs - previous_obs) / .15, -5, 5),
        np.clip(velocity * dt / .15, -3, 3),
        min(abs(innovation), 5),
        np.clip(quality, 0, 1), min(height_px / 80, 2),
        np.clip(dt / .05, .2, 6), min(abs(obs - previous_obs) / .15, 5),
    ], dtype=np.float32)

class TemporalGateNet:
    def __init__(self, w1, b1, w2, b2, metadata=None):
        self.w1, self.b1 = np.asarray(w1, np.float32), np.asarray(b1, np.float32)
        self.w2, self.b2 = np.asarray(w2, np.float32), np.asarray(b2, np.float32)
        if (self.w1.shape, self.b1.shape, self.w2.shape, self.b2.shape) != ((8,16),(16,),(16,1),(1,)):
            raise ValueError("Incompatible ContourGate model dimensions")
        if not all(np.isfinite(a).all() for a in (self.w1,self.b1,self.w2,self.b2)):
            raise ValueError("Model contains non-finite weights")
        self.metadata = metadata or {}

    def predict(self, x):
        logit = float((np.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2).item())
        return float(np.clip(1 / (1 + math.exp(-max(-30, min(30, logit)))), .03, .95))

    def save(self, path):
        data = {"schema": SCHEMA, "parameter_count": 161, "metadata": self.metadata}
        data.update({k: getattr(self,k).tolist() for k in ("w1","b1","w2","b2")})
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError("Old model format; run train_edge_model.py")
        return cls(*(data[k] for k in ("w1","b1","w2","b2")), metadata=data.get("metadata"))

class TemporalDepthFilter:
    def __init__(self, model=None, fixed_gate=None):
        self.model, self.fixed_gate = model, fixed_gate
        self.reset()

    def reset(self):
        self.value = self.previous_obs = None
        self.velocity = 0.
        self.last_gate = 1.

    def update(self, depth, dt, quality=1., height_px=30.):
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError("Depth must be finite and positive")
        obs = math.log(depth)
        dt = max(.01, min(.3, dt))
        if self.value is None:
            self.value = self.previous_obs = obs
            return depth, 1.
        pred = self.value + self.velocity * dt
        x = features(obs, pred, self.previous_obs, self.velocity, dt, quality, height_px)
        if self.fixed_gate is not None: gate = self.fixed_gate
        elif self.model is not None: gate = self.model.predict(x)
        else: gate = .35
        delta = obs - pred
        self.value = pred + gate * delta
        self.velocity = float(np.clip(.92*self.velocity + .12*gate*delta/dt, -2., 2.))
        self.previous_obs, self.last_gate = obs, gate
        return math.exp(self.value), gate

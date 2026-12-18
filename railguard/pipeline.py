"""End-to-end RailGuard pipeline for one LiDAR scan."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .corridor import Corridor
from .detector import build_detector
from .ground import split_ground
from .preprocess import preprocess
from .rails import extract_rails
from .risk import assess


@dataclass
class FrameResult:
    points: np.ndarray
    height: np.ndarray
    ground_mask: np.ndarray
    track: object
    corridor: Corridor
    detections: list
    alerts: list
    overall: str
    info: dict
    timings_ms: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "overall": self.overall,
            **self.info,
            "track_confidence": round(self.track.confidence, 2),
            "rails_seen_up_to_m": round(self.track.x_valid, 1),
            "num_points": int(len(self.points)),
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
            "alerts": [a.as_dict() for a in self.alerts],
        }


class RailGuard:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.detector = build_detector(cfg["detector"])

    def set_speed(self, kmph: float):
        self.cfg["risk"]["train_speed_kmph"] = float(kmph)

    def process(self, pts: np.ndarray) -> FrameResult:
        t = {}
        t0 = time.perf_counter()
        pts = preprocess(pts, self.cfg.get("preprocess", {}))
        t["preprocess"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        ground_mask, height, gmodel = split_ground(pts, self.cfg["ground"])
        t["ground"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        track = extract_rails(pts, height, self.cfg["track"])
        corridor = Corridor(track, self.cfg["corridor"])
        t["rails"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        dets = self.detector.detect(pts, height, ground_mask, track,
                                    min_height=float(self.cfg["corridor"]["height_min_m"]),
                                    exclude_mask=track.rail_mask, ground_model=gmodel)
        t["detect"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        alerts, overall, info = assess(dets, pts, height, corridor, self.cfg["risk"],
                                       int(self.cfg["corridor"]["min_intrusion_points"]))
        t["risk"] = (time.perf_counter() - t0) * 1e3
        t["total"] = sum(t.values())
        return FrameResult(pts, height, ground_mask, track, corridor, dets, alerts, overall, info, t)

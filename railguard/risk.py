"""Risk assessment: corridor intrusion, distance along track, time-to-collision, stopping distance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .corridor import Corridor
from .detector import Detection, points_in_box

LEVELS = {"GREEN": 0, "AMBER": 1, "RED": 2}


@dataclass
class Alert:
    det: Detection
    level: str
    zone: str                 # "corridor" | "buffer" | "outside"
    distance_m: float         # distance ahead along the track
    lateral_m: float          # min |offset| from track centre line
    ttc_s: float
    can_stop: bool
    reason: str

    def as_dict(self):
        x, y, z, dx, dy, dz, yaw = self.det.box
        return {
            "level": self.level, "class": self.det.label, "score": round(self.det.score, 2),
            "zone": self.zone, "distance_m": round(self.distance_m, 1),
            "lateral_m": round(self.lateral_m, 2), "ttc_s": round(self.ttc_s, 1),
            "can_stop": self.can_stop, "size_lwh": [round(dx, 2), round(dy, 2), round(dz, 2)],
            "reason": self.reason,
        }


def stopping_distance(speed_mps: float, decel: float, reaction_s: float) -> float:
    return speed_mps * reaction_s + speed_mps ** 2 / (2 * max(decel, 1e-3))


def assess(dets: list[Detection], pts: np.ndarray, height: np.ndarray, corridor: Corridor, cfg: dict,
           min_intrusion_points: int = 3) -> tuple[list[Alert], str, dict]:
    v = float(cfg["train_speed_kmph"]) / 3.6
    s_stop = stopping_distance(v, float(cfg["decel_mps2"]), float(cfg["reaction_time_s"]))
    red_ttc, amber_ttc = float(cfg["red_ttc_s"]), float(cfg["amber_ttc_s"])
    watch = set(cfg.get("watch_classes", []))
    ignore = set(cfg.get("ignore_classes", []))

    in_corr, in_buf, off = corridor.zones(pts, height)
    alerts: list[Alert] = []
    for d in dets:
        if d.label in ignore:
            continue
        idx = d.point_idx if d.point_idx is not None and len(d.point_idx) else np.flatnonzero(points_in_box(pts, d.box, 0.1))
        if len(idx) == 0:
            continue
        n_corr = int(in_corr[idx].sum())
        n_buf = int(in_buf[idx].sum())
        lat = float(np.abs(off[idx]).min())
        if n_corr >= min_intrusion_points:
            zone = "corridor"
            dist = float(pts[idx[in_corr[idx]], 0].min())
        elif n_buf >= min_intrusion_points:
            zone = "buffer"
            dist = float(pts[idx[in_buf[idx]], 0].min())
        else:
            zone = "outside"
            dist = float(pts[idx, 0].min())
        ttc = dist / v if v > 0 else float("inf")
        can_stop = dist > s_stop

        if zone == "corridor" and ttc < red_ttc:
            level, reason = "RED", "obstacle inside clearance corridor"
        elif zone == "corridor":
            level, reason = "AMBER", "obstacle inside corridor (far)"
        elif zone == "buffer" and d.label in watch and ttc < amber_ttc:
            level, reason = "AMBER", f"{d.label.lower()} close to the track - may enter"
        else:
            level, reason = "GREEN", "clear of corridor"
        if level != "GREEN" and not can_stop:
            reason += " - beyond braking capability, sound horn / emergency brake"
        alerts.append(Alert(d, level, zone, dist, lat, ttc, can_stop, reason))

    alerts.sort(key=lambda a: (-LEVELS[a.level], a.distance_m))
    overall = alerts[0].level if alerts else "GREEN"
    info = {"speed_kmph": cfg["train_speed_kmph"], "stopping_distance_m": round(s_stop, 1)}
    return alerts, overall, info

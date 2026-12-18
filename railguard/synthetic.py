"""Synthetic Indian broad-gauge railway scenes (for demos, tests and sanity checks).

Not a replacement for real data - it lets the whole pipeline run without downloading anything.
"""
from __future__ import annotations

import numpy as np

from . import augment as A

GAUGE_SEP = 1.676 + 0.074      # rail centre-to-centre
SENSOR_HEIGHT = 2.6            # LiDAR above ballast (front of locomotive)
TRACK_SPACING = 5.3            # distance to the adjacent track centre (placeholder)

SCENARIOS = {
    "clear": [],
    "cattle": [("cow", 55, 0.3), ("cow", 62, -0.9), ("pole", None, None)],
    "person_near": [("person", 38, 3.0), ("pole", None, None)],
    "level_crossing": [("car", 95, 0.0), ("person", 30, -3.1), ("pole", None, None)],
    "boulder": [("boulder", 45, 0.2), ("pole", None, None)],
    "mixed": [("cow", 60, 0.4), ("person", 32, 3.0), ("car", 115, 0.5), ("boulder", 80, -0.4),
              ("person", 25, -6.5), ("pole", None, None)],
}


def track_centre(x, curvature):
    return curvature * x ** 2


def make_scene(scenario: str = "mixed", seed: int = 0, curvature: float = 0.0004, x_max: float = 150.0,
               n_ground: int = 70000):
    """Returns (points (N,4) float32 in sensor frame, list of ground-truth dicts)."""
    rng = np.random.default_rng(seed)
    z0 = -SENSOR_HEIGHT

    def ground_z(x, y):
        yc = y - track_centre(x, curvature)
        z = np.full_like(np.asarray(x, dtype=float), z0)
        # flat ballast bed covers both tracks; embankment slopes away beyond the shoulders
        over = np.maximum(-3.2 - yc, 0) + np.maximum(yc - (TRACK_SPACING + 3.2), 0)
        z = z - 0.45 * over
        return z + 0.02 * np.sin(0.05 * x)

    # ground: uniform in range -> density ~ 1/r like a real spinning LiDAR
    r = rng.uniform(3, x_max, n_ground)
    az = rng.uniform(-np.pi / 3, np.pi / 3, n_ground)
    gx, gy = r * np.cos(az), r * np.sin(az)
    keep = np.abs(gy - track_centre(gx, curvature)) < 22
    gx, gy = gx[keep], gy[keep]
    gz = ground_z(gx, gy) + rng.normal(0, 0.025, gx.shape)
    gi = rng.uniform(0.05, 0.3, gx.shape)
    parts = [np.stack([gx, gy, gz, gi], 1)]

    # rails (ego + adjacent track) - bright, 0.17 m above ballast; sleepers every 0.6 m
    for tc in (0.0, TRACK_SPACING):
        for side in (-1, 1):
            n = 3000
            rx = 3.0 * (x_max / 3.0) ** rng.uniform(0, 1, n)  # point density falls ~1/r like the ground
            ry = track_centre(rx, curvature) + tc + side * GAUGE_SEP / 2 + rng.normal(0, 0.015, n)
            rz = ground_z(rx, ry) + 0.17 + rng.normal(0, 0.01, n)
            parts.append(np.stack([rx, ry, rz, rng.uniform(0.6, 0.95, n)], 1))
        sx = np.arange(3, 60, 0.6)
        for x in sx:
            m = 6
            yy = track_centre(x, curvature) + tc + rng.uniform(-1.35, 1.35, m)
            parts.append(np.stack([np.full(m, x) + rng.normal(0, 0.05, m), yy,
                                   ground_z(np.full(m, x), yy) + 0.03, np.full(m, 0.35)], 1))

    gts = []
    for kind, x, off in SCENARIOS[scenario]:
        if kind == "pole":  # OHE masts every 60 m on the left side
            for px in np.arange(15, x_max, 60):
                py = track_centre(px, curvature) + 3.4
                parts.append(A.place(A.make_pole(rng, px), px, py, ground_z(np.array([px]), np.array([py]))[0]))
            continue
        y = track_centre(x, curvature) + off
        gzv = ground_z(np.array([x]), np.array([y]))[0]
        if kind == "cow":
            obj, label = A.make_cow(rng, x, yaw=rng.uniform(-0.5, 0.5) + np.pi / 2 * rng.integers(0, 2)), "Animal"
        elif kind == "person":
            obj, label = A.make_person(rng, x), "Person"
        elif kind == "car":
            obj, label = A.make_box(rng, x, np.array([4.2, 1.8, 1.5]), yaw=np.pi / 2), "RoadVehicle"
        elif kind == "boulder":
            obj, label = A.make_boulder(rng, x, 0.45), "Unknown"
        else:
            raise ValueError(kind)
        placed = A.place(obj, x, y, gzv)
        parts.append(placed)
        gts.append({"label": label, "x": x, "lateral": off, "box": A.box_of(placed)})

    pts = np.vstack(parts).astype(np.float32)
    rng.shuffle(pts)
    return pts, gts

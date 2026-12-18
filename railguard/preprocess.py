"""Pre-processing: crop, remove self-returns and fog / rain / dust clutter."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def crop(pts: np.ndarray, min_range: float = 2.0, max_range: float = 200.0) -> np.ndarray:
    r = np.linalg.norm(pts[:, :2], axis=1)
    return pts[(r >= min_range) & (r <= max_range)]


def remove_clutter(pts: np.ndarray, near_range: float = 25.0, radius: float = 0.5,
                   min_neighbors: int = 4) -> np.ndarray:
    """Drop isolated returns close to the sensor (fog backscatter, rain drops, dust).

    Real objects close to the sensor produce dense point groups; backscatter is sparse and random.
    Only applied within `near_range`, where real surfaces are always dense.
    """
    r = np.linalg.norm(pts[:, :3], axis=1)
    near = np.flatnonzero(r < near_range + radius)
    if len(near) == 0:
        return pts
    sub = pts[near, :3]  # neighbours of near points are themselves near (radius << near_range margin)
    tree = cKDTree(sub)
    d, _ = tree.query(sub, k=min_neighbors + 1, distance_upper_bound=radius)
    isolated = ~np.isfinite(d[:, -1])  # fewer than min_neighbors other points within radius
    keep = np.ones(len(pts), bool)
    keep[near[isolated]] = False
    return pts[keep]


def preprocess(pts: np.ndarray, cfg: dict) -> np.ndarray:
    pts = crop(pts, float(cfg.get("min_range", 2.0)), float(cfg.get("max_range", 200.0)))
    if cfg.get("remove_clutter", True):
        pts = remove_clutter(pts, float(cfg.get("clutter_near_range", 25.0)),
                             float(cfg.get("clutter_radius", 0.5)), int(cfg.get("clutter_min_neighbors", 4)))
    return pts

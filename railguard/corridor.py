"""Danger corridor ("clearance tube") around the ego track."""
from __future__ import annotations

import numpy as np

from .rails import TrackModel


class Corridor:
    def __init__(self, track: TrackModel, cfg: dict):
        self.track = track
        self.half_width = float(cfg["half_width_m"])
        self.hmin = float(cfg["height_min_m"])
        self.hmax = float(cfg["height_max_m"])
        self.buffer = float(cfg["buffer_m"])

    def zones(self, pts: np.ndarray, height: np.ndarray):
        """Return (in_corridor, in_buffer, lateral_offset) masks for points."""
        off = self.track.lateral_offset(pts[:, :2])
        h_ok = (height >= self.hmin) & (height <= self.hmax) & (pts[:, 0] > 0)
        a = np.abs(off)
        in_corr = h_ok & (a <= self.half_width)
        in_buf = h_ok & (a > self.half_width) & (a <= self.half_width + self.buffer)
        return in_corr, in_buf, off

    def polygon(self, x_max: float, width: float | None = None, step: float = 1.0) -> np.ndarray:
        """BEV polygon (M, 2) of the corridor, for plotting."""
        w = self.half_width if width is None else width
        xs = np.arange(0.0, x_max + step, step)
        yc = self.track.centre_y(xs)
        left = np.stack([xs, yc + w], 1)
        right = np.stack([xs[::-1], yc[::-1] - w], 1)
        return np.vstack([left, right])

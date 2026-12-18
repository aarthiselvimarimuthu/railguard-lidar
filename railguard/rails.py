"""Rail extraction: find the two rails of the ego track and fit smooth curves y = f(x).

Idea: rails stand a little above the ballast and return strong intensity.
We track both rails forward slice by slice (handles curves), then fit a polynomial.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackModel:
    left: np.ndarray            # polynomial coeffs (np.polyval) for left rail y(x)
    right: np.ndarray           # polynomial coeffs for right rail y(x)
    x_valid: float              # rails were actually observed up to this distance
    confidence: float           # 0..1 (fraction of slices where both rails were found)
    rail_mask: np.ndarray = field(repr=False, default=None)  # points belonging to rails

    def centre_y(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        xc = np.minimum(x, self.x_valid)
        yc = 0.5 * (np.polyval(self.left, xc) + np.polyval(self.right, xc))
        # beyond the observed range, continue along the last tangent (straight)
        beyond = x > self.x_valid
        if np.any(beyond):
            d = 0.5 * (np.polyval(np.polyder(self.left), self.x_valid) + np.polyval(np.polyder(self.right), self.x_valid))
            yc = np.where(beyond, yc + d * (x - self.x_valid), yc)
        return yc

    def lateral_offset(self, xy: np.ndarray) -> np.ndarray:
        """Signed lateral distance of points from the track centre line."""
        return xy[:, 1] - self.centre_y(xy[:, 0])


def _robust_polyfit(x, y, deg, iters=3, thresh=0.12):
    keep = np.ones(len(x), bool)
    coef = np.polyfit(x, y, min(deg, max(len(x) - 1, 0)))
    for _ in range(iters):
        res = np.abs(np.polyval(coef, x) - y)
        new_keep = res < max(thresh, 2.5 * np.median(res[keep]) if keep.any() else thresh)
        if new_keep.sum() < deg + 2:
            break
        keep = new_keep
        coef = np.polyfit(x[keep], y[keep], deg)
    out = np.zeros(deg + 1)
    out[deg + 1 - len(coef):] = coef
    return out, keep


def extract_rails(pts: np.ndarray, height: np.ndarray, cfg: dict) -> TrackModel:
    sep = float(cfg["gauge_m"]) + float(cfg["rail_head_width_m"])
    hmin, hmax = float(cfg["rail_height_min"]), float(cfg["rail_height_max"])
    x_bin, x_max = float(cfg["x_bin"]), float(cfg["x_max"])
    win0 = float(cfg["search_window"])
    min_pts = int(cfg["min_points_per_bin"])
    deg = int(cfg["poly_degree"])

    inten = pts[:, 3]
    thr = cfg.get("rail_intensity_min")
    sel_h = (height > hmin) & (height < hmax) & (pts[:, 0] > 0) & (pts[:, 0] < x_max) & (np.abs(pts[:, 1]) < 12)
    if thr is None:
        thr = np.percentile(inten[sel_h], float(cfg["rail_intensity_percentile"])) if sel_h.any() else 0.0
    cand = sel_h & (inten >= thr)
    cidx = np.flatnonzero(cand)
    cx, cy = pts[cidx, 0], pts[cidx, 1]

    pred = {"L": sep / 2, "R": -sep / 2}
    slope = 0.0
    found = {"L": [], "R": []}
    hits, total, x_last = 0, 0, 0.0
    misses = 0
    for xs in np.arange(0.0, x_max, x_bin):
        in_bin = (cx >= xs) & (cx < xs + x_bin)
        if not in_bin.any():
            misses += 1
            if misses > 8:
                break
            pred = {k: v + slope * x_bin for k, v in pred.items()}
            continue
        total += 1
        win = win0 * (1 + xs / 60.0)  # widen window with range (sparser + noisier)
        got = {}
        for side in ("L", "R"):
            m = in_bin & (np.abs(cy - pred[side]) < win)
            if m.sum() >= min_pts:
                got[side] = np.median(cy[m])
                found[side].append(cidx[m])
        if len(got) == 2 and abs(abs(got["L"] - got["R"]) - sep) < 0.25:
            hits += 1
            x_last = xs + x_bin
            misses = 0
            centre_new = 0.5 * (got["L"] + got["R"])
            centre_old = 0.5 * (pred["L"] + pred["R"])
            slope = 0.7 * slope + 0.3 * (centre_new - centre_old) / x_bin + 0.0
            pred = {"L": got["L"] + slope * x_bin, "R": got["R"] + slope * x_bin}
        elif len(got) == 1:
            side = next(iter(got))
            other = "R" if side == "L" else "L"
            sign = -1 if side == "L" else 1
            pred[side] = got[side] + slope * x_bin
            pred[other] = got[side] + sign * sep + slope * x_bin
            x_last = xs + x_bin
            misses = 0
        else:
            misses += 1
            if misses > 8:
                break
            pred = {k: v + slope * x_bin for k, v in pred.items()}

    rail_mask = np.zeros(len(pts), bool)
    coefs = {}
    for side, sign in (("L", 1), ("R", -1)):
        if found[side]:
            idx = np.unique(np.concatenate(found[side]))
            coef, keep = _robust_polyfit(pts[idx, 0], pts[idx, 1], deg)
            rail_mask[idx[keep]] = True
            coefs[side] = coef
    if "L" in coefs and "R" not in coefs:
        coefs["R"] = coefs["L"].copy(); coefs["R"][-1] -= sep
    if "R" in coefs and "L" not in coefs:
        coefs["L"] = coefs["R"].copy(); coefs["L"][-1] += sep
    if not coefs:  # nothing found: assume straight track centred on the sensor
        coefs = {"L": np.r_[np.zeros(deg), sep / 2], "R": np.r_[np.zeros(deg), -sep / 2]}
        x_last = 0.0

    conf = hits / max(total, 1)
    return TrackModel(left=coefs["L"], right=coefs["R"], x_valid=max(x_last, 1.0),
                      confidence=float(conf), rail_mask=rail_mask)

"""Local ground estimation and ground / non-ground split.

Default: a fast BEV-grid method (numpy + scipy only).
Optional: Patchwork++ (pip install pypatchworkpp) for robust results on real scans.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class GroundModel:
    """Piece-wise planar ground: one plane z = a + b*(x-xc) + c*(y-yc) per BEV cell."""
    x0: float
    y0: float
    cell: float
    planes: np.ndarray  # (nx, ny, 3) -> a, b, c   (a = ground z at cell centre)

    @property
    def height_grid(self):
        return self.planes[..., 0]

    def _cells(self, xy):
        ix = np.clip(((xy[:, 0] - self.x0) / self.cell).astype(int), 0, self.planes.shape[0] - 1)
        iy = np.clip(((xy[:, 1] - self.y0) / self.cell).astype(int), 0, self.planes.shape[1] - 1)
        return ix, iy

    def ground_z(self, xy: np.ndarray) -> np.ndarray:
        ix, iy = self._cells(xy)
        a, b, c = self.planes[ix, iy].T
        dx = xy[:, 0] - (self.x0 + (ix + 0.5) * self.cell)
        dy = xy[:, 1] - (self.y0 + (iy + 0.5) * self.cell)
        return a + b * dx + c * dy

    def height_above_ground(self, pts: np.ndarray) -> np.ndarray:
        return pts[:, 2] - self.ground_z(pts[:, :2])


def _fit_planes(dx, dy, z, cell_id, w, ncell):
    """Weighted least-squares plane per cell, vectorised with bincount."""
    def S(v):
        return np.bincount(cell_id, weights=v * w, minlength=ncell)
    n, sx, sy, sz = S(np.ones_like(z)), S(dx), S(dy), S(z)
    sxx, sxy, syy, sxz, syz = S(dx * dx), S(dx * dy), S(dy * dy), S(dx * z), S(dy * z)
    A = np.stack([np.stack([n, sx, sy], -1), np.stack([sx, sxx, sxy], -1), np.stack([sy, sxy, syy], -1)], -2)
    rhs = np.stack([sz, sxz, syz], -1)
    lam = 0.02 * n + 1e-3  # mild ridge on slopes (relative to the data weight)
    A = A + np.eye(3)[None] * np.stack([np.full_like(n, 1e-3), lam, lam], -1)[:, None, :]
    sol = np.linalg.solve(A, rhs[..., None])[..., 0]
    # limit slopes to physically plausible values (|slope| < 1, i.e. 45 deg)
    sol[:, 1:] = np.clip(sol[:, 1:], -1.0, 1.0)
    cnt = np.bincount(cell_id, weights=(w > 0).astype(float), minlength=ncell)
    few = cnt < 4  # not enough support for a reliable slope -> constant height
    sol[few, 1:] = 0.0
    sol[few, 0] = np.where(n[few] > 0, sz[few] / np.maximum(n[few], 1e-9), np.nan)
    return sol, n


def estimate_ground(pts: np.ndarray, cfg: dict) -> GroundModel:
    cell = float(cfg.get("cell_size", 1.0))
    max_jump = float(cfg.get("max_ground_jump", 0.3))

    x0, y0 = pts[:, 0].min() - 1e-3, pts[:, 1].min() - 1e-3
    ix = ((pts[:, 0] - x0) / cell).astype(int)
    iy = ((pts[:, 1] - y0) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    cid = ix * ny + iy
    ncell = nx * ny
    dx = pts[:, 0] - (x0 + (ix + 0.5) * cell)
    dy = pts[:, 1] - (y0 + (iy + 0.5) * cell)
    z = pts[:, 2].astype(np.float64)

    # 1) lowest point in every sub-cell (cell/4) -> candidate ground samples
    sub = cell / 4.0
    sx_ = ((pts[:, 0] - x0) / sub).astype(int)
    sy_ = ((pts[:, 1] - y0) / sub).astype(int)
    sid = sx_ * (ny * 4 + 4) + sy_
    order = np.lexsort((z, sid))
    _, first = np.unique(sid[order], return_index=True)
    seeds = order[first]                      # index of the lowest point per sub-cell
    s_cid, s_dx, s_dy, s_z = cid[seeds], dx[seeds], dy[seeds], z[seeds]

    # 2) least-squares plane per cell through the sub-cell minima, with outlier rejection
    w = np.ones(len(seeds))
    planes = np.full((ncell, 3), np.nan)
    for _ in range(3):
        sol, _ = _fit_planes(s_dx, s_dy, s_z, s_cid, w, ncell)
        ok = np.isfinite(sol[:, 0])
        planes[ok] = sol[ok]
        res = s_z - (planes[s_cid, 0] + planes[s_cid, 1] * s_dx + planes[s_cid, 2] * s_dy)
        # minima far above the plane = sub-cell fully covered by an object (cow, car)
        w = ((res < 0.15) & (res > -0.5)).astype(float)

    # 3) refine using all points close to the plane (removes the "minimum" bias)
    gz = planes[cid, 0] + planes[cid, 1] * dx + planes[cid, 2] * dy
    res = z - gz
    band = (res > -0.1) & (res < 0.08)
    sol, _ = _fit_planes(dx, dy, z, cid, band.astype(float), ncell)
    ok = np.isfinite(sol[:, 0])
    planes[ok] = sol[ok]

    grid = planes.reshape(nx, ny, 3)
    a = grid[..., 0]
    invalid = ~np.isfinite(a)
    if invalid.all():
        grid[..., 0] = np.median(z)
        grid[..., 1:] = 0
    elif invalid.any():
        idx = ndimage.distance_transform_edt(invalid, return_distances=False, return_indices=True)
        grid = grid[idx[0], idx[1]]
        grid[invalid, 1:] = 0.0

    # cells fully covered by an object (car roof, cow back) look "too high": clamp them
    med = ndimage.median_filter(grid[..., 0], size=7, mode="nearest")
    high = grid[..., 0] > med + max_jump
    grid[high, 0] = med[high]
    grid[high, 1:] = 0.0
    return GroundModel(x0=x0, y0=y0, cell=cell, planes=grid)


def split_ground(pts: np.ndarray, cfg: dict):
    """Returns (ground_mask, height_above_ground, ground_model)."""
    if cfg.get("use_patchworkpp", False):
        try:
            return _split_patchworkpp(pts, cfg)
        except ImportError:
            print("[ground] pypatchworkpp not installed - falling back to grid method")
    model = estimate_ground(pts, cfg)
    h = model.height_above_ground(pts)
    mask = h < float(cfg.get("ground_thresh", 0.12))
    return mask, h, model


def _split_patchworkpp(pts: np.ndarray, cfg: dict):
    import pypatchworkpp  # noqa: F401  (optional dependency)

    params = pypatchworkpp.Parameters()
    params.verbose = False
    pw = pypatchworkpp.patchworkpp(params)
    pw.estimateGround(pts[:, :4].astype(np.float64))
    ground_pts = pw.getGround()
    # build ground model from Patchwork++ ground points, then compute heights for all points
    model = estimate_ground(np.asarray(ground_pts, dtype=np.float32), {**cfg, "ground_percentile": 50})
    h = model.height_above_ground(pts)
    mask = h < float(cfg.get("ground_thresh", 0.12))
    return mask, h, model

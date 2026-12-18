"""Data augmentation for Indian conditions.

* make_cow / make_person / ...  : procedural object point clouds (replace with real scans if you have them)
* paste_object                  : copy-paste an object into a scan on/near the track (for training data)
* simulate_fog                  : simplified LiDAR fog model (attenuation + near-range backscatter)
"""
from __future__ import annotations

import numpy as np


def _range_density(n_at_10m: int, dist: float) -> int:
    """Approximate LiDAR point count for an object: falls off ~1/r^2."""
    return max(int(n_at_10m * (10.0 / max(dist, 1.0)) ** 2), 4)


def _ellipsoid(rng, n, c, r):
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return c + u * r


def _cylinder(rng, n, c, radius, h):
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(0, h, n)
    return np.stack([c[0] + radius * np.cos(th), c[1] + radius * np.sin(th), c[2] + z], 1)


def make_cow(rng, dist=20.0, yaw=0.0, scale=1.0):
    """Cow / buffalo-like shape in local frame (origin at feet centre, z up). Returns (N,4)."""
    n = _range_density(1500, dist)
    L, W = 1.9 * scale, 0.65 * scale
    leg_h = 0.75 * scale
    parts = [
        _ellipsoid(rng, int(n * 0.55), np.array([0, 0, leg_h + 0.35 * scale]), np.array([L / 2, W / 2, 0.35 * scale])),
        _ellipsoid(rng, int(n * 0.12), np.array([L / 2 + 0.25 * scale, 0, leg_h + 0.45 * scale]), np.array([0.25, 0.18, 0.2]) * scale),
    ]
    for lx in (-L / 2 + 0.25, L / 2 - 0.25):
        for ly in (-W / 4, W / 4):
            parts.append(_cylinder(rng, int(n * 0.08), np.array([lx * scale, ly * scale, 0]), 0.06 * scale, leg_h))
    p = np.vstack(parts)
    return _finish(p, yaw, rng, (0.15, 0.4))


def make_person(rng, dist=20.0, yaw=0.0):
    n = _range_density(900, dist)
    body = _cylinder(rng, int(n * 0.8), np.zeros(3), 0.2, 1.45)
    head = _ellipsoid(rng, int(n * 0.2), np.array([0, 0, 1.6]), np.array([0.11, 0.11, 0.13]))
    return _finish(np.vstack([body, head]), yaw, rng, (0.2, 0.5))


def make_box(rng, dist, size, yaw=0.0, inten=(0.2, 0.6)):
    """Hollow box surface: cars, tractors, debris blocks."""
    n = _range_density(int(600 * size[0] * size[2]), dist)
    p = rng.uniform(-0.5, 0.5, (n, 3)) * size
    face = rng.integers(0, 3, n)
    p[np.arange(n), face] = np.sign(rng.uniform(-1, 1, n)) * size[face] / 2
    p[:, 2] += size[2] / 2
    return _finish(p, yaw, rng, inten)


def make_boulder(rng, dist, radius=0.4):
    n = _range_density(800, dist)
    p = _ellipsoid(rng, n, np.array([0, 0, radius * 0.8]), np.array([radius * 1.2, radius, radius * 0.8]))
    return _finish(p, 0.0, rng, (0.1, 0.3))


def make_pole(rng, dist, h=7.0):
    n = _range_density(700, dist)
    return _finish(_cylinder(rng, n, np.zeros(3), 0.15, h), 0.0, rng, (0.3, 0.6))


def _finish(p, yaw, rng, inten):
    c, s = np.cos(yaw), np.sin(yaw)
    p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    i = rng.uniform(*inten, (len(p), 1))
    return np.hstack([p, i]).astype(np.float32)


def place(obj: np.ndarray, x: float, y: float, ground_z: float) -> np.ndarray:
    o = obj.copy()
    o[:, 0] += x
    o[:, 1] += y
    o[:, 2] += ground_z
    return o


def box_of(obj_placed: np.ndarray) -> np.ndarray:
    """Axis-aligned-in-yaw box estimate [x,y,z,dx,dy,dz,yaw] for a placed object (for labels)."""
    from .detector import _fit_box
    return _fit_box(obj_placed)


def paste_object(points: np.ndarray, obj_local: np.ndarray, x: float, y: float, ground_z: float):
    """Insert an object into a scan; removes existing points inside its footprint (occlusion-lite)."""
    from .detector import points_in_box
    o = place(obj_local, x, y, ground_z)
    b = box_of(o)
    keep = ~points_in_box(points, b, margin=0.05)
    # also remove points "behind" the object in the same azimuth window (simple shadow)
    az_pts = np.arctan2(points[:, 1], points[:, 0])
    az_o = np.arctan2(o[:, 1], o[:, 0])
    r_pts = np.linalg.norm(points[:, :2], axis=1)
    r_o = np.linalg.norm(o[:, :2], axis=1).min()
    shadow = (az_pts > az_o.min()) & (az_pts < az_o.max()) & (r_pts > r_o + b[3]) & \
             (points[:, 2] < o[:, 2].max()) & (points[:, 2] > o[:, 2].min() + 0.2)
    return np.vstack([points[keep & ~shadow], o]), b


def simulate_fog(points: np.ndarray, visibility_m: float, rng=None, noise_floor: float = 0.02,
                 backscatter_per_m: float = 4.0) -> np.ndarray:
    """Simplified fog: two-way attenuation exp(-2*alpha*r) on intensity + random dropout,
    plus false 'backscatter' returns close to the sensor.

    alpha from Koschmieder's law: alpha ~= 3.0 / visibility.
    For a physically accurate model see Hahner et al., "Fog Simulation on Real LiDAR Point Clouds", ICCV 2021.
    """
    rng = rng or np.random.default_rng()
    if visibility_m is None or visibility_m <= 0 or visibility_m >= 2000:
        return points
    alpha = 3.0 / visibility_m * 0.35  # 905 nm LiDAR penetrates fog better than the eye -> softened
    r = np.linalg.norm(points[:, :3], axis=1)
    att = np.exp(-2 * alpha * r)
    inten = points[:, 3] * att
    p_keep = np.clip(att * 1.2, 0, 1)
    keep = (inten > noise_floor * rng.uniform(0.5, 1.5, len(points))) & (rng.uniform(size=len(points)) < p_keep)
    out = points[keep].copy()
    out[:, 3] = inten[keep]
    # backscatter clutter: more fog -> more clutter points near the sensor
    n_bs = int(backscatter_per_m * 1000 / visibility_m * 10)
    if n_bs > 0:
        rr = rng.exponential(scale=min(visibility_m / 6, 12), size=n_bs) + 1.0
        az = rng.uniform(-np.pi / 3, np.pi / 3, n_bs)
        el = rng.uniform(-0.25, 0.1, n_bs)
        bs = np.stack([rr * np.cos(az) * np.cos(el), rr * np.sin(az) * np.cos(el), rr * np.sin(el),
                       rng.uniform(0, 0.08, n_bs)], 1).astype(np.float32)
        out = np.vstack([out, bs])
    return out

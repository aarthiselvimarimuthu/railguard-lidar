"""Point cloud I/O: .pcd (ascii / binary / binary_compressed), .bin (KITTI style), .npy, .npz."""
from __future__ import annotations

import os
import struct

import numpy as np
import yaml

_PCD_TYPES = {
    ("F", 4): np.float32, ("F", 8): np.float64,
    ("I", 1): np.int8, ("I", 2): np.int16, ("I", 4): np.int32, ("I", 8): np.int64,
    ("U", 1): np.uint8, ("U", 2): np.uint16, ("U", 4): np.uint32, ("U", 8): np.uint64,
}


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _lzf_decompress(data: bytes, expected: int) -> bytes:
    """Pure-python LZF decompression (used by PCD binary_compressed)."""
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        ctrl = data[i]
        i += 1
        if ctrl < 32:  # literal run
            length = ctrl + 1
            out += data[i:i + length]
            i += length
        else:  # back reference
            length = ctrl >> 5
            ref = len(out) - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += data[i]
                i += 1
            ref -= data[i]
            i += 1
            length += 2
            for _ in range(length):
                out.append(out[ref])
                ref += 1
    if len(out) != expected:
        raise ValueError(f"LZF size mismatch {len(out)} != {expected}")
    return bytes(out)


def read_pcd(path: str) -> dict:
    """Read a PCD file. Returns dict field_name -> 1D numpy array."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            key, *vals = line.split()
            header[key.upper()] = vals
            if key.upper() == "DATA":
                break
        body = f.read()

    fields = header["FIELDS"]
    sizes = [int(s) for s in header["SIZE"]]
    types = header["TYPE"]
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    npts = int(header["POINTS"][0])
    mode = header["DATA"][0].lower()

    dtype = []
    for name, sz, tp, cnt in zip(fields, sizes, types, counts):
        base = _PCD_TYPES[(tp, sz)]
        dtype.append((name, base) if cnt == 1 else (name, base, (cnt,)))
    dtype = np.dtype(dtype)

    if mode == "ascii":
        rows = np.loadtxt(body.decode("ascii").splitlines(), dtype=np.float64, ndmin=2)
        out, col = {}, 0
        for name, cnt in zip(fields, counts):
            out[name] = rows[:, col] if cnt == 1 else rows[:, col:col + cnt]
            col += cnt
        return out
    if mode == "binary":
        arr = np.frombuffer(body[: npts * dtype.itemsize], dtype=dtype)
        return {n: np.asarray(arr[n]) for n in fields}
    if mode == "binary_compressed":
        comp, uncomp = struct.unpack("II", body[:8])
        raw = _lzf_decompress(body[8:8 + comp], uncomp)
        out, off = {}, 0  # column-major storage
        for name, sz, tp, cnt in zip(fields, sizes, types, counts):
            nbytes = sz * cnt * npts
            col = np.frombuffer(raw[off:off + nbytes], dtype=_PCD_TYPES[(tp, sz)])
            out[name] = col if cnt == 1 else col.reshape(npts, cnt)
            off += nbytes
        return out
    raise ValueError(f"Unsupported PCD DATA mode: {mode}")


def normalize_intensity(intensity: np.ndarray) -> np.ndarray:
    """Map raw intensity to [0, 1] robustly (sensor-independent)."""
    intensity = intensity.astype(np.float32)
    if intensity.size == 0:
        return intensity
    hi = np.percentile(intensity, 99.5)
    if hi <= 1.0 + 1e-6 and intensity.min() >= 0:
        return np.clip(intensity, 0, 1)
    return np.clip(intensity / max(hi, 1e-6), 0, 1)


def load_points(path: str) -> np.ndarray:
    """Load a scan as (N, 4) float32 array: x, y, z, intensity in [0, 1]."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pcd":
        d = read_pcd(path)
        inten = None
        for key in ("intensity", "i", "reflectivity", "reflectance"):
            if key in d:
                inten = d[key]
                break
        if inten is None:
            inten = np.zeros_like(d["x"])
        pts = np.stack([d["x"], d["y"], d["z"], normalize_intensity(np.asarray(inten))], axis=1)
    elif ext == ".bin":
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    elif ext == ".npy":
        pts = np.load(path)
    elif ext == ".npz":
        pts = np.load(path)["points"]
    else:
        raise ValueError(f"Unsupported point cloud format: {ext}")
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[1] == 3:
        pts = np.hstack([pts, np.zeros((len(pts), 1), np.float32)])
    pts = pts[:, :4]
    pts = pts[np.isfinite(pts).all(axis=1)]
    return pts

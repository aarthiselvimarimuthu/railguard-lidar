"""Obstacle detectors.

* ClusterDetector     - DBSCAN on non-ground points near the track + size-based class guess.
                        No GPU / training needed; good baseline and fallback.
* PointPillarsDetector - learned 3D detector via OpenPCDet (train with tools/train_pointpillars.sh).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASS_NAMES = ["Person", "Animal", "RoadVehicle"]


@dataclass
class Detection:
    box: np.ndarray          # [x, y, z, dx, dy, dz, yaw]  (z = box centre)
    label: str
    score: float
    point_idx: np.ndarray = field(default=None, repr=False)  # indices into the scan (if known)

    @property
    def corners_bev(self) -> np.ndarray:
        x, y, _, dx, dy, _, yaw = self.box
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]]) / 2
        return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def points_in_box(pts: np.ndarray, box: np.ndarray, margin: float = 0.0) -> np.ndarray:
    x, y, z, dx, dy, dz, yaw = box
    c, s = np.cos(-yaw), np.sin(-yaw)
    lx = (pts[:, 0] - x) * c - (pts[:, 1] - y) * s
    ly = (pts[:, 0] - x) * s + (pts[:, 1] - y) * c
    lz = pts[:, 2] - z
    return (np.abs(lx) <= dx / 2 + margin) & (np.abs(ly) <= dy / 2 + margin) & (np.abs(lz) <= dz / 2 + margin)


def _fit_box(p: np.ndarray):
    xy = p[:, :2]
    mu = xy.mean(0)
    if len(p) >= 3:
        cov = np.cov((xy - mu).T)
        w, v = np.linalg.eigh(cov)
        yaw = float(np.arctan2(v[1, -1], v[0, -1]))
    else:
        yaw = 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    loc = (xy - mu) @ np.array([[c, -s], [s, c]])
    lo, hi = loc.min(0), loc.max(0)
    ctr_loc = (lo + hi) / 2
    ctr = mu + ctr_loc @ np.array([[c, s], [-s, c]])
    dx, dy = np.maximum(hi - lo, 0.1)
    if dy > dx:  # keep dx as the long side
        dx, dy, yaw = dy, dx, yaw + np.pi / 2
    zmin, zmax = p[:, 2].min(), p[:, 2].max()
    return np.array([ctr[0], ctr[1], (zmin + zmax) / 2, dx, dy, max(zmax - zmin, 0.1), yaw])


def guess_class(box: np.ndarray, height_top: float) -> tuple[str, float]:
    """Very rough size heuristic. The learned detector replaces this."""
    _, _, _, length, width, _, _ = box
    if height_top > 3.0 and length < 1.0:
        return "Infrastructure", 0.6          # poles, signal posts
    if length > 3.0 and height_top > 1.0:
        return "RoadVehicle", 0.5
    if length < 1.1 and width < 1.1 and 1.0 < height_top < 2.2:
        return "Person", 0.5
    if 1.0 <= length <= 3.0 and 0.9 < height_top < 2.0:
        return "Animal", 0.5                  # cattle / buffalo / dog-size and up
    return "Unknown", 0.4                     # debris, boulders, fallen trees...


class ClusterDetector:
    def _merge_close(self, groups, pts):
        """Merge clusters that are split because far objects are sparse (e.g. a car at 100 m)."""
        from scipy.spatial import cKDTree
        if len(groups) < 2:
            return groups
        parent = list(range(len(groups)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        cents = np.array([pts[g, :2].mean(0) for g in groups])
        trees = [cKDTree(pts[g, :3]) for g in groups]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if np.linalg.norm(cents[i] - cents[j]) > 6.0:
                    continue
                gap = self.eps * (1 + cents[i, 0] / 40.0)
                d, _ = trees[j].query(pts[groups[i], :3], k=1, distance_upper_bound=gap)
                if np.isfinite(d).any():
                    parent[find(i)] = find(j)
        merged = {}
        for i, g in enumerate(groups):
            merged.setdefault(find(i), []).append(g)
        return [np.concatenate(v) for v in merged.values()]

    @staticmethod
    def _looks_like_terrain(box, h, top):
        """Reject long, low strips (embankment edges, ballast shoulders) and tiny low blobs."""
        length, width = box[3], box[4]
        if top < 0.6 and length > 3.0 and length > 3 * width:
            return True
        if top < 0.45 and len(h) < 12:
            return True
        return False

    def __init__(self, cfg: dict):
        self.eps = float(cfg.get("eps", 0.7))
        self.min_samples = int(cfg.get("min_samples", 6))
        self.max_lat = float(cfg.get("max_lateral_m", 9.0))

    def detect(self, pts, height, ground_mask, track, min_height=0.25, exclude_mask=None, ground_model=None):
        from sklearn.cluster import DBSCAN

        off = np.abs(track.lateral_offset(pts[:, :2]))
        sel = (~ground_mask) & (height > min_height) & (off < self.max_lat) & (pts[:, 0] > 0)
        if exclude_mask is not None:
            sel &= ~exclude_mask
        idx = np.flatnonzero(sel)
        dets: list[Detection] = []
        if len(idx) < self.min_samples:
            return dets
        # range-adaptive clustering: compress x a little far away where points get sparse
        feat = pts[idx, :3].copy()
        feat[:, 2] *= 0.5
        labels = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit_predict(
            feat / (1 + pts[idx, 0:1] / 150.0))
        groups = self._merge_close([idx[labels == lab] for lab in np.unique(labels) if lab >= 0], pts)
        for m in groups:
            box = _fit_box(pts[m])
            top = float(height[m].max())
            if self._looks_like_terrain(box, height[m], top):
                continue
            name, score = guess_class(box, top)
            dets.append(Detection(box=box, label=name, score=score, point_idx=m))
        return dets


class PointPillarsDetector:
    """Thin wrapper around an OpenPCDet PointPillars model (needs torch + CUDA + OpenPCDet)."""

    def __init__(self, cfg: dict):
        import torch
        from pcdet.config import cfg as pcd_cfg, cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network, load_data_to_gpu
        from pcdet.utils import common_utils

        cfg_from_yaml_file(_resolve_base_config(cfg["cfg_file"]), pcd_cfg)
        logger = common_utils.create_logger()

        class _OneScan(DatasetTemplate):
            def __init__(self):
                super().__init__(dataset_cfg=pcd_cfg.DATA_CONFIG, class_names=pcd_cfg.CLASS_NAMES,
                                 training=False, root_path=None, logger=logger)

            def __len__(self):
                return 1

        self.torch = torch
        self.dataset = _OneScan()
        self.class_names = pcd_cfg.CLASS_NAMES
        self.load_to_gpu = load_data_to_gpu
        self.model = build_network(model_cfg=pcd_cfg.MODEL, num_class=len(self.class_names), dataset=self.dataset)
        self.model.load_params_from_file(filename=cfg["ckpt"], logger=logger, to_cpu=True)
        self.model.cuda().eval()
        self.score_thresh = float(cfg.get("score_thresh", 0.35))

    def detect(self, pts, height, ground_mask, track, min_height=0.25, exclude_mask=None, ground_model=None):
        p = pts.copy()
        p[:, 2] = height  # training data was ground-normalised (see tools/convert_osdar23.py)
        data = self.dataset.prepare_data({"points": p.astype(np.float32), "frame_id": 0})
        batch = self.dataset.collate_batch([data])
        self.load_to_gpu(batch)
        with self.torch.no_grad():
            pred, _ = self.model.forward(batch)
        pred = pred[0]
        boxes = pred["pred_boxes"].cpu().numpy()
        scores = pred["pred_scores"].cpu().numpy()
        labels = pred["pred_labels"].cpu().numpy()
        dets = []
        for b, s, l in zip(boxes, scores, labels):
            if s < self.score_thresh:
                continue
            b = b.copy()
            # convert box z back from "height above ground" to sensor z
            if ground_model is not None:
                b[2] += float(ground_model.ground_z(b[None, :2])[0])
            m = np.flatnonzero(points_in_box(pts, b, margin=0.1))
            dets.append(Detection(box=b, label=self.class_names[int(l) - 1], score=float(s), point_idx=m))
        return dets


def _resolve_base_config(cfg_file: str) -> str:
    """OpenPCDet resolves _BASE_CONFIG_ relative to the working dir (OpenPCDet/tools).
    When running from this repo, point it at the dataset yaml next to the model yaml instead."""
    import os
    import tempfile

    import yaml
    with open(cfg_file) as f:
        y = yaml.safe_load(f)
    base = y.get("DATA_CONFIG", {}).get("_BASE_CONFIG_")
    if not base or os.path.exists(base):
        return cfg_file
    local = os.path.join(os.path.dirname(os.path.abspath(cfg_file)), os.path.basename(base))
    if not os.path.exists(local):
        return cfg_file
    y["DATA_CONFIG"]["_BASE_CONFIG_"] = local
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(y, tmp)
    tmp.close()
    return tmp.name


def build_detector(cfg: dict):
    if cfg.get("type", "cluster") == "pointpillars":
        return PointPillarsDetector(cfg["pointpillars"])
    return ClusterDetector(cfg.get("cluster", {}))

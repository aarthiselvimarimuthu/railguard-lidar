"""Add Indian-condition training samples: paste cattle (and optionally people) onto the ego track.

OSDaR23 was recorded in Germany and has very few animals on the track. This script takes the
converted training frames, finds the track with RailGuard's rail extraction, and pastes
cow / buffalo point clouds on or beside the rails, writing new frames + labels.

    python tools/augment_cattle.py --data data/railguard_pcdet --per-frame 2 --copies 1
    python tools/augment_cattle.py --data data/railguard_pcdet --cow-scans my_cow_scans/   # real scans (.npy)

Real scans are much better than the procedural model: scan a cow with an iPhone/iPad LiDAR app
(export .ply/.pcd -> .npy with x,y,z,intensity, feet at z=0, centred at x=y=0).
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from railguard import augment as A  # noqa: E402
from railguard.io_utils import load_config  # noqa: E402
from railguard.rails import extract_rails  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/railguard_pcdet")
    ap.add_argument("--config", default="configs/railguard.yaml")
    ap.add_argument("--per-frame", type=int, default=2, help="animals pasted per new frame")
    ap.add_argument("--copies", type=int, default=1, help="augmented copies per original frame")
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of train frames to augment")
    ap.add_argument("--cow-scans", default=None, help="folder with real cow/buffalo scans (.npy)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed)
    scans = [np.load(p).astype(np.float32) for p in sorted(glob.glob(os.path.join(args.cow_scans or "", "*.npy")))]
    split = os.path.join(args.data, "ImageSets", "train.txt")
    ids = [l.strip() for l in open(split) if l.strip() and "__aug" not in l]
    chosen = [i for i in ids if rng.uniform() < args.frac]
    new_ids = []
    for fid in chosen:
        pts = np.load(os.path.join(args.data, "points", fid + ".npy"))
        labels = open(os.path.join(args.data, "labels", fid + ".txt")).read().strip().splitlines()
        # points are ground-normalised -> z is already height above ground
        track = extract_rails(pts, pts[:, 2], cfg["track"])
        for c in range(args.copies):
            p = pts.copy()
            lab = list(labels)
            for _ in range(args.per_frame):
                x = float(rng.uniform(12, min(95, max(track.x_valid, 30))))
                lat = float(rng.choice([rng.uniform(-1.2, 1.2), rng.uniform(2.3, 4.0) * rng.choice([-1, 1])],
                                       p=[0.7, 0.3]))
                y = float(track.centre_y(np.array([x]))[0] + lat)
                yaw = float(rng.uniform(-np.pi, np.pi))
                if scans:
                    obj = scans[rng.integers(len(scans))]
                    cth, sth = np.cos(yaw), np.sin(yaw)
                    obj = obj.copy()
                    obj[:, :2] = obj[:, :2] @ np.array([[cth, sth], [-sth, cth]])
                    # thin out to match range
                    keep = rng.uniform(size=len(obj)) < min(1.0, (10.0 / x) ** 2 * 3)
                    obj = obj[keep] if keep.sum() > 10 else obj[:10]
                else:
                    obj = A.make_cow(rng, dist=x, yaw=yaw, scale=float(rng.uniform(0.8, 1.15)))
                p, box = A.paste_object(p, obj, x, y, ground_z=0.0)
                lab.append(" ".join(f"{v:.4f}" for v in box) + " Animal")
            nid = f"{fid}__aug{c}"
            np.save(os.path.join(args.data, "points", nid + ".npy"), p.astype(np.float32))
            with open(os.path.join(args.data, "labels", nid + ".txt"), "w") as f:
                f.write("\n".join(lab) + "\n")
            new_ids.append(nid)
    with open(split, "a") as f:
        f.write("\n".join(new_ids) + ("\n" if new_ids else ""))
    print(f"added {len(new_ids)} augmented frames ({len(new_ids) * args.per_frame} animals) to train split")
    print("next: python tools/create_openpcdet_infos.py --data", args.data)


if __name__ == "__main__":
    main()

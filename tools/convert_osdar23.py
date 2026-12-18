"""Convert OSDaR23 (OpenLABEL json + lidar .pcd) to the OpenPCDet "custom" dataset format.

Output layout (what OpenPCDet's CustomDataset expects):
    <out>/points/<frame_id>.npy        (N, 4) float32  x, y, z, intensity
    <out>/labels/<frame_id>.txt        x y z dx dy dz heading class_name
    <out>/ImageSets/train.txt | val.txt

By default points are *ground-normalised*: z becomes "height above local ground"
(the same transform RailGuard applies at inference time). This removes differences in
sensor mounting height and track gradient, which helps with a small dataset.

Usage:
    python tools/convert_osdar23.py --src /data/OSDaR23 --out data/railguard_pcdet
    python tools/convert_osdar23.py --src /data/OSDaR23 --out data/railguard_pcdet --inspect 5

!! Check the result: run with --inspect N to save BEV images of N frames with boxes, and confirm
   that x points forward along the track and boxes sit on the objects. If the OSDaR23 release you
   downloaded uses a different file layout, adapt find_sequences() / frame_lidar_file().
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from railguard.detector import points_in_box  # noqa: E402
from railguard.ground import estimate_ground  # noqa: E402
from railguard.io_utils import load_points  # noqa: E402

# OSDaR23 object types -> RailGuard training classes (edit freely)
CLASS_MAP = {
    "person": "Person", "crowd": "Person", "wheelchair": "Person",
    "animal": "Animal", "group_of_animals": "Animal",
    "road_vehicle": "RoadVehicle", "bicycle": "RoadVehicle", "group_of_bicycles": "RoadVehicle",
    "motorcycle": "RoadVehicle",
}
PC_RANGE = [0.0, -25.6, -1.0, 102.4, 25.6, 5.0]  # must match configs/openpcdet/*.yaml


def find_sequences(src):
    """Each sequence = a folder that contains a *labels*.json and a lidar folder."""
    seqs = []
    for js in sorted(glob.glob(os.path.join(src, "**", "*label*.json"), recursive=True)):
        d = os.path.dirname(js)
        if os.path.isdir(os.path.join(d, "lidar")):
            seqs.append((d, js))
    return seqs


def frame_lidar_file(seq_dir, frame_key, frame):
    # 1) OpenLABEL frame_properties -> streams -> lidar -> uri
    try:
        streams = frame.get("frame_properties", {}).get("streams", {})
        for name, st in streams.items():
            if "lidar" in name.lower() and "uri" in st:
                p = os.path.join(seq_dir, st["uri"]) if not os.path.isabs(st["uri"]) else st["uri"]
                if os.path.exists(p):
                    return p
                p2 = os.path.join(seq_dir, "lidar", os.path.basename(st["uri"]))
                if os.path.exists(p2):
                    return p2
    except AttributeError:
        pass
    # 2) fall back: lidar/<frame number zero-padded>_*.pcd
    idx = int(frame_key)
    for pat in (f"{idx:03d}_*.pcd", f"{idx:04d}_*.pcd", f"{idx}_*.pcd", f"*{idx:06d}*.pcd"):
        hits = sorted(glob.glob(os.path.join(seq_dir, "lidar", pat)))
        if hits:
            return hits[0]
    return None


def quat_to_yaw(qx, qy, qz, qw):
    return float(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))


def parse_cuboid(val):
    val = [float(v) for v in val]
    if len(val) == 10:   # x y z qx qy qz qw sx sy sz
        x, y, z, qx, qy, qz, qw, sx, sy, sz = val
        yaw = quat_to_yaw(qx, qy, qz, qw)
    elif len(val) == 9:  # x y z rx ry rz sx sy sz
        x, y, z, _, _, yaw, sx, sy, sz = val
    else:
        return None
    return np.array([x, y, z, sx, sy, sz, yaw], dtype=np.float64)


def iter_frames(label_json):
    with open(label_json, "r", encoding="utf-8") as f:
        ol = json.load(f)["openlabel"]
    objects = ol.get("objects", {})
    for fk, fr in sorted(ol.get("frames", {}).items(), key=lambda kv: int(kv[0])):
        boxes = []
        for uid, od in fr.get("objects", {}).items():
            otype = objects.get(uid, {}).get("type", "").lower()
            cls = CLASS_MAP.get(otype)
            if cls is None:
                continue
            for cub in od.get("object_data", {}).get("cuboid", []):
                cs = cub.get("coordinate_system", "lidar")
                if cs and "lidar" not in cs.lower():
                    continue
                b = parse_cuboid(cub["val"])
                if b is not None:
                    boxes.append((b, cls))
        yield fk, fr, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="OSDaR23 root folder")
    ap.add_argument("--out", default="data/railguard_pcdet")
    ap.add_argument("--val-frac", type=float, default=0.2, help="fraction of *sequences* for validation")
    ap.add_argument("--no-ground-norm", action="store_true")
    ap.add_argument("--min-points", type=int, default=5, help="drop boxes with fewer LiDAR points")
    ap.add_argument("--inspect", type=int, default=0, help="save BEV previews of N frames and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seqs = find_sequences(args.src)
    if not seqs:
        sys.exit(f"No sequences with a *label*.json + lidar/ folder found under {args.src}")
    print(f"found {len(seqs)} sequences")
    for d in ("points", "labels", "ImageSets", "preview"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    random.Random(args.seed).shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * args.val_frac)))
    val_seqs = {s[0] for s in seqs[:n_val]}   # split by sequence -> no near-duplicate frames leak

    splits = {"train": [], "val": []}
    stats = {}
    shown = 0
    for seq_dir, js in seqs:
        seq = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(seq_dir.rstrip("/")))
        for fk, fr, boxes in iter_frames(js):
            pcd = frame_lidar_file(seq_dir, fk, fr)
            if pcd is None:
                continue
            pts = load_points(pcd)
            keep_boxes = []
            for b, cls in boxes:
                if points_in_box(pts, b).sum() >= args.min_points:
                    keep_boxes.append((b.copy(), cls))
            if not args.no_ground_norm:
                g = estimate_ground(pts, {"cell_size": 2.0})
                gz_pts = g.ground_z(pts[:, :2])
                for b, _ in keep_boxes:
                    b[2] -= float(g.ground_z(b[None, :2])[0])
                pts = pts.copy()
                pts[:, 2] -= gz_pts

            if args.inspect:
                _preview(pts, keep_boxes, os.path.join(args.out, "preview", f"{seq}__{fk}.png"))
                shown += 1
                if shown >= args.inspect:
                    print(f"saved {shown} previews to {args.out}/preview - check orientation, then run without --inspect")
                    return
                continue

            m = ((pts[:, 0] >= PC_RANGE[0]) & (pts[:, 0] < PC_RANGE[3]) &
                 (pts[:, 1] >= PC_RANGE[1]) & (pts[:, 1] < PC_RANGE[4]))
            fid = f"{seq}__{int(fk):05d}"
            np.save(os.path.join(args.out, "points", fid + ".npy"), pts[m].astype(np.float32))
            with open(os.path.join(args.out, "labels", fid + ".txt"), "w") as f:
                for b, cls in keep_boxes:
                    f.write(" ".join(f"{v:.4f}" for v in b) + f" {cls}\n")
                    stats[cls] = stats.get(cls, 0) + 1
            splits["val" if seq_dir in val_seqs else "train"].append(fid)

    for k, v in splits.items():
        with open(os.path.join(args.out, "ImageSets", f"{k}.txt"), "w") as f:
            f.write("\n".join(sorted(v)) + "\n")
    print(f"frames: train={len(splits['train'])} val={len(splits['val'])}")
    print("boxes per class:", stats)
    print("next: python tools/augment_cattle.py --data", args.out)


def _preview(pts, boxes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from railguard.detector import Detection

    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    s = np.abs(pts[:, 1]) < 40
    ax.scatter(pts[s, 0], pts[s, 1], s=0.2, c=np.clip(pts[s, 2], -1, 3), cmap="viridis")
    for b, cls in boxes:
        c = Detection(box=b, label=cls, score=1).corners_bev
        ax.add_patch(Polygon(c, fill=False, ec="r"))
        ax.text(b[0], b[1] + 1, cls, color="r", fontsize=7)
    ax.set_aspect("equal")
    ax.set_title(os.path.basename(path))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Create a tiny fake dataset in OSDaR23-like layout from synthetic scenes.

Use it to test the converter / augmentation / training plumbing before downloading the real data:
    python tools/make_fake_osdar23.py --out data/fake_osdar23 --sequences 3 --frames 10
    python tools/convert_osdar23.py --src data/fake_osdar23 --out data/fake_pcdet
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from railguard.synthetic import SCENARIOS, make_scene  # noqa: E402

TYPE = {"Animal": "animal", "Person": "person", "RoadVehicle": "road_vehicle"}


def write_pcd_ascii(path, pts):
    with open(path, "w") as f:
        f.write("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
                f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA ascii\n")
        np.savetxt(f, pts * np.array([1, 1, 1, 255.0]), fmt="%.3f")


def yaw_to_quat(yaw):
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake_osdar23")
    ap.add_argument("--sequences", type=int, default=3)
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()
    scen = [s for s in SCENARIOS if s != "clear"]
    for si in range(args.sequences):
        seq = f"{si + 1}_synthetic_{si + 1}.1"
        d = os.path.join(args.out, seq)
        os.makedirs(os.path.join(d, "lidar"), exist_ok=True)
        objects, frames = {}, {}
        for fi in range(args.frames):
            pts, gts = make_scene(scen[(si + fi) % len(scen)], seed=si * 100 + fi,
                                  curvature=0.0003 * ((si % 3) - 1), n_ground=40000)
            name = f"{fi:03d}_{1631441453 + fi}.000000000.pcd"
            write_pcd_ascii(os.path.join(d, "lidar", name), pts)
            fobj = {}
            for gi, g in enumerate(gts):
                if g["label"] not in TYPE:
                    continue
                uid = f"{si}-{fi}-{gi}"
                objects[uid] = {"name": f"{TYPE[g['label']]}_{gi}", "type": TYPE[g["label"]]}
                x, y, z, dx, dy, dz, yaw = [float(v) for v in g["box"]]
                fobj[uid] = {"object_data": {"cuboid": [{"name": "bbox", "coordinate_system": "lidar",
                                                         "val": [x, y, z, *yaw_to_quat(yaw), dx, dy, dz]}]}}
            frames[str(fi)] = {"objects": fobj,
                               "frame_properties": {"streams": {"lidar": {"uri": f"lidar/{name}"}}}}
        with open(os.path.join(d, f"{seq}_labels.json"), "w") as f:
            json.dump({"openlabel": {"metadata": {"schema_version": "1.0.0"}, "objects": objects,
                                     "frames": frames}}, f)
    print(f"fake dataset written to {args.out}")


if __name__ == "__main__":
    main()

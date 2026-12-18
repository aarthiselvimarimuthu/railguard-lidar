"""Run RailGuard on real scans: a single file or a folder of .pcd / .bin / .npy files.

    python tools/run_pipeline.py --input path/to/lidar_folder --speed 90 --out outputs/run1
    python tools/run_pipeline.py --input scan.pcd --detector pointpillars      # after training
    python tools/run_pipeline.py --input data/railguard_pcdet/points --ground-normalised

Writes one JSON (alerts) + one BEV PNG per frame and a summary CSV.
"""
import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from railguard import RailGuard, load_config, load_points  # noqa: E402
from railguard.viz import plot_bev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", default="configs/railguard.yaml")
    ap.add_argument("--detector", choices=["cluster", "pointpillars"], default=None)
    ap.add_argument("--speed", type=float, default=None, help="train speed km/h")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--every", type=int, default=1, help="process every N-th frame")
    ap.add_argument("--show3d", action="store_true", help="open3d viewer for each frame")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.detector:
        cfg["detector"]["type"] = args.detector
    rg = RailGuard(cfg)
    if args.speed:
        rg.set_speed(args.speed)

    files = [args.input] if os.path.isfile(args.input) else sorted(
        f for ext in ("pcd", "bin", "npy", "npz") for f in glob.glob(os.path.join(args.input, f"*.{ext}")))
    files = files[::args.every]
    if not files:
        sys.exit("no point cloud files found")
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for i, f in enumerate(files):
        pts = load_points(f)
        res = rg.process(pts)
        name = os.path.splitext(os.path.basename(f))[0]
        summ = res.summary()
        summ["file"] = f
        with open(os.path.join(args.out, name + ".json"), "w") as fh:
            json.dump(summ, fh, indent=2)
        if not args.no_png:
            plot_bev(res, os.path.join(args.out, name + ".png"), title=f"{name} - {res.overall}")
        if args.show3d:
            from railguard.viz import show_3d
            show_3d(res)
        n_red = sum(a.level == "RED" for a in res.alerts)
        n_amb = sum(a.level == "AMBER" for a in res.alerts)
        rows.append({"frame": name, "overall": res.overall, "red": n_red, "amber": n_amb,
                     "track_conf": round(res.track.confidence, 2), "ms": round(res.timings_ms["total"], 1)})
        print(f"[{i + 1}/{len(files)}] {name}: {res.overall} (red={n_red}, amber={n_amb}) "
              f"{res.timings_ms['total']:.0f} ms")
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("results in", args.out)


if __name__ == "__main__":
    main()

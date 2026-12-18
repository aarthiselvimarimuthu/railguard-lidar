"""Measure per-stage latency / FPS (run this on the Jetson or target PC).

    python tools/benchmark_fps.py --frames 50
    python tools/benchmark_fps.py --frames 50 --detector pointpillars
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from railguard import RailGuard, load_config  # noqa: E402
from railguard.synthetic import make_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/railguard.yaml")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--detector", choices=["cluster", "pointpillars"], default=None)
    ap.add_argument("--points", type=int, default=70000, help="ground points per synthetic scan")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.detector:
        cfg["detector"]["type"] = args.detector
    rg = RailGuard(cfg)
    scans = [make_scene("mixed", seed=i, n_ground=args.points)[0] for i in range(min(args.frames, 10))]
    rg.process(scans[0])  # warm-up
    times = {}
    for i in range(args.frames):
        res = rg.process(scans[i % len(scans)])
        for k, v in res.timings_ms.items():
            times.setdefault(k, []).append(v)
    print(f"points/scan ~{len(scans[0])}")
    for k, v in times.items():
        print(f"  {k:<11} mean {np.mean(v):7.1f} ms   p95 {np.percentile(v, 95):7.1f} ms")
    print(f"  => {1000 / np.mean(times['total']):.1f} FPS")


if __name__ == "__main__":
    main()

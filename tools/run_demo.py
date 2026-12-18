"""Run RailGuard on a synthetic Indian broad-gauge scene (no dataset / GPU needed).

  python tools/run_demo.py --scenario mixed --speed 80
  python tools/run_demo.py --scenario cattle --fog 150      # with fog, visibility 150 m
  python tools/run_demo.py --all                            # every scenario
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from railguard import RailGuard, load_config  # noqa: E402
from railguard.augment import simulate_fog  # noqa: E402
from railguard.synthetic import SCENARIOS, make_scene  # noqa: E402
from railguard.viz import plot_bev  # noqa: E402


def run(scenario, args, cfg):
    pts, gts = make_scene(scenario, seed=args.seed, curvature=args.curvature)
    if args.fog:
        pts = simulate_fog(pts, args.fog, np.random.default_rng(args.seed))
    rg = RailGuard(cfg)
    rg.set_speed(args.speed)
    res = rg.process(pts)
    os.makedirs(args.out, exist_ok=True)
    tag = f"{scenario}" + (f"_fog{int(args.fog)}" if args.fog else "")
    png = os.path.join(args.out, f"demo_{tag}.png")
    plot_bev(res, png)
    summ = res.summary()
    summ["ground_truth"] = [{"label": g["label"], "x": g["x"], "lateral": g["lateral"]} for g in gts]
    with open(os.path.join(args.out, f"demo_{tag}.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"\n=== {tag}: overall {res.overall} | stopping distance {res.info['stopping_distance_m']} m "
          f"| track conf {res.track.confidence:.2f} | {res.timings_ms['total']:.0f} ms")
    hidden = 0
    for a in res.alerts:
        if a.level == "GREEN" and not args.verbose:
            hidden += 1
            continue
        d = a.as_dict()
        print(f"  [{d['level']:5}] {d['class']:<14} {d['zone']:<8} dist={d['distance_m']:6.1f} m "
              f"lat={d['lateral_m']:5.2f} m  ttc={d['ttc_s']:5.1f} s  {d['reason']}")
    if hidden:
        print(f"  ({hidden} other objects clear of the corridor - use --verbose to list)")
    print(f"  -> {png}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/railguard.yaml")
    ap.add_argument("--scenario", default="mixed", choices=list(SCENARIOS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--speed", type=float, default=80)
    ap.add_argument("--fog", type=float, default=0, help="visibility in metres (0 = clear)")
    ap.add_argument("--curvature", type=float, default=0.0004)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for s in (SCENARIOS if args.all else [args.scenario]):
        run(s, args, cfg)


if __name__ == "__main__":
    main()

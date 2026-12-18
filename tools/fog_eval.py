"""Fog robustness study: detection recall and false alarms vs. visibility (synthetic scenes).

    python tools/fog_eval.py --seeds 10 --visibility 0 500 300 200 150 100 80 50

An obstacle counts as detected if an alert of level RED/AMBER lies within 3 m of it.
A false alarm is a RED/AMBER alert with no ground-truth object within 3 m.
Outputs outputs/fog_eval.csv and outputs/fog_eval.png - a ready-made results section for your report.
Re-run the same study on real data once you have a fog-augmented validation split.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from railguard import RailGuard, load_config  # noqa: E402
from railguard.augment import simulate_fog  # noqa: E402
from railguard.synthetic import make_scene  # noqa: E402

SCEN = ["cattle", "person_near", "level_crossing", "boulder", "mixed", "clear"]


def evaluate(rg, vis, seeds):
    tp = fn = fa = 0
    for seed in range(seeds):
        for sc in SCEN:
            pts, gts = make_scene(sc, seed=seed, curvature=0.0004 * np.cos(seed))
            if vis:
                pts = simulate_fog(pts, vis, np.random.default_rng(seed))
            res = rg.process(pts)
            hits = [a for a in res.alerts if a.level != "GREEN"]
            centres = np.array([a.det.box[:2] for a in hits]) if hits else np.zeros((0, 2))
            # obstacles that *should* alert: inside corridor or person/animal in buffer
            relevant = [g for g in gts if abs(g["lateral"]) <= 2.2 or
                        (g["label"] in ("Person", "Animal") and abs(g["lateral"]) <= 3.7)]
            used = np.zeros(len(hits), bool)
            for g in relevant:
                if len(centres):
                    d = np.linalg.norm(centres - g["box"][:2], axis=1)
                    j = int(np.argmin(d))
                    if d[j] < 3.0:
                        tp += 1
                        used[j] = True
                        continue
                fn += 1
            all_gt = np.array([g["box"][:2] for g in gts]) if gts else np.zeros((0, 2))
            for j, a in enumerate(hits):
                if used[j]:
                    continue
                if len(all_gt) == 0 or np.linalg.norm(all_gt - a.det.box[:2], axis=1).min() > 3.0:
                    fa += 1
    frames = seeds * len(SCEN)
    return tp / max(tp + fn, 1), fa / frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/railguard.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--visibility", type=float, nargs="+", default=[0, 500, 300, 200, 150, 100, 80])
    ap.add_argument("--no-clutter-filter", action="store_true")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.no_clutter_filter:
        cfg["preprocess"]["remove_clutter"] = False
    rg = RailGuard(cfg)
    rows = []
    for v in args.visibility:
        rec, fa = evaluate(rg, v, args.seeds)
        rows.append({"visibility_m": v or "clear", "recall": round(rec, 3), "false_alarms_per_frame": round(fa, 3)})
        print(rows[-1])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "fog_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [str(r["visibility_m"]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(7, 4), dpi=110)
    ax1.plot(labels, [r["recall"] for r in rows], "o-", color="#1f77b4", label="recall")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("fog visibility (m)")
    ax1.set_ylabel("recall", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(labels, [r["false_alarms_per_frame"] for r in rows], "s--", color="#d62728", label="false alarms")
    ax2.set_ylabel("false alarms / frame", color="#d62728")
    ax1.set_title("RailGuard robustness to fog (synthetic)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fog_eval.png"))
    print("saved", os.path.join(args.out, "fog_eval.csv"), "and fog_eval.png")


if __name__ == "__main__":
    main()

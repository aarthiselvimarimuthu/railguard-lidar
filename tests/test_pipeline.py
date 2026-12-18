"""Basic regression tests on synthetic scenes.   Run:  python -m pytest -q   (or python tests/test_pipeline.py)"""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from railguard import RailGuard, load_config  # noqa: E402
from railguard.augment import simulate_fog  # noqa: E402
from railguard.io_utils import load_points, read_pcd  # noqa: E402
from railguard.synthetic import make_scene  # noqa: E402

CFG = os.path.join(ROOT, "configs", "railguard.yaml")


def _run(scenario, seed=0, **kw):
    rg = RailGuard(load_config(CFG))
    pts, gts = make_scene(scenario, seed=seed, **kw)
    return rg.process(pts), gts


def test_clear_track_is_green():
    for seed in range(3):
        res, _ = _run("clear", seed)
        assert res.overall == "GREEN", res.summary()


def test_cattle_on_track_is_red():
    res, _ = _run("cattle")
    reds = [a for a in res.alerts if a.level == "RED"]
    assert res.overall == "RED"
    assert len(reds) >= 2
    assert all(abs(a.distance_m - x) < 4 for a, x in zip(sorted(reds, key=lambda a: a.distance_m), [55, 62]))


def test_person_beside_track_is_amber():
    res, _ = _run("person_near")
    assert res.overall == "AMBER"
    assert any(a.det.label == "Person" and a.zone == "buffer" for a in res.alerts)


def test_level_crossing_vehicle_detected():
    res, _ = _run("level_crossing")
    assert any(a.level == "RED" and 85 < a.distance_m < 100 for a in res.alerts)


def test_rails_follow_curve():
    res, _ = _run("clear", curvature=0.0006)
    x = np.array([20.0, 50.0, 80.0])
    assert np.all(np.abs(res.track.centre_y(x) - 0.0006 * x ** 2) < 0.3)


def test_fog_reduces_points():
    pts, _ = make_scene("clear")
    fog = simulate_fog(pts, 100, np.random.default_rng(0))
    far = lambda p: (np.linalg.norm(p[:, :2], axis=1) > 80).sum()  # noqa: E731
    assert far(fog) < far(pts) * 0.5


def test_pcd_roundtrip(tmp_path=None):
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    pts = np.random.default_rng(0).uniform(-5, 5, (100, 4)).astype(np.float32)
    pts[:, 3] = np.abs(pts[:, 3]) / 5
    p = os.path.join(str(d), "t.pcd")
    with open(p, "wb") as f:
        f.write(b"VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
                b"WIDTH 100\nHEIGHT 1\nPOINTS 100\nDATA binary\n")
        f.write(pts.tobytes())
    d2 = read_pcd(p)
    assert np.allclose(d2["x"], pts[:, 0])
    assert load_points(p).shape == (100, 4)


if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")

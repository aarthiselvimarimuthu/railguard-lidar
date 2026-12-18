"""RailGuard web app (Flask): cab-display dashboard + JSON API.

    pip install flask
    python app/flask_app.py                 # -> http://127.0.0.1:5000

API
    GET  /api/health                         -> {"status": "ok"}
    GET  /api/scenarios                      -> list of synthetic scenarios
    POST /api/analyze  (multipart/form-data) -> alerts + base64 bird's-eye-view image
         fields: scenario, seed, curvature, speed, fog, half_width, buffer, detector,
                 scan (optional file: .pcd / .bin / .npy / .npz - overrides the synthetic scene)

    curl -F scenario=cattle -F speed=90 http://127.0.0.1:5000/api/analyze
    curl -F scan=@my_scan.pcd http://127.0.0.1:5000/api/analyze
"""
import base64
import copy
import io
import os
import sys
import tempfile
import threading

import matplotlib

matplotlib.use("Agg")  # no GUI backend inside a web server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from flask import Flask, jsonify, render_template, request  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from railguard import RailGuard, load_config, load_points  # noqa: E402
from railguard.augment import simulate_fog  # noqa: E402
from railguard.synthetic import SCENARIOS, make_scene  # noqa: E402
from railguard.viz import plot_bev  # noqa: E402

BASE_CFG = load_config(os.path.join(ROOT, "configs", "railguard.yaml"))
ALLOWED_EXT = {".pcd", ".bin", ".npy", ".npz"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB uploads
_lock = threading.Lock()  # matplotlib + model are not thread-safe
_detector_cache = {}


def _num(name, default, lo, hi, cast=float):
    """Read a numeric form field, clamp it to a safe range."""
    try:
        v = cast(request.form.get(name, default))
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))


def _build(cfg):
    """Reuse the heavy detector (PointPillars) between requests."""
    rg = RailGuard.__new__(RailGuard)
    rg.cfg = cfg
    key = cfg["detector"]["type"]
    if key not in _detector_cache:
        _detector_cache[key] = RailGuard(cfg).detector
    rg.detector = _detector_cache[key]
    return rg


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
def index():
    return render_template("index.html", scenarios=list(SCENARIOS))


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/api/scenarios")
def scenarios():
    return jsonify(scenarios=list(SCENARIOS))


@app.post("/api/analyze")
def analyze():
    cfg = copy.deepcopy(BASE_CFG)
    cfg["corridor"]["half_width_m"] = _num("half_width", 2.2, 1.0, 4.0)
    cfg["corridor"]["buffer_m"] = _num("buffer", 1.5, 0.0, 5.0)
    detector = request.form.get("detector", "cluster")
    if detector not in ("cluster", "pointpillars"):
        return jsonify(error="detector must be 'cluster' or 'pointpillars'"), 400
    cfg["detector"]["type"] = detector
    speed = _num("speed", 80, 5, 200)
    fog = _num("fog", 0, 0, 2000)

    # ---- input point cloud: uploaded scan or synthetic scene ----
    upload = request.files.get("scan")
    gts = []
    if upload and upload.filename:
        ext = os.path.splitext(upload.filename)[1].lower()
        if ext not in ALLOWED_EXT:
            return jsonify(error=f"unsupported file type {ext}; use {sorted(ALLOWED_EXT)}"), 400
        tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
        try:
            upload.save(tmp.name)
            tmp.close()
            pts = load_points(tmp.name)
        except Exception as e:  # malformed file
            return jsonify(error=f"could not read scan: {e}"), 400
        finally:
            tmp.close()
            os.unlink(tmp.name)
        source = upload.filename
    else:
        scenario = request.form.get("scenario", "mixed")
        if scenario not in SCENARIOS:
            return jsonify(error=f"unknown scenario '{scenario}'"), 400
        seed = int(_num("seed", 0, 0, 10_000, int))
        curvature = _num("curvature", 0.0004, -0.001, 0.001)
        pts, gts = make_scene(scenario, seed=seed, curvature=curvature)
        source = f"synthetic:{scenario}"
    if fog > 0:
        pts = simulate_fog(pts, fog, np.random.default_rng(0))
    if len(pts) < 100:
        return jsonify(error="scan has too few points"), 400

    # ---- run the pipeline ----
    with _lock:
        try:
            rg = _build(cfg)
        except Exception as e:  # e.g. pointpillars without OpenPCDet / checkpoint
            return jsonify(error=f"could not load detector '{detector}': {e}"), 500
        rg.set_speed(speed)
        res = rg.process(pts)
        image = _fig_to_b64(plot_bev(res, title=f"{source} | {res.overall} | {speed:.0f} km/h"))

    summary = res.summary()
    summary.update(source=source, fog_visibility_m=fog or None, image_png_base64=image,
                   ground_truth=[{"label": g["label"], "x": g["x"], "lateral": g["lateral"]} for g in gts])
    return jsonify(summary)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="file too large (max 200 MB)"), 413


if __name__ == "__main__":
    # debug=False: never expose the Werkzeug debugger on a network
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)

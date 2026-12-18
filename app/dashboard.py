"""RailGuard cab-display dashboard (Streamlit).

    pip install streamlit
    streamlit run app/dashboard.py
"""
import os
import sys
import tempfile

import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from railguard import RailGuard, load_config, load_points  # noqa: E402
from railguard.augment import simulate_fog  # noqa: E402
from railguard.synthetic import SCENARIOS, make_scene  # noqa: E402
from railguard.viz import plot_bev  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
BADGE = {"RED": "🔴 EMERGENCY", "AMBER": "🟠 CAUTION", "GREEN": "🟢 LINE CLEAR"}

st.set_page_config(page_title="RailGuard", layout="wide")
st.title("RailGuard – LiDAR track obstacle detection")

with st.sidebar:
    st.header("Input")
    source = st.radio("Point cloud", ["Synthetic scene", "Upload scan"])
    if source == "Synthetic scene":
        scenario = st.selectbox("Scenario", list(SCENARIOS), index=list(SCENARIOS).index("mixed"))
        seed = st.number_input("Seed", 0, 999, 0)
        curv = st.slider("Track curvature", -0.0008, 0.0008, 0.0004, 0.0001, format="%.4f")
    else:
        up = st.file_uploader("Scan (.pcd / .bin / .npy)", type=["pcd", "bin", "npy"])
    st.header("Conditions")
    speed = st.slider("Train speed (km/h)", 10, 160, 80, 5)
    fog = st.select_slider("Fog visibility (m)", options=[0, 500, 300, 200, 150, 100, 80, 50], value=0,
                           help="0 = clear weather")
    st.header("Corridor")
    half_w = st.slider("Corridor half-width (m)", 1.5, 3.5, 2.2, 0.1)
    buffer = st.slider("Buffer zone (m)", 0.0, 4.0, 1.5, 0.5)
    detector = st.selectbox("Detector", ["cluster", "pointpillars"])

cfg = load_config(os.path.join(ROOT, "configs", "railguard.yaml"))
cfg["corridor"]["half_width_m"] = half_w
cfg["corridor"]["buffer_m"] = buffer
cfg["detector"]["type"] = detector

if source == "Synthetic scene":
    pts, _ = make_scene(scenario, seed=int(seed), curvature=curv)
else:
    if up is None:
        st.info("Upload a scan to start.")
        st.stop()
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(up.name)[1], delete=False) as f:
        f.write(up.getvalue())
    pts = load_points(f.name)
if fog:
    pts = simulate_fog(pts, fog, np.random.default_rng(0))

try:
    rg = RailGuard(cfg)
except Exception as e:  # e.g. pointpillars selected but OpenPCDet not installed
    st.error(f"Could not build detector '{detector}': {e}")
    st.stop()
rg.set_speed(speed)
res = rg.process(pts)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Status", BADGE[res.overall])
c2.metric("Stopping distance", f"{res.info['stopping_distance_m']:.0f} m")
c3.metric("Track confidence", f"{res.track.confidence:.0%}")
c4.metric("Latency", f"{res.timings_ms['total']:.0f} ms")

fig = plot_bev(res, x_max=150, y_lim=20)
st.pyplot(fig)

rows = [a.as_dict() for a in res.alerts if a.level != "GREEN"]
st.subheader(f"Alerts ({len(rows)})")
if rows:
    st.dataframe(rows, use_container_width=True)
else:
    st.success("No obstacles in or near the clearance corridor.")
with st.expander("All detections"):
    st.dataframe([a.as_dict() for a in res.alerts], use_container_width=True)

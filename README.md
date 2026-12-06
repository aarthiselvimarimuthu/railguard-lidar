# 🚆 RailGuard: LiDAR Track-Obstacle Detection for Indian Railways

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-7%20passing-brightgreen)
![Flask](https://img.shields.io/badge/web-Flask-black)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

**RailGuard** is an open-source research prototype for a LiDAR mounted on the front of a locomotive.
It finds the train's own track, builds a 3D **clearance corridor** around it, detects obstacles in or near
that corridor (cattle, people, vehicles at level crossings, boulders, fallen trees) and raises a
**GREEN / AMBER / RED** alert based on each obstacle's position, its distance, and the train's speed and braking.

It is adapted to Indian conditions: **broad gauge (1676 mm)**, **cattle on the track** and **dense winter fog**.

![RailGuard web app](docs/screenshot_flask.png)

📄 **[Read the full project report](docs/RailGuard_Project_Report.pdf)**

---

## ✨ Highlights

- **End-to-end 3D perception pipeline:** preprocessing → ground model → rail extraction → clearance corridor → obstacle detection → risk engine
- **Two detectors:** a training-free **DBSCAN baseline** (runs on any laptop) and a **PointPillars** deep model (OpenPCDet) for the **OSDaR23** railway LiDAR dataset
- **Works on curved track:** rails are tracked slice by slice and fitted with a robust curve
- **Physics-based alerts:** time-to-collision and train stopping distance
- **Indian adaptation:** broad-gauge corridor, **cattle copy-paste augmentation** and a **fog robustness study**
- **Interfaces:** **Flask web app + REST API**, Streamlit dashboard and command-line tools
- **Real time on a CPU:** about 13 scans/second on a laptop with the baseline detector

---

## 🧭 How it works

```mermaid
flowchart LR
    A[LiDAR scan<br/>.pcd / .bin / .npy] --> B[1 Preprocess<br/>crop + fog/dust filter]
    B --> C[2 Ground model<br/>plane per 2 m cell]
    C --> D[3 Rail extraction<br/>rails 1.75 m apart, curve fit]
    D --> E[4 Clearance corridor<br/>±2.2 m + 1.5 m buffer]
    C --> F[5 Detector<br/>DBSCAN or PointPillars]
    E --> G[6 Risk engine<br/>zone · TTC · stopping distance]
    F --> G
    G --> H[GREEN / AMBER / RED<br/>web app · JSON · PNG]
    T[OSDaR23 + cattle augmentation] -.train offline.-> F
```

| Stage | What it does |
|---|---|
| **1. Preprocess** | Removes points from the locomotive body and isolated fog/rain/dust returns near the sensor |
| **2. Ground model** | Fits a plane per 2 m cell through the lowest points, giving every point a height above local ground (handles slopes and embankments) |
| **3. Rail extraction** | Keeps bright points 5–28 cm above the ballast and tracks both rails forward in pairs 1.75 m apart (1676 mm gauge + rail head), then fits a quadratic curve |
| **4. Corridor** | A 3D band ±2.2 m around the track centre, 0.25–5.5 m high, plus a 1.5 m buffer for people and animals |
| **5. Detector** | DBSCAN clustering with oriented boxes and a size-based class, **or** a trained PointPillars model |
| **6. Risk engine** | Time-to-collision = distance ÷ speed; stopping distance = v·t_react + v²/2a |

| Alert | Rule |
|---|---|
| 🔴 **RED** | Obstacle inside the corridor and time-to-collision < 15 s |
| 🟠 **AMBER** | Obstacle in the corridor but far away, or a person/animal in the buffer zone |
| 🟢 **GREEN** | Everything clear of the corridor (masts, embankments, the adjacent track) |

---

## 📊 Results (synthetic benchmark, baseline detector)

| Fog visibility | Clear | 500 m | 300 m | 200 m | 150 m | 100 m | 80 m |
|---|---|---|---|---|---|---|---|
| **Recall** | 1.00 | 0.93 | 0.87 | 0.80 | 0.77 | 0.67 | 0.63 |
| **False alarms / frame** | 0.00 | 0.06 | 0.06 | 0.17 | 0.17 | 0.33 | 1.00 |

| Stage | Preprocess | Ground | Rails | Detect | Risk | **Total** |
|---|---|---|---|---|---|---|
| Mean latency (ms, laptop CPU) | 37.5 | 22.4 | 9.4 | 7.2 | 1.0 | **77.6 (12.9 FPS)** |

**Key insight:** at 80 km/h a train needs about **364 m** to stop, but the LiDAR sees about **150 m**.
LiDAR alone can warn but can't guarantee a stop, which motivates fusing longer-range sensors.

> These numbers come from synthetic scenes. Real-data results require PointPillars training on OSDaR23 (see below).

---

## 🚀 Quick start (no dataset, no GPU)

```bash
git clone https://github.com/<your-username>/railguard-lidar.git
cd railguard-lidar
pip install -r requirements.txt

python tools/run_demo.py --all          # 6 synthetic scenarios -> outputs/demo_*.png + .json
python tests/test_pipeline.py           # 7 regression tests
python tools/fog_eval.py --seeds 3      # fog robustness -> outputs/fog_eval.png
python tools/benchmark_fps.py           # per-stage latency
```

### 🌐 Web app (Flask)

```bash
pip install flask
python app/flask_app.py                 # open http://127.0.0.1:5000
```

Pick a scenario, train speed, fog level and corridor width, or upload your own `.pcd / .bin / .npy` scan.

### 🔌 REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service check |
| GET | `/api/scenarios` | List of synthetic scenarios |
| POST | `/api/analyze` | Run the pipeline on a synthetic scene or an uploaded scan |

```bash
curl -F scenario=cattle -F speed=90 -F fog=150 http://127.0.0.1:5000/api/analyze
curl -F scan=@my_scan.pcd http://127.0.0.1:5000/api/analyze
```

The response is JSON with `overall`, `stopping_distance_m`, `track_confidence`, `timings_ms`, every alert
(class, zone, distance, lateral offset, TTC, reason) and a base64 bird's-eye-view image.

### 📈 Streamlit dashboard (alternative)

```bash
pip install streamlit
python -m streamlit run app/dashboard.py
```

---

## 🧠 Training PointPillars on real railway data (GPU)

1. **Get OSDaR23:** [paper](https://arxiv.org/pdf/2305.03001) · [data](https://data.fid-move.de/dataset/osdar23)
2. **Convert, check and add cattle:**
   ```bash
   python tools/convert_osdar23.py --src /path/to/OSDaR23 --out data/railguard_pcdet --inspect 10   # check previews first
   python tools/convert_osdar23.py --src /path/to/OSDaR23 --out data/railguard_pcdet
   python tools/augment_cattle.py  --data data/railguard_pcdet --per-frame 2
   ```
3. **Train and evaluate** (Linux + NVIDIA GPU, or Google Colab):
   ```bash
   bash tools/setup_openpcdet.sh ..
   python tools/create_openpcdet_infos.py --data data/railguard_pcdet
   bash tools/train_pointpillars.sh ../OpenPCDet
   bash tools/eval_pointpillars.sh  ../OpenPCDet checkpoints/pointpillar_railguard.pth
   ```
4. **Use the trained model:**
   ```bash
   python tools/run_pipeline.py --input /path/to/scans --detector pointpillars --speed 90
   ```

No dataset yet? `python tools/make_fake_osdar23.py` creates a small fake dataset so you can test the data scripts first.

---

## 📁 Project structure

```
railguard-lidar/
├── railguard/                 core library (numpy / scipy / scikit-learn)
│   ├── io_utils.py            .pcd / .bin / .npy loading
│   ├── preprocess.py          range crop, fog / rain / dust clutter filter
│   ├── ground.py              piece-wise planar ground model
│   ├── rails.py               rail tracking + curve fit (broad gauge)
│   ├── corridor.py            clearance corridor + buffer zone
│   ├── detector.py            DBSCAN baseline + PointPillars wrapper
│   ├── risk.py                TTC, stopping distance, alert levels
│   ├── augment.py             cattle/person models, copy-paste, fog simulation
│   ├── synthetic.py           synthetic Indian broad-gauge scenes
│   ├── pipeline.py            RailGuard class: one scan in, alerts out
│   └── viz.py                 bird's-eye-view plots, Open3D viewer
├── app/
│   ├── flask_app.py           Flask web app + REST API
│   ├── templates/, static/    web UI (HTML / CSS / JS)
│   └── dashboard.py           Streamlit dashboard
├── configs/
│   ├── railguard.yaml         all thresholds (gauge, corridor, speed, braking, detector)
│   └── openpcdet/             PointPillars model + dataset configs
├── tools/                     demo, runner, converter, augmentation, training, evaluation
├── tests/test_pipeline.py     regression tests
└── docs/                      screenshots, sample outputs, project report
```

---

## 🛠️ Tech stack

**Python** · NumPy · SciPy · scikit-learn · Matplotlib · PyYAML · **Flask** · Streamlit · PyTorch · **OpenPCDet** · spconv · Open3D

---

## ⚠️ Limitations

- Accuracy figures come from **synthetic** scenes; real-data evaluation needs OSDaR23 training.
- Corridor width (2.2 m), braking (0.8 m/s²) and reaction time (2.5 s) are **placeholders**. Verify them against the Indian Railways *Schedule of Dimensions* and rolling-stock braking data.
- The baseline classifies by size only. Any object in the corridor still triggers an alert.
- **This is not a certified safety system.**

## 🔭 Future work

- Train PointPillars on OSDaR23 and report AP for each class
- Collect a small Indian test set (e.g. a Livox Mid-360 at a level crossing, with permission)
- Multi-object tracking: is the animal moving toward the track?
- Camera / radar fusion (PointPainting, BEVFusion) for range beyond the stopping distance
- Deployment benchmark on NVIDIA Jetson

---

## 📚 References

- Lang et al., *PointPillars*, CVPR 2019: https://arxiv.org/pdf/1812.05784
- Tagiew et al., *OSDaR23: Open Sensor Data for Rail 2023*: https://arxiv.org/pdf/2305.03001
- Li et al., *Rail-PillarNet*, CMC 2024: https://www.techscience.com/cmc/v80n3/57896/html
- Nan et al., *High-Precision Railway Obstacle Detection Based on 3D LiDAR*, Sensors 2024: https://www.mdpi.com/1424-8220/24/10/3148
- Lee et al., *Patchwork++*, IROS 2022: https://arxiv.org/pdf/2207.11919
- OpenPCDet: https://github.com/open-mmlab/OpenPCDet

## 📜 License

MIT. See [LICENSE](LICENSE).

## 👤 Author

**<Your Name>** · [LinkedIn](https://linkedin.com/in/<your-profile>) · [Email](mailto:<your-email>)

If you find this project useful, please ⭐ the repository.

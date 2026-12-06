# 🚆 RailGuard: LiDAR track-obstacle detection for Indian Railways

**RailGuard** is a research prototype for a LiDAR mounted on the front of a locomotive. It finds the
ego track, builds a 3D **clearance corridor** around it, and detects obstacles in or near that corridor:
cattle, people, vehicles at level crossings, boulders and fallen trees. Each obstacle gets a
**GREEN / AMBER / RED** alert based on its position, its distance and the train's speed and braking.

It is adapted to Indian conditions: **broad gauge (1676 mm)**, **cattle augmentation** (public rail
datasets are European and have almost no animals on the track) and a **fog robustness study**
(North Indian winter fog).

![RailGuard web app](docs/screenshot_flask.png)

## Highlights
- End-to-end 3D perception pipeline in Python: ground model → rail extraction → clearance corridor → detection → risk.
- Two detectors: a training-free **DBSCAN baseline** (runs on any laptop) and a **PointPillars** deep model (OpenPCDet) trained on the **OSDaR23** railway LiDAR dataset.
- Rail tracking on **curves**, with physics-based alerts from **time-to-collision and stopping distance**.
- **Flask web app + REST API** and a Streamlit dashboard. About 13–25 FPS on a laptop CPU with the baseline detector.
- A synthetic scene generator, a fog simulator, a dataset converter, cattle copy-paste augmentation and 7 regression tests.

## How it works

```mermaid
flowchart LR
    A[LiDAR scan<br/>.pcd/.bin/.npy] --> B[Preprocess<br/>crop + fog/dust filter]
    B --> C[Ground model<br/>piece-wise planes]
    C --> D[Rail extraction<br/>bright raised rails, 1.75 m pairs]
    D --> E[Clearance corridor<br/>+ buffer zone]
    C --> F[Obstacle detector<br/>DBSCAN or PointPillars]
    E --> G[Risk engine<br/>zone · distance · TTC · braking]
    F --> G
    G --> H[GREEN / AMBER / RED<br/>web app · JSON · PNG]
```

| Alert | Rule |
|---|---|
| 🔴 RED | Obstacle inside the clearance corridor with time-to-collision < 15 s |
| 🟠 AMBER | Obstacle in the corridor but far away, or a person/animal in the buffer zone beside the track |
| 🟢 GREEN | Everything clear of the corridor (masts, embankments, the adjacent track) |

## Results (synthetic benchmark, baseline detector)

| Fog visibility | clear | 500 m | 300 m | 200 m | 150 m | 100 m | 80 m |
|---|---|---|---|---|---|---|---|
| Recall | 1.00 | 0.93 | 0.87 | 0.80 | 0.77 | 0.67 | 0.63 |
| False alarms / frame | 0.00 | 0.06 | 0.06 | 0.17 | 0.17 | 0.33 | 1.00 |

Reproduce with `python tools/fog_eval.py --seeds 3`. These numbers come from synthetic scenes. Evaluate
on OSDaR23 (section 3) for real-data results.

> ⚠️ This is a student / research project, not a certified safety system. Corridor widths, braking
> figures and thresholds are placeholders. Verify them against Indian Railways' *Schedule of
> Dimensions* and the braking data for your rolling stock before you draw any conclusions.

---

## 1. Quick start (no dataset, no GPU)

```bash
git clone https://github.com/<your-username>/railguard.git
cd railguard
pip install -r requirements.txt

python tools/run_demo.py --all              # 6 synthetic scenarios -> outputs/demo_*.png + .json
python tests/test_pipeline.py               # 7 regression tests
python tools/benchmark_fps.py               # per-stage latency
python tools/fog_eval.py --seeds 3          # fog robustness -> outputs/fog_eval.png
```

### Web app (Flask)
```bash
pip install flask
python app/flask_app.py                     # open http://127.0.0.1:5000
```
Choose a scenario, speed, fog level and corridor width, or upload your own `.pcd/.bin/.npy` scan.

**REST API**
```bash
curl http://127.0.0.1:5000/api/health
curl -F scenario=cattle -F speed=90 -F fog=150 http://127.0.0.1:5000/api/analyze
curl -F scan=@my_scan.pcd http://127.0.0.1:5000/api/analyze
```
The response is JSON with `overall`, `stopping_distance_m` and the `alerts` list (class, zone, distance,
lateral offset, TTC, reason), plus a base64 bird's-eye-view image.

### Streamlit dashboard (alternative)
```bash
pip install streamlit
python -m streamlit run app/dashboard.py
```

## 2. Project structure

```
railguard/
├── railguard/                 core library (numpy / scipy / scikit-learn only)
│   ├── io_utils.py            .pcd (ascii/binary/compressed), .bin, .npy loading
│   ├── preprocess.py          range crop, fog / rain / dust clutter filter
│   ├── ground.py              piece-wise planar ground model (optional Patchwork++)
│   ├── rails.py               rail tracking + polynomial fit (curves, broad gauge 1676 mm)
│   ├── corridor.py            clearance corridor + buffer zone
│   ├── detector.py            ClusterDetector (baseline) + PointPillarsDetector (OpenPCDet)
│   ├── risk.py                time-to-collision, stopping distance, alert levels
│   ├── augment.py             procedural cattle/person/vehicle models, copy-paste, fog simulation
│   ├── synthetic.py           synthetic Indian broad-gauge scenes (demo + tests)
│   ├── pipeline.py            RailGuard class: one scan in, alerts out
│   └── viz.py                 bird's-eye-view PNG, Open3D 3D viewer
├── configs/
│   ├── railguard.yaml         all thresholds (corridor, gauge, speed, braking, detector)
│   └── openpcdet/             PointPillars model + dataset configs
├── tools/
│   ├── run_demo.py            synthetic demo
│   ├── run_pipeline.py        run on real scans (.pcd/.bin/.npy folder)
│   ├── make_fake_osdar23.py   tiny fake dataset in OSDaR23 layout (tests the data plumbing)
│   ├── convert_osdar23.py     OSDaR23 -> OpenPCDet custom format (ground-normalised)
│   ├── augment_cattle.py      paste cattle onto the track (Indian conditions)
│   ├── create_openpcdet_infos.py
│   ├── setup_openpcdet.sh / train_pointpillars.sh / eval_pointpillars.sh
│   ├── fog_eval.py            robustness study
│   └── benchmark_fps.py
├── app/
│   ├── flask_app.py           Flask web app + REST API (/api/analyze)
│   ├── templates/, static/    web UI (HTML / CSS / JS)
│   └── dashboard.py           Streamlit cab display
├── tests/test_pipeline.py
└── docs/                      screenshots + sample outputs
```

## 3. Training PointPillars on real railway data (GPU)

### 3.1 Get OSDaR23
OSDaR23 (*Open Sensor Data for Rail 2023*) was recorded by DZSF and DB Netz with sensors on the
front of a train, including several LiDARs, and comes with 3D cuboid labels.
Paper: https://arxiv.org/pdf/2305.03001 · Data: https://data.fid-move.de/dataset/osdar23

### 3.2 Convert, check and augment
```bash
# optional dry run of the whole data path on fake data first:
python tools/make_fake_osdar23.py --out data/fake_osdar23
python tools/convert_osdar23.py --src data/fake_osdar23 --out data/fake_pcdet

# real data
python tools/convert_osdar23.py --src /path/to/OSDaR23 --out data/railguard_pcdet --inspect 10
#   -> look at data/railguard_pcdet/preview/*.png: x must point along the track, boxes must sit on objects
python tools/convert_osdar23.py --src /path/to/OSDaR23 --out data/railguard_pcdet
python tools/augment_cattle.py  --data data/railguard_pcdet --per-frame 2      # adds Indian cattle
```
The converter splits train/val **by sequence**, so near-identical frames never end up in both
splits. It also maps the OSDaR23 classes to `Person / Animal / RoadVehicle` (edit `CLASS_MAP`).
It replaces z with height above local ground, so the model doesn't depend on sensor height.
OSDaR23 releases can differ in folder layout. If the converter finds 0 frames, adapt
`find_sequences()` / `frame_lidar_file()`.

### 3.3 Train and evaluate
```bash
bash tools/setup_openpcdet.sh ..                       # clones + builds OpenPCDet, links configs/data
python tools/create_openpcdet_infos.py --data data/railguard_pcdet
bash tools/train_pointpillars.sh ../OpenPCDet          # -> checkpoints/pointpillar_railguard.pth
bash tools/eval_pointpillars.sh  ../OpenPCDet checkpoints/pointpillar_railguard.pth
```
Then switch the pipeline to the learned detector:
```bash
python tools/run_pipeline.py --input /path/to/scans --detector pointpillars --speed 90
python tools/benchmark_fps.py --detector pointpillars          # run on the Jetson for edge numbers
```
Notes: install the `spconv` build that matches your CUDA version. On a Jetson, use JetPack's PyTorch.
The detection range is x 0–102.4 m. To extend it, change `POINT_CLOUD_RANGE` in both
`railguard_dataset.yaml` and `PC_RANGE` in `convert_osdar23.py`. Keep the grid divisible by 8.

## 4. How each stage works

| Stage | Method | Key settings (`configs/railguard.yaml`) |
|---|---|---|
| Clutter filter | removes isolated near-range returns (fog backscatter, rain, dust) | `preprocess.*` |
| Ground | the lowest point in each 0.5 m sub-cell → least-squares plane per 2 m cell → refine | `ground.cell_size` |
| Rails | high-intensity points 5–28 cm above the ballast, tracked forward slice by slice in pairs 1.75 m apart, then a robust quadratic fit | `track.*` |
| Corridor | lateral offset from the fitted centre line, height 0.25–5.5 m | `corridor.half_width_m`, `buffer_m` |
| Detector | DBSCAN with range-adaptive merging and a size heuristic, **or** PointPillars | `detector.type` |
| Risk | inside the corridor and TTC < 15 s → RED; person or animal in the buffer → AMBER; stopping distance = v·t_react + v²/2a | `risk.*` |

**A useful finding for your report:** at 80 km/h with 0.8 m/s² braking, the stopping distance is
about 360 m, which is longer than a typical LiDAR's range. LiDAR alone can't guarantee a stop in
time. That's why the alert says "sound horn / emergency brake", and why long-range sensing
(camera + radar fusion, as in BEVFusion) is the natural next step.

## 5. Ideas for extending the project
1. **Real Indian data:** a Livox Mid-360 or an iPhone Pro LiDAR at a level crossing (with permission, from a safe distance) for a small test set.
2. **Real cattle scans** for `augment_cattle.py --cow-scans`.
3. **Physically based fog** (Hahner et al., ICCV 2021) instead of the simplified model in `augment.simulate_fog`.
4. **Tracking + motion:** add AB3DMOT-style Kalman tracking so you can tell whether an animal is moving toward the track.
5. **Camera fusion:** PointPainting / BEVFusion using OSDaR23's RGB and IR cameras.
6. **Segmentation backbone:** replace rail extraction with Cylinder3D / PTv3 trained on WHU-Railway3D or OSDaR23 track labels.

## 6. References
- Lang et al., *PointPillars*, CVPR 2019 – https://arxiv.org/pdf/1812.05784
- Tagiew et al., *OSDaR23: Open Sensor Data for Rail 2023* – https://arxiv.org/pdf/2305.03001
- Lee et al., *Patchwork++*, IROS 2022 – https://arxiv.org/pdf/2207.11919
- Weng et al., *AB3DMOT*, IROS 2020 – https://arxiv.org/pdf/1907.03961
- OpenPCDet – https://github.com/open-mmlab/OpenPCDet
#   r a i l g u a r d - l i d a r  
 
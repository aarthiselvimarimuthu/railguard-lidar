#!/usr/bin/env bash
# KITTI-style evaluation (AP for Person / Animal / RoadVehicle) on the val split.
#   bash tools/eval_pointpillars.sh /path/to/OpenPCDet checkpoints/pointpillar_railguard.pth
set -e
PCDET=${1:?path to OpenPCDet}
CKPT=$(realpath "${2:-checkpoints/pointpillar_railguard.pth}")
cd "$PCDET/tools"
python test.py --cfg_file cfgs/railguard_models/pointpillar_railguard.yaml --batch_size 4 --ckpt "$CKPT"

#!/usr/bin/env bash
# Train PointPillars on the converted (+ cattle-augmented) railway dataset.
#   bash tools/train_pointpillars.sh /path/to/OpenPCDet [extra OpenPCDet args]
set -e
PCDET=${1:?path to OpenPCDet}
shift || true
RG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PCDET/tools"
python train.py --cfg_file cfgs/railguard_models/pointpillar_railguard.yaml \
    --batch_size 4 --epochs 80 --workers 4 --extra_tag railguard "$@"
CKPT=$(ls -t ../output/railguard_models/pointpillar_railguard/railguard/ckpt/*.pth | head -1)
mkdir -p "$RG/checkpoints"
cp "$CKPT" "$RG/checkpoints/pointpillar_railguard.pth"
echo "best/last checkpoint copied to $RG/checkpoints/pointpillar_railguard.pth"

#!/usr/bin/env bash
# Install OpenPCDet next to this repo and link RailGuard configs + data into it.
# Needs: Linux, NVIDIA GPU + CUDA toolkit matching your PyTorch build.
#   bash tools/setup_openpcdet.sh /path/to/workdir
set -e
WORK=${1:-..}
RG=$(cd "$(dirname "$0")/.." && pwd)
cd "$WORK"
if [ ! -d OpenPCDet ]; then
  git clone https://github.com/open-mmlab/OpenPCDet.git
fi
cd OpenPCDet
pip install -r requirements.txt
pip install spconv-cu118 || echo "!! install the spconv build matching your CUDA version (see spconv README)"
python setup.py develop
cp "$RG/configs/openpcdet/railguard_dataset.yaml" tools/cfgs/dataset_configs/
mkdir -p tools/cfgs/railguard_models
cp "$RG/configs/openpcdet/pointpillar_railguard.yaml" tools/cfgs/railguard_models/
mkdir -p data
ln -sfn "$RG/data/railguard_pcdet" data/railguard
echo "OpenPCDet ready at $(pwd)"

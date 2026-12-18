"""Create OpenPCDet info .pkl files + GT database for the RailGuard dataset.

OpenPCDet's own `python -m pcdet.datasets.custom.custom_dataset create_custom_infos ...` has the
class names hard-coded (Vehicle/Pedestrian/Cyclist), so we call the same function with ours.

    python tools/create_openpcdet_infos.py --data data/railguard_pcdet
"""
import argparse
from pathlib import Path

import yaml

CLASS_NAMES = ["Person", "Animal", "RoadVehicle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/railguard_pcdet")
    ap.add_argument("--cfg", default="configs/openpcdet/railguard_dataset.yaml")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from easydict import EasyDict
    from pcdet.datasets.custom.custom_dataset import create_custom_infos

    cfg = EasyDict(yaml.safe_load(open(args.cfg)))
    data = Path(args.data).resolve()
    create_custom_infos(dataset_cfg=cfg, class_names=CLASS_NAMES, data_path=data, save_path=data,
                        workers=args.workers)
    print("infos written to", data)


if __name__ == "__main__":
    main()

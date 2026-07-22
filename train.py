"""Train FBD-DET.

Example:
    python train.py --model ultralytics/cfg/models/12/yolo12-FBD-DET.yaml \
        --data dataset/AI-TOD-local.yaml --imgsz 640 --epochs 500 --batch 16 --device 0
"""

import argparse
import os
import warnings

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train FBD-DET with the Ultralytics training engine.")
    parser.add_argument("--model", default="ultralytics/cfg/models/12/yolo12-FBD-DET.yaml", help="Model YAML path.")
    parser.add_argument("--data", default="dataset/AI-TOD-local.yaml", help="Dataset YAML path.")
    parser.add_argument("--weights", default="", help="Optional checkpoint for warm start or resume.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="CUDA device id, e.g. 0, 0,1, or cpu.")
    parser.add_argument("--workers", type=int, default=4, help="Number of dataloader workers.")
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training.")
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision.")
    parser.add_argument("--project", default="runs/train", help="Project directory.")
    parser.add_argument("--name", default="exp", help="Experiment name.")
    parser.add_argument("--patience", type=int, default=0, help="Early-stopping patience; 0 disables early stopping.")
    parser.add_argument("--close-mosaic", type=int, default=0, help="Epochs before closing mosaic augmentation.")
    return parser.parse_args()


def main():
    warnings.filterwarnings("ignore")
    args = parse_args()

    model = YOLO(args.model)
    if args.weights:
        model.load(args.weights)

    optimizer = "MuSGD" if "yolo26" in os.path.basename(args.model).lower() else "SGD"
    model.train(
        data=args.data,
        cache=args.cache,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        close_mosaic=args.close_mosaic,
        workers=args.workers,
        device=args.device,
        optimizer=optimizer,
        patience=args.patience,
        amp=args.amp,
        cos_lr=False,
        save_period=-1,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()

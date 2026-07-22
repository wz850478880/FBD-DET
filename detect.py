"""Run inference with a trained FBD-DET checkpoint."""

import argparse
import warnings

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run FBD-DET inference.")
    parser.add_argument("--weights", required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument("--source", required=True, help="Image/video path or directory.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold.")
    parser.add_argument("--device", default="0", help="CUDA device id or cpu.")
    parser.add_argument("--project", default="runs/detect", help="Output project directory.")
    parser.add_argument("--name", default="exp", help="Output run name.")
    parser.add_argument("--save", action="store_true", default=True, help="Save prediction visualizations.")
    return parser.parse_args()


def main():
    warnings.filterwarnings("ignore")
    args = parse_args()
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=args.project,
        name=args.name,
        save=args.save,
    )


if __name__ == "__main__":
    main()

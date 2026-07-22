"""Validate FBD-DET and export the metrics commonly reported in the paper."""

import argparse
import os
import warnings

import numpy as np
from prettytable import PrettyTable
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info


def parse_args():
    parser = argparse.ArgumentParser(description="Validate FBD-DET.")
    parser.add_argument("--weights", required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument("--data", default="dataset/AI-TOD-local.yaml", help="Dataset YAML path.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=1, help="Validation batch size.")
    parser.add_argument("--device", default="0", help="CUDA device id or cpu.")
    parser.add_argument("--project", default="runs/val", help="Output project directory.")
    parser.add_argument("--name", default="exp", help="Output run name.")
    parser.add_argument("--save-json", action="store_true", help="Save COCO-format predictions.")
    return parser.parse_args()


def get_weight_size(path):
    return f"{os.stat(path).st_size / 1024 / 1024:.1f}"


def main():
    warnings.filterwarnings("ignore")
    args = parse_args()

    model = YOLO(args.weights)
    result = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        save_json=args.save_json,
        name=args.name,
    )

    if model.task != "detect":
        return

    length = result.box.p.size
    model_names = list(result.names.values())
    preprocess_time = result.speed["preprocess"]
    inference_time = result.speed["inference"]
    postprocess_time = result.speed["postprocess"]
    total_time = preprocess_time + inference_time + postprocess_time
    _, n_p, _, flops = model_info(model.model)

    info_table = PrettyTable()
    info_table.title = "Model Info"
    info_table.field_names = [
        "GFLOPs",
        "Parameters",
        "Preprocess/img",
        "Inference/img",
        "Postprocess/img",
        "FPS(total)",
        "FPS(inference)",
        "Model size",
    ]
    info_table.add_row(
        [
            f"{flops:.1f}",
            f"{n_p:,}",
            f"{preprocess_time / 1000:.6f}s",
            f"{inference_time / 1000:.6f}s",
            f"{postprocess_time / 1000:.6f}s",
            f"{1000 / total_time:.2f}",
            f"{1000 / inference_time:.2f}",
            f"{get_weight_size(args.weights)}MB",
        ]
    )
    print(info_table)

    metric_table = PrettyTable()
    metric_table.title = "Detection Metrics"
    metric_table.field_names = ["Class", "Precision", "Recall", "F1", "mAP50", "mAP75", "mAP50-95"]
    for idx in range(length):
        metric_table.add_row(
            [
                model_names[idx],
                f"{result.box.p[idx]:.4f}",
                f"{result.box.r[idx]:.4f}",
                f"{result.box.f1[idx]:.4f}",
                f"{result.box.ap50[idx]:.4f}",
                f"{result.box.all_ap[idx, 5]:.4f}",
                f"{result.box.ap[idx]:.4f}",
            ]
        )

    metric_table.add_row(
        [
            "all",
            f"{result.results_dict['metrics/precision(B)']:.4f}",
            f"{result.results_dict['metrics/recall(B)']:.4f}",
            f"{np.mean(result.box.f1[:length]):.4f}",
            f"{result.results_dict['metrics/mAP50(B)']:.4f}",
            f"{np.mean(result.box.all_ap[:length, 5]):.4f}",
            f"{result.results_dict['metrics/mAP50-95(B)']:.4f}",
        ]
    )
    print(metric_table)

    output_file = result.save_dir / "paper_data.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(str(info_table))
        f.write("\n")
        f.write(str(metric_table))
    print(f"Saved paper-ready metrics to {output_file}")


if __name__ == "__main__":
    main()

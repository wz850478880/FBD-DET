"""Convert YOLO detection labels to a COCO-style annotation JSON.

Example:
    python yolo2coco.py --labels path/to/labels --images path/to/images \
        --classes airplane bridge storage-tank ship swimming-pool vehicle person wind-mill \
        --output annotations.json
"""

import argparse
import json
from pathlib import Path

from PIL import Image


class YOLOtoCOCO:
    def __init__(self, yolo_dir, image_dir, class_names, output_json="coco_annotations.json"):
        self.yolo_dir = Path(yolo_dir)
        self.image_dir = Path(image_dir)
        self.class_names = class_names
        self.output_json = Path(output_json)
        self.coco_format = {"images": [], "annotations": [], "categories": []}
        self.annotation_id = 1

    def create_categories(self):
        for i, class_name in enumerate(self.class_names):
            self.coco_format["categories"].append({"id": i, "name": class_name, "supercategory": "object"})

    @staticmethod
    def yolo_to_coco_bbox(yolo_bbox, img_width, img_height):
        x_center, y_center, width, height = yolo_bbox
        x_center *= img_width
        y_center *= img_height
        width *= img_width
        height *= img_height
        return [x_center - width / 2, y_center - height / 2, width, height]

    @staticmethod
    def bbox_to_segmentation(bbox):
        x_min, y_min, width, height = bbox
        return [[x_min, y_min, x_min + width, y_min, x_min + width, y_min + height, x_min, y_min + height]]

    def process_image(self, image_path, label_path, image_id):
        try:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
        except Exception as exc:
            print(f"Skip unreadable image {image_path}: {exc}")
            return

        self.coco_format["images"].append(
            {"id": image_id, "file_name": image_path.name, "width": img_width, "height": img_height}
        )

        if not label_path.exists():
            return

        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            class_id = int(parts[0])
            bbox = self.yolo_to_coco_bbox([float(x) for x in parts[1:5]], img_width, img_height)
            self.coco_format["annotations"].append(
                {
                    "id": self.annotation_id,
                    "image_id": image_id,
                    "category_id": class_id,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                    "segmentation": self.bbox_to_segmentation(bbox),
                }
            )
            self.annotation_id += 1

    def convert(self):
        self.create_categories()
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        image_files = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in image_extensions)

        for image_id, image_path in enumerate(image_files, start=1):
            label_path = self.yolo_dir / f"{image_path.stem}.txt"
            self.process_image(image_path, label_path, image_id)

        self.output_json.parent.mkdir(parents=True, exist_ok=True)
        self.output_json.write_text(json.dumps(self.coco_format, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Images: {len(self.coco_format['images'])}")
        print(f"Annotations: {len(self.coco_format['annotations'])}")
        print(f"Categories: {len(self.coco_format['categories'])}")
        print(f"Saved to: {self.output_json}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert YOLO labels to COCO JSON.")
    parser.add_argument("--labels", required=True, help="Directory containing YOLO .txt labels.")
    parser.add_argument("--images", required=True, help="Directory containing images.")
    parser.add_argument("--classes", nargs="+", required=True, help="Class names in YOLO class-id order.")
    parser.add_argument("--output", default="coco_annotations.json", help="Output COCO JSON path.")
    return parser.parse_args()


def main():
    args = parse_args()
    YOLOtoCOCO(args.labels, args.images, args.classes, args.output).convert()


if __name__ == "__main__":
    main()

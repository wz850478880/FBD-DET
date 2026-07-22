import json
import argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def ensure_area_and_iscrowd(gt_json, out_json=None):
    """
    确保 GT annotation 中有 area 和 iscrowd 字段。
    COCOeval 通常需要这两个字段。
    """
    with open(gt_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    changed = False
    for ann in coco["annotations"]:
        if "area" not in ann:
            x, y, w, h = ann["bbox"]
            ann["area"] = float(w * h)
            changed = True
        if "iscrowd" not in ann:
            ann["iscrowd"] = 0
            changed = True

    if out_json is None:
        out_json = gt_json

    if changed:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(coco, f)
        print(f"Saved GT with area/iscrowd to: {out_json}")

    return out_json


def main(gt_json, pred_json):
    gt_json = ensure_area_and_iscrowd(gt_json, gt_json)

    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(pred_json)

    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")

    # COCO 默认 maxDets = [1, 10, 100]
    # 如果 AI-TOD 单图目标极多，也可以改成 [1, 10, 300]
    coco_eval.params.maxDets = [1, 10, 300]

    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats

    print("\n================ COCO Metrics ================")
    print(f"AP      @[IoU=0.50:0.95 | area=all   | maxDets=100] = {stats[0]:.4f}")
    print(f"AP50    @[IoU=0.50      | area=all   | maxDets=100] = {stats[1]:.4f}")
    print(f"AP75    @[IoU=0.75      | area=all   | maxDets=100] = {stats[2]:.4f}")
    print(f"APs     @[IoU=0.50:0.95 | area=small | maxDets=100] = {stats[3]:.4f}")
    print(f"APm     @[IoU=0.50:0.95 | area=medium| maxDets=100] = {stats[4]:.4f}")
    print(f"APl     @[IoU=0.50:0.95 | area=large | maxDets=100] = {stats[5]:.4f}")
    print(f"AR1     @[IoU=0.50:0.95 | area=all   | maxDets=1  ] = {stats[6]:.4f}")
    print(f"AR10    @[IoU=0.50:0.95 | area=all   | maxDets=10 ] = {stats[7]:.4f}")
    print(f"AR100   @[IoU=0.50:0.95 | area=all   | maxDets=100] = {stats[8]:.4f}")
    print(f"ARs     @[IoU=0.50:0.95 | area=small | maxDets=100] = {stats[9]:.4f}")
    print(f"ARm     @[IoU=0.50:0.95 | area=medium| maxDets=100] = {stats[10]:.4f}")
    print(f"ARl     @[IoU=0.50:0.95 | area=large | maxDets=100] = {stats[11]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="COCO GT annotation json")
    parser.add_argument("--pred", required=True, help="COCO prediction json")
    args = parser.parse_args()

    main(args.gt, args.pred)
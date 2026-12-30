"""
06_evaluate.py
Simple evaluation script to compare all trained models (Group 02 - ACR5):
  - YOLOv8n baseline  (models/yolo_baseline_best.pt)
  - YOLOv8s improved  (models/yolo_improved_best.pt)
  - Faster R-CNN      (models/faster_rcnn_best.pth)

Computes Precision, Recall, mAP@50, mAP@50:95 (and mean IoU for Faster R-CNN)
and saves results to outputs/metrics_summary.csv.

Examples:
  python scripts/06_evaluate.py --split val
  python scripts/06_evaluate.py --split test
"""

import argparse
import csv
import os
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.ops import box_iou
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO

DATA_YAML = os.path.abspath("Groupe_02_ACR5/data.yaml")
SPLIT_DIR = "Groupe_02_ACR5/split"
RESULTS_CSV = "outputs/metrics_summary.csv"


def load_yolo_gt_boxes(lbl_path, W, H):
    """Load ground-truth boxes in [x1, y1, x2, y2] pixel coordinates."""
    boxes = []
    if os.path.exists(lbl_path):
        with open(lbl_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, xc, yc, w, h = map(float, parts)
                boxes.append([
                    (xc - w / 2) * W,
                    (yc - h / 2) * H,
                    (xc + w / 2) * W,
                    (yc + h / 2) * H,
                ])
    if boxes:
        return torch.tensor(boxes, dtype=torch.float32)
    return torch.zeros((0, 4), dtype=torch.float32)


def evaluate_yolo(weights_path, split, conf=0.25, iou=0.5):
    """Evaluate a YOLO model using Ultralytics validator."""
    model = YOLO(weights_path)
    metrics = model.val(data=DATA_YAML, split=split, conf=conf, iou=iou, verbose=False)
    return {
        "model": os.path.basename(weights_path),
        "split": split,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "mean_iou": None,
    }


def evaluate_faster_rcnn(weights_path, split, conf=0.5, iou_thresh=0.5):
    """Simple evaluation of Faster R-CNN (Precision, Recall, mean IoU, approx AP@50)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device).eval()

    img_dir = os.path.join(SPLIT_DIR, split, "images")
    lbl_dir = os.path.join(SPLIT_DIR, split, "labels")
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))

    tp = fp = fn = 0
    matched_ious = []

    with torch.no_grad():
        for name in images:
            img = Image.open(os.path.join(img_dir, name)).convert("RGB")
            W, H = img.size
            gt_boxes = load_yolo_gt_boxes(
                os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt"), W, H
            )

            out = model([F.to_tensor(img).to(device)])[0]
            keep = out["scores"].cpu() >= conf
            pred_boxes = out["boxes"].cpu()[keep]

            if len(pred_boxes) == 0:
                fn += len(gt_boxes)
                continue
            if len(gt_boxes) == 0:
                fp += len(pred_boxes)
                continue

            ious = box_iou(pred_boxes, gt_boxes)
            used_gt = set()
            for i in range(len(pred_boxes)):
                best_iou, best_j = ious[i].max(dim=0)
                j = int(best_j)
                if float(best_iou) >= iou_thresh and j not in used_gt:
                    tp += 1
                    used_gt.add(j)
                    matched_ious.append(float(best_iou))
                else:
                    fp += 1
            fn += len(gt_boxes) - len(used_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    return {
        "model": os.path.basename(weights_path),
        "split": split,
        "precision": precision,
        "recall": recall,
        "mAP50": None,
        "mAP50_95": None,
        "mean_iou": mean_iou,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    results = []

    for weights in ["models/yolo_baseline_best.pt", "models/yolo_improved_best.pt"]:
        if os.path.exists(weights):
            print(f"Evaluating {weights} on {args.split}...")
            results.append(evaluate_yolo(weights, args.split))

    frcnn_weights = "models/faster_rcnn_best.pth"
    if os.path.exists(frcnn_weights):
        print(f"Evaluating {frcnn_weights} on {args.split}...")
        results.append(evaluate_faster_rcnn(frcnn_weights, args.split))

    print(f"\n=== Comparison Summary (split = {args.split}) ===")
    print(f"{'Model':<28} | {'P':>6} | {'R':>6} | {'mAP50':>6} | {'mAP50:95':>8} | {'IoU':>6}")
    print("-" * 74)
    for r in results:
        map50 = f"{r['mAP50']:.4f}" if r["mAP50"] is not None else "  -   "
        map95 = f"{r['mAP50_95']:.4f}" if r["mAP50_95"] is not None else "   -    "
        miou = f"{r['mean_iou']:.4f}" if r["mean_iou"] is not None else "  -   "
        print(f"{r['model']:<28} | {r['precision']:>6.4f} | {r['recall']:>6.4f} | {map50:>6} | {map95:>8} | {miou:>6}")

    os.makedirs("outputs", exist_ok=True)
    file_exists = os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["model", "split", "precision", "recall", "mAP50", "mAP50_95", "mean_iou"])
        for r in results:
            writer.writerow([
                r["model"], r["split"],
                f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                f"{r['mAP50']:.4f}" if r["mAP50"] is not None else "",
                f"{r['mAP50_95']:.4f}" if r["mAP50_95"] is not None else "",
                f"{r['mean_iou']:.4f}" if r["mean_iou"] is not None else "",
            ])
    print(f"\nSaved to {RESULTS_CSV}")


if __name__ == "__main__":
    main()

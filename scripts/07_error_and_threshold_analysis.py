import csv
import os
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou
from ultralytics import YOLO

SPLIT_DIR = "Groupe_02_ACR5/split"
DATA_YAML = os.path.abspath("Groupe_02_ACR5/data.yaml")
OUT_DIR = "outputs"
ERROR_DIR = os.path.join(OUT_DIR, "error_analysis")

# Selected final model based on validation mAP@50
BEST_VAL_MODEL = "models/yolo_baseline_best.pt"

# Exact training loss values recorded from scripts/05_train_faster_rcnn.py (10 epochs)
FRCNN_LOSSES = [0.1748, 0.1252, 0.1096, 0.0985, 0.0906, 0.0805, 0.0733, 0.0690, 0.0624, 0.0578]


def load_gt_boxes(lbl_path, W, H):
    boxes = []
    if os.path.exists(lbl_path):
        with open(lbl_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, xc, yc, w, h = map(float, parts)
                boxes.append([
                    (xc - w / 2) * W, (yc - h / 2) * H,
                    (xc + w / 2) * W, (yc + h / 2) * H,
                ])
    return torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)


def compute_yolo_mean_iou(weights_path, split, conf=0.25, iou_thresh=0.5):
    """Return (precision, recall, mean_iou, tp, fp, fn) on a given split."""
    model = YOLO(weights_path)
    img_dir = os.path.join(SPLIT_DIR, split, "images")
    lbl_dir = os.path.join(SPLIT_DIR, split, "labels")
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))

    tp = fp = fn = 0
    matched_ious = []

    for name in images:
        img = Image.open(os.path.join(img_dir, name)).convert("RGB")
        W, H = img.size
        gt = load_gt_boxes(os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt"), W, H)

        res = model.predict(img, conf=conf, iou=0.5, verbose=False)[0]
        pred = res.boxes.xyxy.cpu() if len(res.boxes) else torch.zeros((0, 4), dtype=torch.float32)

        if len(pred) == 0:
            fn += len(gt)
            continue
        if len(gt) == 0:
            fp += len(pred)
            continue

        ious = box_iou(pred, gt)
        used = set()
        for i in range(len(pred)):
            best_iou, best_j = ious[i].max(dim=0)
            j = int(best_j)
            if float(best_iou) >= iou_thresh and j not in used:
                tp += 1
                used.add(j)
                matched_ious.append(float(best_iou))
            else:
                fp += 1
        fn += len(gt) - len(used)

    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0
    return p, r, mean_iou, tp, fp, fn


def save_error_examples(weights_path, split="val", conf=0.25, max_per_type=4):
    """Save visual examples of TP, FP, FN, and localization errors (Green=GT, Red=Pred)."""
    os.makedirs(ERROR_DIR, exist_ok=True)
    model = YOLO(weights_path)
    img_dir = os.path.join(SPLIT_DIR, split, "images")
    lbl_dir = os.path.join(SPLIT_DIR, split, "labels")
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))

    saved = {"TP": 0, "FP": 0, "FN": 0, "LOC_ERR": 0}

    for name in images:
        if all(v >= max_per_type for v in saved.values()):
            break

        img = Image.open(os.path.join(img_dir, name)).convert("RGB")
        W, H = img.size
        gt = load_gt_boxes(os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt"), W, H)

        res = model.predict(img, conf=conf, verbose=False)[0]
        pred = res.boxes.xyxy.cpu() if len(res.boxes) else torch.zeros((0, 4), dtype=torch.float32)
        scores = res.boxes.conf.cpu().tolist() if len(res.boxes) else []

        # Classify image case
        if len(gt) > 0 and len(pred) == 0:
            case = "FN"
            tag = "FN (missed lesion)"
        elif len(gt) > 0 and len(pred) > 0:
            best_iou = float(box_iou(pred, gt).max())
            if best_iou >= 0.5:
                case = "TP"
                tag = f"TP (IoU={best_iou:.2f})"
            elif best_iou >= 0.1:
                case = "LOC_ERR"
                tag = f"LocErr (IoU={best_iou:.2f})"
            else:
                case = "FP"
                tag = f"FP (IoU={best_iou:.2f})"
        elif len(gt) == 0 and len(pred) > 0:
            case = "FP"
            tag = "FP (no GT box)"
        else:
            continue

        if saved[case] >= max_per_type:
            continue

        canvas = img.copy()
        draw = ImageDraw.Draw(canvas)
        for box in gt.tolist():
            draw.rectangle(box, outline="lime", width=2)
            draw.text((max(0, box[0]), max(0, box[1] - 12)), "GT", fill="lime")
        for box, sc in zip(pred.tolist(), scores):
            draw.rectangle(box, outline="red", width=2)
            draw.text((max(0, box[0]), min(H - 12, box[3] + 2)), f"Pred {sc:.2f}", fill="red")

        draw.text((4, 4), tag, fill="yellow")
        canvas.save(os.path.join(ERROR_DIR, f"{case}_{name}"))
        saved[case] += 1

    print(f"Saved error analysis images to {ERROR_DIR}/: {saved}")


def plot_frcnn_loss():
    epochs = list(range(1, len(FRCNN_LOSSES) + 1))
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, FRCNN_LOSSES, marker="o", linewidth=2, color="#2563eb")
    plt.title("Faster R-CNN (ResNet50-FPN) — Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.xticks(epochs)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "faster_rcnn_loss_curve.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def plot_model_comparison():
    csv_path = os.path.join(OUT_DIR, "metrics_summary.csv")
    if not os.path.exists(csv_path):
        print("metrics_summary.csv not found -> skipping comparison plot.")
        return

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Keep latest entry per (model, split)
    latest = {}
    for r in rows:
        latest[(r["model"], r["split"])] = r

    models = ["yolo_baseline_best.pt", "yolo_improved_best.pt", "faster_rcnn_best.pth"]
    labels = ["YOLOv8n\n(Baseline)", "YOLOv8s\n(Improved)", "Faster R-CNN\n(ResNet50-FPN)"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, split in zip(axes, ["val", "test"]):
        prec = [float(latest[(m, split)]["precision"]) for m in models if (m, split) in latest]
        rec = [float(latest[(m, split)]["recall"]) for m in models if (m, split) in latest]
        x = range(len(prec))
        w = 0.35
        ax.bar([i - w / 2 for i in x], prec, w, label="Precision", color="#2563eb")
        ax.bar([i + w / 2 for i in x], rec, w, label="Recall", color="#f97316")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels[:len(prec)])
        ax.set_ylim(0, 0.8)
        ax.set_title(f"{split.upper()} Split")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()

    fig.suptitle("Model Comparison — Precision & Recall (Group 02 - ACR5)")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "model_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Mean IoU for both YOLO models on val and test
    iou_rows = []
    print("=== YOLO Mean IoU Summary (conf=0.25, iou_thresh=0.50) ===")
    for weights in ["models/yolo_baseline_best.pt", "models/yolo_improved_best.pt"]:
        if not os.path.exists(weights):
            continue
        for split in ["val", "test"]:
            p, r, miou, tp, fp, fn = compute_yolo_mean_iou(weights, split)
            print(f"  {os.path.basename(weights):<24} | {split:<4} | P={p:.4f} R={r:.4f} IoU={miou:.4f} (TP={tp}, FP={fp}, FN={fn})")
            iou_rows.append([os.path.basename(weights), split, f"{p:.4f}", f"{r:.4f}", f"{miou:.4f}", tp, fp, fn])

    iou_csv = os.path.join(OUT_DIR, "yolo_iou_summary.csv")
    with open(iou_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "split", "precision", "recall", "mean_iou", "tp", "fp", "fn"])
        writer.writerows(iou_rows)
    print(f"Saved {iou_csv}")

    # 2. Confidence & IoU threshold study on val (selected model)
    print("\n=== Threshold Study on VAL (YOLOv8n baseline) ===")
    thresh_rows = []
    for conf in [0.10, 0.25, 0.50]:
        for iou_t in [0.30, 0.50, 0.70]:
            p, r, miou, tp, fp, fn = compute_yolo_mean_iou(BEST_VAL_MODEL, "val", conf=conf, iou_thresh=iou_t)
            print(f"  conf={conf:.2f} | iou={iou_t:.2f} -> P={p:.4f} R={r:.4f} IoU={miou:.4f} (TP={tp}, FP={fp}, FN={fn})")
            thresh_rows.append([f"{conf:.2f}", f"{iou_t:.2f}", f"{p:.4f}", f"{r:.4f}", f"{miou:.4f}", tp, fp, fn])

    thresh_csv = os.path.join(OUT_DIR, "threshold_study.csv")
    with open(thresh_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["conf", "iou_thresh", "precision", "recall", "mean_iou", "tp", "fp", "fn"])
        writer.writerows(thresh_rows)
    print(f"Saved {thresh_csv}")

    # 3. Error analysis images
    print("\n=== Generating Error Analysis Overlays (val) ===")
    save_error_examples(BEST_VAL_MODEL, split="val", conf=0.25, max_per_type=4)

    # 4 & 5. Curves & comparison chart
    print("\n=== Generating Charts ===")
    plot_frcnn_loss()
    plot_model_comparison()


if __name__ == "__main__":
    main()

import argparse
import csv
import os
from ultralytics import YOLO

DATA_YAML = "Groupe_02_ACR5/data.yaml"
RESULTS_CSV = "outputs/metrics_summary.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/yolo_baseline_best.pt")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Modele introuvable : {args.weights}")

    model = YOLO(args.weights)
    metrics = model.val(
        data=DATA_YAML,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    print(f"\n=== Resultats ({args.weights} | split={args.split}) ===")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"mAP@50     : {map50:.4f}")
    print(f"mAP@50:95  : {map50_95:.4f}")

    os.makedirs("outputs", exist_ok=True)
    file_exists = os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["weights", "split", "conf", "iou", "precision", "recall", "mAP50", "mAP50_95"])
        writer.writerow([
            args.weights, args.split, args.conf, args.iou,
            f"{precision:.4f}", f"{recall:.4f}", f"{map50:.4f}", f"{map50_95:.4f}"
        ])
    print(f"Resultats ajoutes dans {RESULTS_CSV}")


if __name__ == "__main__":
    main()

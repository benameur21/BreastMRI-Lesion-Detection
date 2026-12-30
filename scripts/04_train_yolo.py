import argparse
import os
import shutil
import torch
from ultralytics import YOLO

DATA_YAML = "Groupe_02_ACR5/data.yaml"
MODELS_DIR = "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "improved"], default="baseline")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Use absolute project path so Ultralytics saves exactly where we expect
    project_dir = os.path.abspath("outputs/yolo")

    if args.mode == "baseline":
        # Approach 1: small, fast baseline model
        model_name = "yolov8n.pt"
        run_name = "yolo_baseline"
        train_params = {
            "data": os.path.abspath(DATA_YAML),
            "epochs": args.epochs,
            "imgsz": 320,
            "batch": 16,
            "patience": 10,
            "seed": 42,
            "device": device,
            "project": project_dir,
            "name": run_name,
        }
    else:
        # Approach 3: larger backbone + higher resolution + MRI-safe augmentations
        model_name = "yolov8s.pt"
        run_name = "yolo_improved"
        train_params = {
            "data": os.path.abspath(DATA_YAML),
            "epochs": args.epochs,
            "imgsz": 416,
            "batch": 16,
            "patience": 10,
            "lr0": 0.001,
            "cos_lr": True,
            "fliplr": 0.5,
            "degrees": 10.0,
            "scale": 0.2,
            "mosaic": 0.0,  # disabled to preserve realistic breast anatomy
            "seed": 42,
            "device": device,
            "project": project_dir,
            "name": run_name,
        }

    print(f"=== Training {run_name} ({model_name}) ===")
    model = YOLO(model_name)
    model.train(**train_params)

    # Copy best weights to models/
    best_src = os.path.join("outputs", "yolo", run_name, "weights", "best.pt")
    best_dst = os.path.join(MODELS_DIR, f"{run_name}_best.pt")
    if os.path.exists(best_src):
        shutil.copy2(best_src, best_dst)
        print(f"\nBest model saved to: {best_dst}")


if __name__ == "__main__":
    main()

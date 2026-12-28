import argparse
import os
import shutil
from ultralytics import YOLO

DATA_YAML = "Groupe_02_ACR5/data.yaml"
MODELS_DIR = "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "improved"], default="baseline")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    if args.mode == "baseline":
        # Approche 1 : modele leger et rapide (bon point de depart)
        model_name = "yolov8n.pt"
        run_name = "yolo_baseline"
        train_params = {
            "data": DATA_YAML,
            "epochs": args.epochs,
            "imgsz": 320,
            "batch": 16,
            "patience": 15,
            "seed": 42,
            "project": "outputs/yolo",
            "name": run_name,
        }
    else:
        # Approche 3 : modele plus grand + resolution 416 + augmentations douces adaptees a l'IRM
        model_name = "yolov8s.pt"
        run_name = "yolo_improved"
        train_params = {
            "data": DATA_YAML,
            "epochs": args.epochs,
            "imgsz": 416,
            "batch": 16,
            "patience": 15,
            "lr0": 0.001,
            "cos_lr": True,
            "fliplr": 0.5,
            "degrees": 10.0,
            "scale": 0.2,
            "mosaic": 0.0,  # desactive pour garder un contexte anatomique realiste
            "seed": 42,
            "project": "outputs/yolo",
            "name": run_name,
        }

    print(f"=== Entrainement {run_name} ({model_name}) ===")
    model = YOLO(model_name)
    model.train(**train_params)

    # Copier le meilleur modele dans models/
    best_src = os.path.join("outputs", "yolo", run_name, "weights", "best.pt")
    best_dst = os.path.join(MODELS_DIR, f"{run_name}_best.pt")
    if os.path.exists(best_src):
        shutil.copy2(best_src, best_dst)
        print(f"\nMeilleur modele sauvegarde : {best_dst}")


if __name__ == "__main__":
    main()

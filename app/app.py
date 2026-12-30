"""
app.py
Interactive Gradio interface for Breast MRI Lesion Detection (ACR5).
Loads pre-trained models (YOLOv8n, YOLOv8s, Faster R-CNN) without retraining.

Run:
  python app/app.py
"""

import os
import gradio as gr
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO

MODEL_PATHS = {
    "YOLOv8n — Baseline (Selected on Val)": "models/yolo_baseline_best.pt",
    "YOLOv8s — Improved": "models/yolo_improved_best.pt",
    "Faster R-CNN — ResNet50-FPN": "models/faster_rcnn_best.pth",
}

available_models = {name: path for name, path in MODEL_PATHS.items() if os.path.exists(path)}
_model_cache = {}


def get_yolo(path):
    if path not in _model_cache:
        _model_cache[path] = YOLO(path)
    return _model_cache[path]


def get_faster_rcnn(path):
    if path not in _model_cache:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = fasterrcnn_resnet50_fpn(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.to(device).eval()
        _model_cache[path] = (model, device)
    return _model_cache[path]


def detect_lesions(image, model_name, conf_threshold):
    if image is None:
        return None, [], "Please upload an MRI image first."

    if not available_models:
        return image, [], "No trained models found in `models/`."

    model_path = available_models[model_name]
    img_rgb = image.convert("RGB")
    annotated = img_rgb.copy()
    draw = ImageDraw.Draw(annotated)
    rows = []

    if model_path.endswith(".pt"):
        model = get_yolo(model_path)
        result = model.predict(img_rgb, conf=conf_threshold, verbose=False)[0]
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            score = float(box.conf[0])
            draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
            draw.text((max(0, x1), max(0, y1 - 12)), f"lesion {score:.2f}", fill="red")
            rows.append(["lesion", round(score, 3), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    else:
        model, device = get_faster_rcnn(model_path)
        with torch.no_grad():
            output = model([F.to_tensor(img_rgb).to(device)])[0]
        for box, score in zip(output["boxes"].cpu(), output["scores"].cpu()):
            score_val = float(score)
            if score_val < conf_threshold:
                continue
            x1, y1, x2, y2 = box.tolist()
            draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
            draw.text((max(0, x1), max(0, y1 - 12)), f"lesion {score_val:.2f}", fill="red")
            rows.append(["lesion", round(score_val, 3), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])

    if rows:
        best_conf = max(r[1] for r in rows)
        summary = f"Found **{len(rows)}** detection(s) — highest confidence: **{best_conf:.2f}** (threshold: {conf_threshold:.2f})."
    else:
        summary = f"No lesion detected above confidence **{conf_threshold:.2f}**. Try lowering the threshold."

    return annotated, rows, summary


with gr.Blocks(title="Breast MRI Lesion Detection") as demo:
    gr.Markdown("# Breast MRI Lesion Detection (`ACR5`)")
    gr.Markdown("> ⚠️ **Prototype académique : ne remplace pas un diagnostic médical.**")
    gr.Markdown("Upload a breast MRI slice to detect candidate lesions with bounding boxes and confidence scores.")

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Upload Breast MRI (.jpg / .png)")
            model_dropdown = gr.Dropdown(
                choices=list(available_models.keys()),
                value=list(available_models.keys())[0] if available_models else None,
                label="Select trained model",
            )
            conf_slider = gr.Slider(
                minimum=0.05, maximum=0.95, value=0.25, step=0.05,
                label="Confidence threshold",
            )
            run_btn = gr.Button("Detect Lesions", variant="primary")

        with gr.Column():
            output_img = gr.Image(type="pil", label="Predicted Bounding Boxes")
            summary_md = gr.Markdown("")
            results_table = gr.Dataframe(
                headers=["class", "confidence", "x1", "y1", "x2", "y2"],
                label="Detection Details",
                interactive=False,
            )

    run_btn.click(
        fn=detect_lesions,
        inputs=[input_img, model_dropdown, conf_slider],
        outputs=[output_img, results_table, summary_md],
    )

    with gr.Accordion("Model Comparison Summary (Validation & Test)", open=False):
        gr.Markdown(
            """
            **Validation (`Patient 24`, 264 images — used for model selection)**
            | Model | Precision | Recall | mAP@50 | mAP@50:95 | Mean IoU |
            | :--- | :---: | :---: | :---: | :---: | :---: |
            | **YOLOv8n (Baseline)** *(selected)* | 0.5739 | 0.2500 | 0.2075 | 0.0674 | 0.6668 |
            | YOLOv8s (Improved) | 0.5283 | 0.1061 | 0.1005 | 0.0229 | 0.6025 |
            | Faster R-CNN (ResNet50-FPN) | 0.2326 | 0.0758 | — | — | 0.6863 |

            **Independent Test (`Patients 25 & 5`, 280 images)**
            | Model | Precision | Recall | mAP@50 | mAP@50:95 | Mean IoU |
            | :--- | :---: | :---: | :---: | :---: | :---: |
            | YOLOv8n (Baseline) | 0.3247 | 0.3165 | 0.1135 | 0.0284 | 0.6460 |
            | **YOLOv8s (Improved)** | 0.4915 | 0.3921 | 0.2543 | 0.0542 | 0.6160 |
            | Faster R-CNN (ResNet50-FPN) | 0.3545 | 0.5612 | — | — | 0.6407 |
            """
        )

    gr.Markdown("---\n**Islem Ben Ameur** — Data Science & AI Engineer")


if __name__ == "__main__":
    demo.launch()

# Breast MRI Lesion Detection 

Deep Learning object detection project for **localizing suspicious breast lesions in dynamic contrast-enhanced MRI slices** using bounding boxes and confidence scores.

## Objectives
- Build and quality-check an annotated ground-truth dataset from anonymized `ACR5` breast MRI slices (`2,041` grayscale images, `9` patients, dynamic phases `W0`–`W7`) with a single detection class: `lesion`.
- Prevent Data Leakage through a strict **patient-level** Train / Validation / Test split.
- Train, evaluate, and compare three Deep Learning detection approaches: **YOLOv8n (Baseline)**, **Faster R-CNN (ResNet50-FPN)**, and **YOLOv8s (Improved)**.
- Analyze detection performance (`Precision`, `Recall`, `mAP@50`, `mAP@50:95`, `Mean IoU`), threshold sensitivity, and prediction errors.

> **Disclaimer**: Academic prototype — does **not** replace a medical diagnosis.

## Project Structure

```text
BreastMRI-Lesion-Detection/
├── Groupe_02_ACR5/          # Required annotated dataset deliverable (ignored in Git)
│   ├── images/              # 2,041 original MRI slices (.jpg)
│   ├── labels/              # 2,041 YOLO annotation files (.txt)
│   ├── cvat_annotations/    # 9 native CVAT XML backups
│   ├── overlays/            # Visual QC overlays
│   ├── split/               # Patient-level train/val/test split (no data leakage)
│   ├── data.yaml            # YOLO config (1 class: 0 = lesion)
│   ├── annotations.csv      # Anonymized metadata & split tracking
│   └── README.md            # Annotation protocol
├── scripts/
│   ├── 01_explore_data.py                 # Dataset exploration (EDA)
│   ├── 02_validate_annotations.py         # Automatic QC + overlays
│   ├── 03_split_by_patient.py             # Anti-leakage Train/Val/Test split
│   ├── 04_train_yolo.py                   # Approach 1 (YOLOv8n) & Approach 3 (YOLOv8s)
│   ├── 05_train_faster_rcnn.py            # Approach 2 (Faster R-CNN ResNet50-FPN)
│   ├── 06_evaluate.py                     # Unified evaluation (P, R, mAP, IoU)
│   └── 07_error_and_threshold_analysis.py # Error analysis, conf/IoU study & charts
├── app/
│   └── app.py                             # Interactive Gradio demo interface
├── models/                                # Trained weights (.pt / .pth, ignored in Git)
├── outputs/                 # Metrics CSVs, charts & error overlays
├── requirements.txt
└── .gitignore               # Blocks medical images/annotations from GitHub
```

## Patient-Level Split (No Data Leakage)
- **Train** (6 patients: `23, 9, 4, 19, 3, 1`): 1,497 images (73.3%) — 1,498 boxes
- **Val** (1 patient: `24`): 264 images (12.9%) — 264 boxes
- **Test** (2 patients: `25, 5`): 280 images (13.7%) — 278 boxes, 2 `no_lesion` slices

## Experiments & Model Comparison

All models were trained locally on an **NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM, CUDA 12.8)** using **pretrained weights (transfer learning)** and a single detection class: `lesion` (`class_id = 0`).

### Three Approaches
1. **Approach 1 — YOLOv8n (Baseline)**: 1-stage detector (`3.1M` params), `imgsz=320`, `batch=16`, `epochs=30` (EarlyStopping at epoch 21, best epoch 11), `patience=10`, `seed=42`.
2. **Approach 2 — Faster R-CNN (ResNet50-FPN)**: 2-stage detector (Region Proposal Network + RoI head adapted to 2 classes: background + lesion), `epochs=10`, `batch=4`, SGD `lr=0.005` (`avg loss: 0.1748 → 0.0578`).
3. **Approach 3 — YOLOv8s (Improved)**: Larger 1-stage detector (`11.1M` params), `imgsz=416`, `lr0=0.001`, `cos_lr=True`, gentle MRI-safe augmentations (`fliplr=0.5`, `degrees=10`, `scale=0.2`), `mosaic=0.0` (EarlyStopping at epoch 16, best epoch 6).

### Validation Split (`Patient 24`, 264 images — used for model selection)
| Model | Precision | Recall | mAP@50 | mAP@50:95 | Mean IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`YOLOv8n (Baseline)`** *(selected)* | **0.5739** | **0.2500** | **0.2075** | **0.0674** | 0.6668 |
| `YOLOv8s (Improved)` | 0.5283 | 0.1061 | 0.1005 | 0.0229 | 0.6025 |
| `Faster R-CNN (ResNet50-FPN)` | 0.2326 | 0.0758 | — | — | **0.6863** |

### Independent Test Split (`Patients 25 & 5`, 280 images — final evaluation)
| Model | Precision | Recall | mAP@50 | mAP@50:95 | Mean IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n (Baseline)` | 0.3247 | 0.3165 | 0.1135 | 0.0284 | **0.6460** |
| **`YOLOv8s (Improved)`** | **0.4915** | 0.3921 | **0.2543** | **0.0542** | 0.6160 |
| `Faster R-CNN (ResNet50-FPN)` | 0.3545 | **0.5612** | — | — | 0.6407 |

*(YOLO `Precision / Recall / mAP` from `06_evaluate.py` at `conf=0.25, iou=0.50`; `Mean IoU` on matched TP boxes from `07_error_and_threshold_analysis.py`.)*

### Confidence & IoU Threshold Study (`val`, `YOLOv8n Baseline`)
| `conf` | `IoU` | Precision | Recall | Mean IoU | TP | FP | FN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10` | `0.30` | 0.3871 | **0.6818** | 0.5593 | 180 | 285 | 84 |
| `0.10` | `0.50` | 0.2495 | 0.4394 | 0.6491 | 116 | 349 | 148 |
| `0.10` | `0.70` | 0.0860 | 0.1515 | **0.7588** | 40 | 425 | 224 |
| `0.25` | `0.30` | **0.4218** | 0.3371 | 0.5927 | 89 | 122 | 175 |
| `0.25` | `0.50` | 0.3033 | 0.2424 | 0.6668 | 64 | 147 | 200 |
| `0.25` | `0.70` | 0.1280 | 0.1023 | 0.7538 | 27 | 184 | 237 |
| `0.50` | `0.50` | 0.3333 | 0.0114 | 0.7079 | 3 | 6 | 261 |

### Key Findings & Limitations
- **Model selection**: Following the evaluation protocol, **`YOLOv8n (Baseline)`** was selected on **`val`** (`mAP@50 = 0.2075`).
- **Inter-patient variance**: On **`test`**, `YOLOv8s (Improved)` outperformed `YOLOv8n` (`mAP@50 = 0.2543` vs `0.1135`) and `Faster R-CNN` achieved the highest Recall (`0.5612`). With only **9 patients** (`val` = 1, `test` = 2), results vary noticeably across unseen patients.
- **Threshold sensitivity**: Lowering `conf` from `0.25` to `0.10` nearly doubled Recall on `val` (`0.2424 → 0.4394` at `IoU=0.50`), whereas `conf=0.50` missed nearly all lesions (`FN=261/264`).
- **Ground Truth limitations**: Only **2 / 2,041** slices are labeled without a lesion (`ACR5_25_W0_10`, `ACR5_25_W0_11`), and student annotations are candidate educational references that require expert validation prior to any clinical use.

## How to Run

```powershell
# 1. Activate environment
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. Data exploration, QC & split
python scripts/01_explore_data.py
python scripts/02_validate_annotations.py
python scripts/03_split_by_patient.py

# 3. Train the 3 approaches
python scripts/04_train_yolo.py --mode baseline --epochs 30
python scripts/04_train_yolo.py --mode improved --epochs 30
python scripts/05_train_faster_rcnn.py --epochs 10 --batch 4

# 4. Evaluate & compare
python scripts/06_evaluate.py --split val
python scripts/06_evaluate.py --split test
python scripts/07_error_and_threshold_analysis.py

# 5. Launch interactive Gradio demo
python app/app.py
```

## Confidentiality
Medical images, YOLO label files, and native CVAT exports are excluded via `.gitignore` and must never be pushed to a public repository.

---

## Author

**Islem Ben Ameur**  
*Data Science & AI Engineer*

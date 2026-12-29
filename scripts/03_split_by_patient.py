"""
03_split_by_patient.py
Train / Validation / Test split BY ANONYMIZED PATIENT (prevents Data Leakage).

All slices and all 8 dynamic phases (W0 to W7) of a patient stay in the same split.
"""

import csv
import os
import shutil
from collections import Counter

IMAGES_DIR = "Groupe_02_ACR5/images"
LABELS_DIR = "Groupe_02_ACR5/labels"
CSV_PATH = "Groupe_02_ACR5/annotations.csv"
SPLIT_DIR = "Groupe_02_ACR5/split"

# Balanced patient-level split across the 9 patients (~73% / ~13% / ~14%)
PATIENT_SPLIT = {
    "train": ["23", "9", "4", "19", "3", "1"],
    "val":   ["24"],
    "test":  ["25", "5"],
}


def get_split_for_patient(pid):
    for split_name, pids in PATIENT_SPLIT.items():
        if str(pid) in pids:
            return split_name
    raise ValueError(f"Patient {pid} is not assigned to any split!")


def main():
    # Safety check: make sure no patient appears in two splits
    seen = set()
    for split_name, pids in PATIENT_SPLIT.items():
        for pid in pids:
            if pid in seen:
                raise ValueError(f"DATA LEAKAGE: patient {pid} is in multiple splits!")
            seen.add(pid)

    # Create output folders
    for split_name in ["train", "val", "test"]:
        os.makedirs(os.path.join(SPLIT_DIR, split_name, "images"), exist_ok=True)
        os.makedirs(os.path.join(SPLIT_DIR, split_name, "labels"), exist_ok=True)

    with open(CSV_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    split_images = Counter()
    split_boxes = Counter()
    split_empty = Counter()
    copied_labels = 0

    for r in rows:
        split_name = get_split_for_patient(r["patient_id"])
        r["split"] = split_name

        # Copy image
        img_src = os.path.join(IMAGES_DIR, r["filename"])
        img_dst = os.path.join(SPLIT_DIR, split_name, "images", r["filename"])
        shutil.copy2(img_src, img_dst)

        # Copy label
        lbl_src = os.path.join(LABELS_DIR, r["label_file"])
        lbl_dst = os.path.join(SPLIT_DIR, split_name, "labels", r["label_file"])
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, lbl_dst)
            copied_labels += 1

        split_images[split_name] += 1
        n_boxes = int(r["num_boxes"] or 0)
        split_boxes[split_name] += n_boxes
        if n_boxes == 0:
            split_empty[split_name] += 1

    # Save updated 'split' column to annotations.csv
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = sum(split_images.values())
    print("=== Patient-Level Split Summary (No Data Leakage) ===")
    for s in ["train", "val", "test"]:
        n = split_images[s]
        pct = 100 * n / total if total else 0
        print(
            f"  {s:<5} : patients={PATIENT_SPLIT[s]} | "
            f"images={n:>4} ({pct:>5.1f}%) | "
            f"boxes={split_boxes[s]:>4} | no_lesion={split_empty[s]:>2}"
        )

    print(f"\nLabels copied : {copied_labels} / {total}")
    print(f"Split folder  : {SPLIT_DIR}/")


if __name__ == "__main__":
    main()

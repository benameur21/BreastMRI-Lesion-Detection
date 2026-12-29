import csv
from collections import Counter, defaultdict

CSV_PATH = "Groupe_02_ACR5/annotations.csv"


def main():
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("=== ACR5 Dataset Exploration (Group 02) ===")
    print(f"Total images      : {len(rows)}")

    categories = Counter(r["acr_category"] for r in rows)
    phases = Counter(r["phase"] for r in rows)
    dimensions = Counter(f"{r['width']}x{r['height']}" for r in rows)
    channels = Counter(r["channels"] for r in rows)
    patients = Counter(r["patient_id"] for r in rows)

    print(f"Categories        : {dict(categories)}")
    print(f"Channels (1=gray) : {dict(channels)}")
    print(f"Dimensions (WxH)  : {dict(dimensions)}")
    print(f"Phases            : {dict(sorted(phases.items()))}")
    print(f"Unique patients   : {len(patients)}")

    # Table of slice counts per patient and phase
    by_patient_phase = defaultdict(Counter)
    for r in rows:
        by_patient_phase[r["patient_id"]][r["phase"]] += 1

    print("\nSlices per patient and phase:")
    header = "Patient  | Total | " + " ".join(f" W{i}" for i in range(8))
    print(header)
    print("-" * len(header))
    for pid in sorted(patients.keys(), key=int):
        counts = " ".join(f"{by_patient_phase[pid][f'W{i}']:>3}" for i in range(8))
        print(f"  {pid:>4}   |  {patients[pid]:>3}  | {counts}")

    # Check for slice-count anomalies across phases
    print("\nSlice-count anomaly check:")
    found_anomaly = False
    for pid in sorted(patients.keys(), key=int):
        vals = set(by_patient_phase[pid][f"W{i}"] for i in range(8))
        if len(vals) > 1:
            found_anomaly = True
            print(f"  Warning patient {pid}: variable counts {dict(sorted(by_patient_phase[pid].items()))}")
    if not found_anomaly:
        print("  No anomalies detected.")


if __name__ == "__main__":
    main()

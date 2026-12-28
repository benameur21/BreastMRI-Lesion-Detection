import csv
from collections import Counter, defaultdict

CSV_PATH = "Groupe_02_ACR5/annotations.csv"


def main():
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"=== Exploration ACR5 (Groupe 02) ===")
    print(f"Nombre total d'images : {len(rows)}")

    categories = Counter(r["acr_category"] for r in rows)
    phases = Counter(r["phase"] for r in rows)
    dimensions = Counter(f"{r['width']}x{r['height']}" for r in rows)
    channels = Counter(r["channels"] for r in rows)
    patients = Counter(r["patient_id"] for r in rows)

    print(f"Categories            : {dict(categories)}")
    print(f"Canaux (1=gris)       : {dict(channels)}")
    print(f"Dimensions (LxH)      : {dict(dimensions)}")
    print(f"Phases                : {dict(sorted(phases.items()))}")
    print(f"Patientes uniques     : {len(patients)}")

    # Tableau des coupes par patiente et par phase
    by_patient_phase = defaultdict(Counter)
    for r in rows:
        by_patient_phase[r["patient_id"]][r["phase"]] += 1

    print("\nCoupes par patiente et par phase :")
    header = "Patiente | Total | " + " ".join(f" W{i}" for i in range(8))
    print(header)
    print("-" * len(header))
    for pid in sorted(patients.keys(), key=int):
        counts = " ".join(f"{by_patient_phase[pid][f'W{i}']:>3}" for i in range(8))
        print(f"  {pid:>4}   |  {patients[pid]:>3}  | {counts}")

    # Verification rapide des anomalies (nombre de coupes different entre phases)
    print("\nVerification des anomalies de coupes :")
    found_anomaly = False
    for pid in sorted(patients.keys(), key=int):
        vals = set(by_patient_phase[pid][f"W{i}"] for i in range(8))
        if len(vals) > 1:
            found_anomaly = True
            print(f"  Attention patiente {pid} : nombres variables {dict(sorted(by_patient_phase[pid].items()))}")
    if not found_anomaly:
        print("  Aucune anomalie detectee.")


if __name__ == "__main__":
    main()

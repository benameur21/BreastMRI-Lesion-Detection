import csv
import os
import random

IMAGES_DIR = "Groupe_02_ACR5/images"
LABELS_DIR = "Groupe_02_ACR5/labels"
OVERLAYS_DIR = "Groupe_02_ACR5/overlays"
CSV_PATH = "Groupe_02_ACR5/annotations.csv"
ALLOWED_CLASS_ID = 0
MAX_OVERLAYS = 15


def validate_label_file(label_path):
    """Retourne (liste_de_boites, liste_d_erreurs) pour un fichier YOLO."""
    boxes = []
    errors = []

    with open(label_path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line_num, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"Ligne {line_num} : attendu 5 valeurs, recu {len(parts)}")
            continue

        try:
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"Ligne {line_num} : valeurs numeriques invalides ({line})")
            continue

        if cls_id != ALLOWED_CLASS_ID:
            errors.append(f"Ligne {line_num} : class_id={cls_id} invalide (attendu {ALLOWED_CLASS_ID})")

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            errors.append(f"Ligne {line_num} : centre hors [0,1] ({xc}, {yc})")

        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"Ligne {line_num} : largeur/hauteur invalide ({w}, {h})")

        # Verifier que la boite ne depasse pas les bords de l'image
        eps = 1e-4
        x1, y1 = xc - w / 2, yc - h / 2
        x2, y2 = xc + w / 2, yc + h / 2
        if x1 < -eps or y1 < -eps or x2 > 1.0 + eps or y2 > 1.0 + eps:
            errors.append(f"Ligne {line_num} : boite depasse l'image ([{x1:.3f}, {y1:.3f}, {x2:.3f}, {y2:.3f}])")

        boxes.append((cls_id, xc, yc, w, h))

    return boxes, errors


def draw_overlays(images_with_boxes):
    """Dessine les boites sur quelques images pour controle visuel."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("\nInfo : Pillow non installe -> generation des overlays ignoree (pip install pillow).")
        return

    os.makedirs(OVERLAYS_DIR, exist_ok=True)
    sample = images_with_boxes[:MAX_OVERLAYS]
    if len(images_with_boxes) > MAX_OVERLAYS:
        random.seed(42)
        sample = random.sample(images_with_boxes, MAX_OVERLAYS)

    for img_name, boxes in sample:
        img_path = os.path.join(IMAGES_DIR, img_name)
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        W, H = img.size

        for _, xc, yc, w, h in boxes:
            x1 = (xc - w / 2) * W
            y1 = (yc - h / 2) * H
            x2 = (xc + w / 2) * W
            y2 = (yc + h / 2) * H
            draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
            draw.text((max(0, x1), max(0, y1 - 12)), "lesion", fill="red")

        img.save(os.path.join(OVERLAYS_DIR, f"overlay_{img_name}"))

    print(f"\nOverlays generes : {len(sample)} images dans {OVERLAYS_DIR}/")


def main():
    image_files = sorted(f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(".jpg"))
    label_files = sorted(f for f in os.listdir(LABELS_DIR) if f.lower().endswith(".txt"))

    missing_labels = 0
    empty_labels = 0
    non_empty_labels = 0
    total_boxes = 0
    all_errors = []
    images_with_boxes = []
    status_by_image = {}

    for img_name in image_files:
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(LABELS_DIR, label_name)

        if not os.path.exists(label_path):
            missing_labels += 1
            status_by_image[img_name] = ("label_manquant", 0)
            continue

        boxes, errors = validate_label_file(label_path)
        for err in errors:
            all_errors.append(f"{label_name} -> {err}")

        if len(boxes) == 0:
            empty_labels += 1
            status_by_image[img_name] = ("sans_lesion", 0)
        else:
            non_empty_labels += 1
            total_boxes += len(boxes)
            images_with_boxes.append((img_name, boxes))
            status_by_image[img_name] = ("avec_lesion", len(boxes))

    # Labels orphelins (sans image correspondante)
    image_stems = {os.path.splitext(f)[0] for f in image_files}
    orphan_labels = [f for f in label_files if os.path.splitext(f)[0] not in image_stems]

    print("=== Controle qualite des annotations (Groupe 02 - ACR5) ===")
    print(f"Images trouvees          : {len(image_files)}")
    print(f"Labels trouves           : {len(label_files)}")
    print(f"Labels manquants         : {missing_labels}")
    print(f"Labels orphelins         : {len(orphan_labels)}")
    print(f"Images avec lesion(s)    : {non_empty_labels}")
    print(f"Images sans lesion       : {empty_labels}")
    print(f"Nombre total de boites   : {total_boxes}")
    print(f"Erreurs de format/bornes : {len(all_errors)}")

    if all_errors:
        print("\nExemples d'erreurs detectees :")
        for err in all_errors[:20]:
            print(f"  - {err}")

    if orphan_labels:
        print("\nExemples de labels orphelins :", orphan_labels[:10])

    # Mise a jour de annotations.csv
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)

        for r in rows:
            status, n_boxes = status_by_image.get(r["filename"], ("inconnu", 0))
            r["annotation_status"] = status
            r["num_boxes"] = str(n_boxes)

        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nannotations.csv mis a jour.")

    # Generation des overlays si des boites existent
    if images_with_boxes:
        draw_overlays(images_with_boxes)
    else:
        print("\nAucune boite annotee pour l'instant (exportez vos labels CVAT dans Groupe_02_ACR5/labels/).")


if __name__ == "__main__":
    main()

import argparse
import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

SPLIT_DIR = "Groupe_02_ACR5/split"
MODEL_OUT = "models/faster_rcnn_best.pth"


class BreastMRIDataset(Dataset):
    """Simple PyTorch Dataset that reads YOLO-format bounding boxes."""

    def __init__(self, split="train"):
        self.img_dir = os.path.join(SPLIT_DIR, split, "images")
        self.lbl_dir = os.path.join(SPLIT_DIR, split, "labels")
        self.images = sorted(
            f for f in os.listdir(self.img_dir) if f.lower().endswith(".jpg")
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        lbl_path = os.path.join(self.lbl_dir, os.path.splitext(img_name)[0] + ".txt")

        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, xc, yc, w, h = map(float, parts)
                    x1 = max(0.0, (xc - w / 2) * W)
                    y1 = max(0.0, (yc - h / 2) * H)
                    x2 = min(float(W), (xc + w / 2) * W)
                    y2 = min(float(H), (yc + h / 2) * H)
                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])

        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            # Class 1 = lesion (class 0 is reserved for background in Faster R-CNN)
            labels_tensor = torch.ones((len(boxes),), dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
        }
        return F.to_tensor(img), target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model():
    """Load pretrained Faster R-CNN and replace the head for 2 classes (background + lesion)."""
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = BreastMRIDataset("train")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_fn
    )

    model = build_model().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0005
    )

    os.makedirs("models", exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch:02d}/{args.epochs} - Avg loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), MODEL_OUT)

    print(f"\nBest Faster R-CNN model saved to: {MODEL_OUT}")


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# Exact 4 required classes from Project-9 specification
CLASSES = ["Screwdriver", "Pliers", "Adjustable wrench", "Hammer"]
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 1e-3

DATA_DIR = Path("dataset")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def center_crop_square(img: Image.Image) -> Image.Image:
    """Consistent single-tool center crop before resizing (identical in training & inference)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


# Training-only augmentation; validation and test remain clean and deterministic
train_transform = transforms.Compose([
    transforms.Lambda(center_crop_square),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

eval_transform = transforms.Compose([
    transforms.Lambda(center_crop_square),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


class FixedOrderImageFolder(datasets.ImageFolder):
    """Enforces the exact fixed class order regardless of filesystem sorting."""

    def find_classes(self, directory):
        for cls_name in CLASSES:
            cls_path = Path(directory) / cls_name
            if not cls_path.is_dir():
                raise FileNotFoundError(f"Missing required class folder: {cls_path}")
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
        return CLASSES, class_to_idx


def build_model(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = FixedOrderImageFolder(DATA_DIR / "train", transform=train_transform)
    val_ds = FixedOrderImageFolder(DATA_DIR / "val", transform=eval_transform)
    test_ds = FixedOrderImageFolder(DATA_DIR / "test", transform=eval_transform)

    print(f"Sample counts -> Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    model_path = ARTIFACTS_DIR / "tool_classifier.pth"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / max(len(train_ds), 1)

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.numpy())

        val_acc = accuracy_score(val_targets, val_preds) if val_targets else 0.0
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)

    # Save exact label mapping and preprocessing settings
    config = {
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "mean": MEAN,
        "std": STD,
        "crop_mode": "center_square",
        "architecture": "mobilenet_v2",
    }
    with open(ARTIFACTS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Load best checkpoint and export web_weights.json for index.html
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    head_layer = model.classifier[1]
    web_payload = {
        "config": config,
        "head_weight": head_layer.weight.detach().cpu().numpy().tolist(),
        "head_bias": head_layer.bias.detach().cpu().numpy().tolist(),
    }
    with open(ARTIFACTS_DIR / "web_weights.json", "w", encoding="utf-8") as f:
        json.dump(web_payload, f)
    print(f"Saved web weights to {ARTIFACTS_DIR / 'web_weights.json'}")

    # Evaluate on untouched held-out test set
    print("\n--- Held-Out Test Set Evaluation ---")
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    overall_acc = accuracy_score(y_true, y_pred)
    print(f"Overall Test Accuracy: {overall_acc:.4f}\n")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix (Held-Out Test Set)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    print(f"Saved model to {model_path} and confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
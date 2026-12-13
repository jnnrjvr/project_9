import csv
import hashlib
import json
from collections import defaultdict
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
    precision_recall_fscore_support,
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


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ["train", "val", "test"]


def check_dataset():
    """Steps 2-4: inventory, corrupt-file check and leakage check (identical files across splits).

    Optional: dataset/specimens.csv with columns  file,specimen_id,source
    (file = path relative to dataset/, e.g. train/Hammer/img01.jpg). When present it is used to
    count independent physical tools per class and to verify that no specimen appears in two splits.
    """
    counts = {sp: {c: 0 for c in CLASSES} for sp in SPLITS}
    hashes = defaultdict(list)
    corrupt = []
    for sp in SPLITS:
        for cls in CLASSES:
            for path in sorted((DATA_DIR / sp / cls).rglob("*")):
                if path.suffix.lower() not in IMAGE_TYPES:
                    continue
                try:
                    with Image.open(path) as im:
                        im.verify()
                except Exception:
                    corrupt.append(str(path))
                    continue
                counts[sp][cls] += 1
                hashes[hashlib.sha1(path.read_bytes()).hexdigest()].append(str(path))

    print("\n--- Dataset inventory (usable images per class) ---")
    print(f"{'Class':<20}" + "".join(f"{sp:>8}" for sp in SPLITS) + f"{'total':>8}")
    for cls in CLASSES:
        row = [counts[sp][cls] for sp in SPLITS]
        print(f"{cls:<20}" + "".join(f"{n:>8}" for n in row) + f"{sum(row):>8}")
        if min(row) == 0:
            raise SystemExit(f"Feasibility check failed: class '{cls}' has no images in some split.")

    problems = []
    if corrupt:
        problems.append(f"{len(corrupt)} unreadable image(s): {corrupt}")
    dupes = [v for v in hashes.values() if len(v) > 1]
    cross = [v for v in dupes if len({Path(f).parts[-3] for f in v}) > 1]
    if cross:
        problems.append(f"{len(cross)} identical image(s) appear in more than one split (leakage): {cross[:5]}")
    elif dupes:
        problems.append(f"{len(dupes)} duplicate image(s) inside one split: {dupes[:5]}")

    specimens = {}
    spec_file = DATA_DIR / "specimens.csv"
    if spec_file.exists():
        by_spec = defaultdict(set)
        per_class = {c: set() for c in CLASSES}
        with open(spec_file, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                parts = Path(row["file"]).parts
                by_spec[row["specimen_id"]].add(parts[0])
                per_class[parts[1]].add(row["specimen_id"])
        leaked = [sid for sid, sp in by_spec.items() if len(sp) > 1]
        if leaked:
            problems.append(f"specimen(s) shared between splits (leakage): {leaked[:10]}")
        specimens = {c: len(v) for c, v in per_class.items()}
        print("Independent specimens per class:", specimens)
    else:
        print("Note: dataset/specimens.csv not found - add it (file,specimen_id,source) to record "
              "specimen IDs and prove that no physical tool is shared between splits.")

    for msg in problems:
        print("WARNING:", msg)
    print("Leakage / quality check:", "PROBLEMS FOUND" if problems else "passed")
    with open(ARTIFACTS_DIR / "dataset_inventory.json", "w", encoding="utf-8") as f:
        json.dump({"counts": counts, "independent_specimens": specimens, "problems": problems}, f, indent=2)


def save_prepared_samples(dataset, path, n=8):
    """Step 3: show prepared (cropped / resized) samples and print the feature shape."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    step = max(len(dataset) // n, 1)
    picks = list(range(0, len(dataset), step))[:n]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), picks):
        tensor, label = dataset[i]
        ax.imshow((tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(CLASSES[label], fontsize=9)
    if picks:
        print(f"Feature shape check: {tuple(dataset[picks[0]][0].shape)} (channels, height, width)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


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

    check_dataset()

    train_ds = FixedOrderImageFolder(DATA_DIR / "train", transform=train_transform)
    val_ds = FixedOrderImageFolder(DATA_DIR / "val", transform=eval_transform)
    test_ds = FixedOrderImageFolder(DATA_DIR / "test", transform=eval_transform)

    print(f"Sample counts -> Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    save_prepared_samples(
        FixedOrderImageFolder(DATA_DIR / "train", transform=eval_transform),
        ARTIFACTS_DIR / "prepared_samples.png",
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    history = {"train_loss": [], "val_acc": []}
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
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)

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

    # Training evidence (saved plots may be shown in the live demo; never retrain live)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
    ax1.plot(range(1, EPOCHS + 1), history["train_loss"], marker="o")
    ax1.set(title="Training loss", xlabel="Epoch")
    ax2.plot(range(1, EPOCHS + 1), history["val_acc"], marker="o", color="tab:green")
    ax2.set(title="Validation accuracy", xlabel="Epoch", ylim=(0, 1.05))
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "training_curves.png", dpi=200)
    plt.close(fig)

    # Reload the best checkpoint (selected on validation data only)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Evaluate on untouched held-out test set
    print("\n--- Held-Out Test Set Evaluation ---")
    y_true, y_pred, y_conf = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1)
            conf, preds = probs.max(dim=1)
            y_pred.extend(preds.cpu().numpy())
            y_conf.extend(conf.cpu().numpy())
            y_true.extend(labels.numpy())

    overall_acc = accuracy_score(y_true, y_pred)
    print(f"Overall Test Accuracy: {overall_acc:.4f}\n")
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0,
    )
    print(report)
    print("Test items per class:", {c: y_true.count(i) for i, c in enumerate(CLASSES)})

    # One predicted label per evaluated image, with the actual label (Section I)
    wrong = []
    with open(ARTIFACTS_DIR / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "actual", "predicted", "confidence", "correct"])
        for (path, _), t, p, c in zip(test_ds.samples, y_true, y_pred, y_conf):
            writer.writerow([path, CLASSES[t], CLASSES[p], f"{c:.4f}", t == p])
            if t != p:
                wrong.append(f"{Path(path).name}: actual {CLASSES[t]} -> predicted {CLASSES[p]} ({c:.0%})")
    print(f"Misclassified test images ({len(wrong)}):")
    for line in wrong or ["none - do not claim this guarantees real-world accuracy"]:
        print("  ", line)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0
    )
    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": overall_acc,
            "macro_precision": prec,
            "macro_recall": rec,
            "macro_f1": f1,
            "test_items_per_class": {c: y_true.count(i) for i, c in enumerate(CLASSES)},
            "misclassified": wrong,
        }, f, indent=2)
    (ARTIFACTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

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
    print("Evidence saved in artifacts/: metrics.json, classification_report.txt, "
          "test_predictions.csv, training_curves.png, prepared_samples.png, dataset_inventory.json")


if __name__ == "__main__":
    main()
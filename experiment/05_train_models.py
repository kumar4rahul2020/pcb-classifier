#!/usr/bin/env python3
"""
05_train_models.py

Fine-tunes five deep learning architectures on the curated PCB dataset:
    ResNet-50 | VGG-16 | EfficientNet-B0 | MobileNetV3-Small | ViT-B/16

Each model starts from ImageNet pretrained weights and is fine-tuned
end-to-end on the three-category PCB classification task.

Class imbalance (Conductor_Anomaly >> others) is handled via
weighted loss function computed from training set distribution.

Usage:
    # Train all five models sequentially:
    python3 experiment/05_train_models.py

    # Train a single model:
    python3 experiment/05_train_models.py --model resnet50

    # Quick smoke test (3 epochs, small batch):
    python3 experiment/05_train_models.py --smoke-test

Output:
    experiment/models/{model_name}/best.pt        best checkpoint
    experiment/models/{model_name}/train_log.csv  per-epoch metrics
    experiment/models/training_summary.csv        final results for all models
"""

import argparse
import csv
import time
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

# ── Configuration ──────────────────────────────────────────────────────────────

BASE       = Path("/Users/rahul/Desktop/PCB Classifier")
DATA_DIR   = BASE / "experiment" / "dataset"
MODELS_DIR = BASE / "experiment" / "models"

CATEGORIES = ["Conductor_Anomaly", "Particulate", "Physical_Damage"]  # sorted = ImageFolder order
NUM_CLASSES = 3
IMG_SIZE    = 224
BATCH_SIZE  = 32
MAX_EPOCHS  = 30
PATIENCE    = 5       # early stopping
LR          = 1e-4
WEIGHT_DECAY = 1e-4

# Detect best available device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# ── Model Definitions ──────────────────────────────────────────────────────────

def build_model(name: str) -> nn.Module:
    """Load pretrained model and replace final classifier for NUM_CLASSES."""
    if name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    elif name == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        model.classifier[6] = nn.Linear(4096, NUM_CLASSES)

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    elif name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)

    elif name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)

    else:
        raise ValueError(f"Unknown model: {name}")

    return model


ALL_MODELS = ["resnet50", "vgg16", "efficientnet_b0", "mobilenet_v3_small", "vit_b_16"]

MODEL_DISPLAY = {
    "resnet50":          "ResNet-50",
    "vgg16":             "VGG-16",
    "efficientnet_b0":   "EfficientNet-B0",
    "mobilenet_v3_small":"MobileNetV3-Small",
    "vit_b_16":          "ViT-B/16",
}

# ── Data Loading ───────────────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def make_loaders(smoke_test=False):
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_transforms)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=val_transforms)

    # Class weights for imbalanced training set
    label_counts = Counter(train_ds.targets)
    total = sum(label_counts.values())
    class_weights = torch.tensor(
        [total / label_counts[i] for i in range(NUM_CLASSES)], dtype=torch.float
    ).to(DEVICE)

    # Weighted sampler so each batch is roughly balanced
    sample_weights = [1.0 / label_counts[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    bs = 8 if smoke_test else BATCH_SIZE

    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                              num_workers=0, pin_memory=False)

    print(f"  Classes: {train_ds.classes}")
    print(f"  Train: {len(train_ds)} images  |  Val: {len(val_ds)} images")
    print(f"  Class counts (train): { {train_ds.classes[i]: label_counts[i] for i in range(NUM_CLASSES)} }")
    print(f"  Device: {DEVICE}")

    return train_loader, val_loader, class_weights, train_ds.classes


# ── Training Loop ──────────────────────────────────────────────────────────────

def train_one_model(model_name, train_loader, val_loader, class_weights,
                    smoke_test=False):
    display = MODEL_DISPLAY[model_name]
    print(f"\n{'='*60}")
    print(f"  Training {display}")
    print(f"{'='*60}")

    model = build_model(model_name).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters: {n_params:.1f}M")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    max_epochs = 3 if smoke_test else MAX_EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    out_dir = MODELS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.csv"

    best_val_acc = 0.0
    epochs_no_improve = 0
    log_rows = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()

        # ── Train ──
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss  += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += images.size(0)

        scheduler.step()

        # ── Validate ──
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss    += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += images.size(0)

        t_loss  = train_loss / train_total
        t_acc   = train_correct / train_total * 100
        v_loss  = val_loss / val_total
        v_acc   = val_correct / val_total * 100
        elapsed = time.time() - t0

        marker = ""
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), out_dir / "best.pt")
            marker = " ← best"
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(f"  Epoch {epoch:>2}/{max_epochs}  "
              f"train_loss={t_loss:.4f} train_acc={t_acc:.1f}%  "
              f"val_loss={v_loss:.4f} val_acc={v_acc:.1f}%  "
              f"({elapsed:.0f}s){marker}")

        log_rows.append({
            "epoch": epoch, "model": model_name,
            "train_loss": f"{t_loss:.4f}", "train_acc": f"{t_acc:.2f}",
            "val_loss":   f"{v_loss:.4f}", "val_acc":   f"{v_acc:.2f}",
            "elapsed_s":  f"{elapsed:.1f}",
        })

        if not smoke_test and epochs_no_improve >= PATIENCE:
            print(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    # Save training log
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"  Best val accuracy: {best_val_acc:.2f}%")
    print(f"  Model saved → {out_dir / 'best.pt'}")
    print(f"  Log saved   → {log_path}")

    return {
        "model":         model_name,
        "display_name":  display,
        "best_val_acc":  f"{best_val_acc:.2f}",
        "n_params_M":    f"{n_params:.1f}",
        "epochs_trained": len(log_rows),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      choices=ALL_MODELS,
                        help="Train a single model (default: all)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="3 epochs only, batch size 8 — verify setup")
    args = parser.parse_args()

    models_to_train = [args.model] if args.model else ALL_MODELS

    print("=" * 60)
    print("  PCB Classifier — Model Training")
    print(f"  Models: {', '.join(MODEL_DISPLAY[m] for m in models_to_train)}")
    if args.smoke_test:
        print("  Mode: SMOKE TEST (3 epochs)")
    print("=" * 60)

    train_loader, val_loader, class_weights, _ = make_loaders(args.smoke_test)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for name in models_to_train:
        result = train_one_model(name, train_loader, val_loader,
                                 class_weights, args.smoke_test)
        summary_rows.append(result)

    # Save summary
    summary_path = MODELS_DIR / "training_summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n{'='*60}")
    print("  Training Complete — Summary")
    print(f"{'='*60}")
    print(f"  {'Model':<22} {'Val Acc':>10} {'Params':>10} {'Epochs':>8}")
    print(f"  {'-'*52}")
    for r in summary_rows:
        print(f"  {r['display_name']:<22} {r['best_val_acc']:>9}% "
              f"{r['n_params_M']:>8}M {r['epochs_trained']:>8}")
    print(f"\n  Summary saved → {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
06_evaluate_models.py

Evaluates all five fine-tuned models on the 300-image eval set.
Computes: Accuracy, Precision, Recall, F1 (per class + macro),
          Confusion Matrix, Inference Time, Parameter Count.

Usage:
    python3 experiment/06_evaluate_models.py

Output:
    experiment/results/model_eval_results.csv     per-image predictions
    experiment/results/model_metrics.csv          summary metrics per model
    experiment/results/confusion_matrices.json    confusion matrices
"""

import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────

BASE       = Path(__file__).parent.parent
MODELS_DIR = BASE / "models"
EVAL_CSV   = BASE / "experiment" / "eval_set.csv"
RESULTS_DIR = BASE / "experiment" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES  = ["Conductor_Anomaly", "Particulate", "Physical_Damage"]
NUM_CLASSES = 3
IMG_SIZE    = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

ALL_MODELS = ["resnet50", "vgg16", "efficientnet_b0", "mobilenet_v3_small", "vit_b_16"]

MODEL_DISPLAY = {
    "resnet50":           "ResNet-50",
    "vgg16":              "VGG-16",
    "efficientnet_b0":    "EfficientNet-B0",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "vit_b_16":           "ViT-B/16",
}

# ── Model Loading ──────────────────────────────────────────────────────────────

def build_model(name):
    if name == "resnet50":
        m = models.resnet50()
        m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif name == "vgg16":
        m = models.vgg16()
        m.classifier[6] = torch.nn.Linear(4096, NUM_CLASSES)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0()
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small()
        m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
    elif name == "vit_b_16":
        m = models.vit_b_16()
        m.heads.head = torch.nn.Linear(m.heads.head.in_features, NUM_CLASSES)
    return m


def load_model(name):
    checkpoint = MODELS_DIR / name / "best.pt"
    m = build_model(name)
    m.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    m.eval()
    return m


def param_count(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    n = NUM_CLASSES
    tp = [0] * n
    fp = [0] * n
    fn = [0] * n

    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    precision, recall, f1 = [], [], []
    for i in range(n):
        p = tp[i] / (tp[i] + fp[i]) if (tp[i] + fp[i]) > 0 else 0.0
        r = tp[i] / (tp[i] + fn[i]) if (tp[i] + fn[i]) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(f)

    accuracy   = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    macro_p    = sum(precision) / n
    macro_r    = sum(recall) / n
    macro_f1   = sum(f1) / n

    # Confusion matrix
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    return {
        "accuracy":   accuracy,
        "macro_f1":   macro_f1,
        "macro_p":    macro_p,
        "macro_r":    macro_r,
        "per_class":  {
            CATEGORIES[i]: {"precision": precision[i], "recall": recall[i], "f1": f1[i]}
            for i in range(n)
        },
        "confusion_matrix": cm,
    }

# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate_model(model_name, eval_records):
    print(f"\n  Evaluating {MODEL_DISPLAY[model_name]}...")
    model   = load_model(model_name)
    n_params = param_count(model)

    y_true, y_pred, per_image_rows = [], [], []
    inference_times = []

    for rec in eval_records:
        img_path = Path(rec["image_path"])
        true_cat = rec["true_category"]
        true_idx = CATEGORIES.index(true_cat)

        img = Image.open(img_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        pred_idx  = probs.argmax().item()
        pred_cat  = CATEGORIES[pred_idx]
        confidence = round(probs[pred_idx].item() * 100, 1)

        y_true.append(true_idx)
        y_pred.append(pred_idx)
        inference_times.append(elapsed_ms)

        per_image_rows.append({
            "model":      model_name,
            "image_path": str(img_path),
            "true":       true_cat,
            "predicted":  pred_cat,
            "confidence": confidence,
            "correct":    "Y" if true_idx == pred_idx else "N",
            "inference_ms": f"{elapsed_ms:.1f}",
        })

    metrics = compute_metrics(y_true, y_pred)
    avg_ms  = sum(inference_times) / len(inference_times)

    print(f"    Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"    Macro F1 : {metrics['macro_f1']*100:.2f}%")
    print(f"    Avg time : {avg_ms:.1f}ms/image")

    return metrics, per_image_rows, avg_ms, n_params

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # Load eval set
    with open(EVAL_CSV) as f:
        eval_records = list(csv.DictReader(f))
    print(f"Loaded {len(eval_records)} eval images")

    all_rows     = []
    summary_rows = []
    confusion    = {}

    for name in ALL_MODELS:
        metrics, rows, avg_ms, n_params = evaluate_model(name, eval_records)
        all_rows.extend(rows)

        confusion[name] = {
            "matrix":     metrics["confusion_matrix"],
            "categories": CATEGORIES,
        }

        summary_rows.append({
            "model":         name,
            "display":       MODEL_DISPLAY[name],
            "accuracy":      f"{metrics['accuracy']*100:.2f}",
            "macro_f1":      f"{metrics['macro_f1']*100:.2f}",
            "macro_precision": f"{metrics['macro_p']*100:.2f}",
            "macro_recall":  f"{metrics['macro_r']*100:.2f}",
            **{
                f"{cat}_f1": f"{metrics['per_class'][cat]['f1']*100:.2f}"
                for cat in CATEGORIES
            },
            **{
                f"{cat}_precision": f"{metrics['per_class'][cat]['precision']*100:.2f}"
                for cat in CATEGORIES
            },
            **{
                f"{cat}_recall": f"{metrics['per_class'][cat]['recall']*100:.2f}"
                for cat in CATEGORIES
            },
            "avg_inference_ms": f"{avg_ms:.1f}",
            "params_M":      f"{n_params:.1f}",
        })

    # Save per-image results
    out_path = RESULTS_DIR / "model_eval_results.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader(); w.writerows(all_rows)

    # Save summary metrics
    metrics_path = RESULTS_DIR / "model_metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        w.writeheader(); w.writerows(summary_rows)

    # Save confusion matrices
    cm_path = RESULTS_DIR / "confusion_matrices.json"
    with open(cm_path, "w") as f:
        json.dump(confusion, f, indent=2)

    # Print final table
    print(f"\n{'='*70}")
    print("  Final Evaluation Results (300-image eval set)")
    print(f"{'='*70}")
    print(f"  {'Model':<22} {'Accuracy':>10} {'Macro F1':>10} {'Params':>8} {'ms/img':>8}")
    print(f"  {'-'*60}")
    for r in sorted(summary_rows, key=lambda x: float(x["macro_f1"]), reverse=True):
        print(f"  {r['display']:<22} {r['accuracy']:>9}%  {r['macro_f1']:>9}%  "
              f"{r['params_M']:>6}M  {r['avg_inference_ms']:>7}ms")
    print(f"\n  Results → {metrics_path}")
    print(f"  Per-image → {out_path}")
    print(f"  Confusion → {cm_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

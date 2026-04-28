#!/usr/bin/env python3
"""
07_analyze_results.py

Generates paper figures from GPT-4o baseline and fine-tuned model results.

Outputs (experiment/results/figures/):
    fig1_accuracy_comparison.png   — Overall + per-category accuracy bar chart
    fig2_efficiency.png            — Accuracy vs params scatter (bubble = inference time)
    fig3_confusion_best.png        — Confusion matrix for best model (ViT-B/16)
    fig4_confusion_gpt4o.png       — Confusion matrix for GPT-4o
    paper_table.txt                — LaTeX table for the paper
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────

BASE        = Path(__file__).parent.parent
RESULTS_DIR = BASE / "experiment" / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

METRICS_CSV   = RESULTS_DIR / "model_metrics.csv"
GPT4O_CSV     = RESULTS_DIR / "vision_ai_results.csv"
CONFUSION_JSON = RESULTS_DIR / "confusion_matrices.json"

CATEGORIES = ["Conductor_Anomaly", "Particulate", "Physical_Damage"]
CAT_LABELS  = ["Conductor\nAnomaly", "Particulate", "Physical\nDamage"]

MODEL_ORDER = ["mobilenet_v3_small", "vgg16", "efficientnet_b0", "resnet50", "vit_b_16"]
MODEL_DISPLAY = {
    "resnet50":           "ResNet-50",
    "vgg16":              "VGG-16",
    "efficientnet_b0":    "EfficientNet-B0",
    "mobilenet_v3_small": "MobileNetV3-S",
    "vit_b_16":           "ViT-B/16",
}

STYLE = {
    "gpt4o":   "#E15759",
    "models":  ["#4E79A7", "#F28E2B", "#59A14F", "#76B7B2", "#B07AA1"],
    "cm_cmap": "Blues",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Load data ──────────────────────────────────────────────────────────────────

def load_model_metrics():
    with open(METRICS_CSV) as f:
        return {r["model"]: r for r in csv.DictReader(f)}

def load_gpt4o_metrics():
    rows = []
    with open(GPT4O_CSV) as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    correct = sum(1 for r in rows if r["correct"] == "Y")

    per_cat = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in rows:
        cat = r["true_category"]
        per_cat[cat]["total"] += 1
        if r["correct"] == "Y":
            per_cat[cat]["correct"] += 1

    # Confusion matrix
    cats = CATEGORIES
    cm = [[0]*3 for _ in range(3)]
    for r in rows:
        ti = cats.index(r["true_category"])
        pi = cats.index(r["predicted_category"]) if r["predicted_category"] in cats else 0
        cm[ti][pi] += 1

    return {
        "accuracy": correct / total * 100,
        "per_cat":  {c: v["correct"] / v["total"] * 100 for c, v in per_cat.items()},
        "cm":       cm,
        "total":    total,
        "correct":  correct,
    }

def load_confusion():
    with open(CONFUSION_JSON) as f:
        return json.load(f)

# ── Figure 1: Accuracy Comparison ─────────────────────────────────────────────

def fig1_accuracy_comparison(metrics, gpt4o):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("GPT-4o vs Fine-Tuned Models — PCB Defect Classification", fontsize=13, fontweight="bold", y=1.01)

    # Left: Overall accuracy
    ax = axes[0]
    all_names  = ["GPT-4o"] + [MODEL_DISPLAY[m] for m in MODEL_ORDER]
    all_accs   = [gpt4o["accuracy"]] + [float(metrics[m]["accuracy"]) for m in MODEL_ORDER]
    colors     = [STYLE["gpt4o"]] + STYLE["models"]

    bars = ax.barh(all_names, all_accs, color=colors, height=0.55, edgecolor="white")
    for bar, val in zip(bars, all_accs):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=10)

    ax.axvline(70, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="70% threshold")
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Overall Accuracy (300-image eval set)", fontsize=11)
    ax.legend(fontsize=9)

    # Right: Per-category accuracy
    ax = axes[1]
    x     = np.arange(len(CATEGORIES))
    width = 0.11
    all_entries = [("GPT-4o", gpt4o["per_cat"], STYLE["gpt4o"])] + \
                  [(MODEL_DISPLAY[m], {c: float(metrics[m][f"{c}_recall"]) for c in CATEGORIES}, col)
                   for m, col in zip(MODEL_ORDER, STYLE["models"])]

    for i, (name, per_cat, col) in enumerate(all_entries):
        vals = [per_cat.get(c, 0) for c in CATEGORIES]
        offset = (i - 3) * width
        ax.bar(x + offset, vals, width, label=name, color=col, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(CAT_LABELS)
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-Category Recall", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    plt.tight_layout()
    out = FIGURES_DIR / "fig1_accuracy_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")

# ── Figure 2: Efficiency Scatter ───────────────────────────────────────────────

def fig2_efficiency(metrics):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Fine-tuned models
    for i, m in enumerate(MODEL_ORDER):
        r   = metrics[m]
        acc = float(r["accuracy"])
        par = float(r["params_M"])
        ms  = float(r["avg_inference_ms"])
        col = STYLE["models"][i]
        ax.scatter(par, acc, s=ms * 4, color=col, alpha=0.85, edgecolors="white", linewidth=1.5, zorder=3)
        ax.annotate(MODEL_DISPLAY[m], (par, acc),
                    textcoords="offset points", xytext=(6, 4), fontsize=9, color=col)

    # GPT-4o as a data point (~1.8T params → 1_800_000M, ~8000ms/image via API)
    gpt_par = 1_800_000
    gpt_acc = 46.7
    gpt_ms  = 8000
    ax.scatter(gpt_par, gpt_acc, s=gpt_ms * 0.06, color=STYLE["gpt4o"],
               alpha=0.85, edgecolors="white", linewidth=1.5, zorder=3, marker="*",
               label="GPT-4o (few-shot)")
    ax.annotate("GPT-4o\n(few-shot)", (gpt_par, gpt_acc),
                textcoords="offset points", xytext=(-55, 6), fontsize=9, color=STYLE["gpt4o"])

    ax.set_xscale("log")
    ax.set_xlabel("Parameter Count (log scale)", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Model Efficiency: Accuracy vs Parameter Count\n(bubble size ∝ inference time, log x-axis)", fontsize=11)
    ax.set_ylim(35, 90)

    # x-axis tick labels
    ax.set_xticks([1, 10, 100, 1_000, 10_000, 1_000_000])
    ax.set_xticklabels(["1M", "10M", "100M", "1B", "10B", "1.8T"])

    # Bubble size legend
    handles = []
    for ms_val, label in [(50, "50ms"), (150, "150ms"), (8000, "~8s (GPT-4o API)")]:
        size = ms_val * 4 if ms_val < 1000 else ms_val * 0.06
        handles.append(plt.scatter([], [], s=size, color="gray", alpha=0.5, label=label))
    ax.legend(handles=handles, fontsize=9, title="Inference time", title_fontsize=9, loc="lower right")

    plt.tight_layout()
    out = FIGURES_DIR / "fig2_efficiency.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")

# ── Figure 3 & 4: Confusion Matrices ──────────────────────────────────────────

def plot_confusion(cm_data, title, filename, total):
    cm  = np.array(cm_data)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_pct, cmap=STYLE["cm_cmap"], vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, label="Recall (%)")

    short = ["Cond.\nAnom.", "Partic.", "Phys.\nDmg"]
    ax.set_xticks(range(3)); ax.set_xticklabels(short)
    ax.set_yticks(range(3)); ax.set_yticklabels(short)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(3):
        for j in range(3):
            color = "white" if cm_pct[i, j] > 60 else "black"
            ax.text(j, i, f"{cm[i,j]}\n({cm_pct[i,j]:.0f}%)",
                    ha="center", va="center", fontsize=9, color=color)

    plt.tight_layout()
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")

# ── LaTeX Table ────────────────────────────────────────────────────────────────

def paper_table(metrics, gpt4o):
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\caption{PCB Defect Classification Results (300-image evaluation set)}")
    lines.append(r"\label{tab:results}")
    lines.append(r"\begin{tabular}{lrrrrrr}")
    lines.append(r"\hline")
    lines.append(r"\textbf{Model} & \textbf{Acc.} & \textbf{F1} & \textbf{Params} & \textbf{ms/img} & \textbf{Cond.An.} & \textbf{Phys.Dmg} \\")
    lines.append(r"\hline")
    lines.append(r"\textit{GPT-4o (few-shot)} & 46.7\% & -- & $\sim$1.8T & $\sim$8000 & 52.0\% & 19.0\% \\")
    lines.append(r"\hline")

    order_display = list(reversed(MODEL_ORDER))
    for m in order_display:
        r   = metrics[m]
        ca  = float(r["Conductor_Anomaly_recall"])
        pd  = float(r["Physical_Damage_recall"])
        lines.append(
            f"{MODEL_DISPLAY[m]} & {float(r['accuracy']):.1f}\\% & {float(r['macro_f1']):.1f}\\% & "
            f"{float(r['params_M']):.1f}M & {float(r['avg_inference_ms']):.0f} & "
            f"{ca:.1f}\\% & {pd:.1f}\\% \\\\"
        )

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    out = RESULTS_DIR / "paper_table.txt"
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved {out.name}")

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n  Generating paper figures...\n")

    metrics = load_model_metrics()
    gpt4o   = load_gpt4o_metrics()
    conf    = load_confusion()

    fig1_accuracy_comparison(metrics, gpt4o)
    fig2_efficiency(metrics)

    # Confusion matrix for all 6 models
    cm_models = [
        ("vit_b_16",           "ViT-B/16",          "81.0%"),
        ("resnet50",           "ResNet-50",          "80.7%"),
        ("efficientnet_b0",    "EfficientNet-B0",    "80.7%"),
        ("vgg16",              "VGG-16",             "79.7%"),
        ("mobilenet_v3_small", "MobileNetV3-Small",  "75.0%"),
    ]
    for i, (key, name, acc) in enumerate(cm_models, start=3):
        plot_confusion(
            conf[key]["matrix"],
            f"{name} Confusion Matrix ({acc})",
            f"fig{i}_confusion_{key}.png",
            300,
        )
    plot_confusion(
        gpt4o["cm"],
        "GPT-4o Confusion Matrix (Few-Shot — 46.7%)",
        "fig8_confusion_gpt4o.png",
        300,
    )

    paper_table(metrics, gpt4o)

    print(f"\n  All figures saved to: {FIGURES_DIR}")
    print(f"\n  Key results for paper:")
    print(f"    GPT-4o accuracy:        {gpt4o['accuracy']:.1f}%")
    print(f"    Best model (ViT-B/16):  {float(metrics['vit_b_16']['accuracy']):.1f}%")
    print(f"    Improvement:            +{float(metrics['vit_b_16']['accuracy']) - gpt4o['accuracy']:.1f}pp")
    print(f"    EfficientNet-B0 F1:     {float(metrics['efficientnet_b0']['macro_f1']):.1f}%  (4.0M params)")


if __name__ == "__main__":
    main()

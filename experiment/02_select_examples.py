#!/usr/bin/env python3
"""
02_select_examples.py

Auto-selects the best few-shot example images per category from the
training set. Used in the Vision AI baseline prompt (Phase 1).

Selection criteria (automated, in priority order):
    1. Images from the training split only
    2. Highest image sharpness (Laplacian variance)
    3. One image per original source label (maximises visual diversity)

Output:
    experiment/examples/{category}/   top N example images per category
    experiment/examples_manifest.csv  record of selected examples
"""

import csv
import shutil
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── Configuration ──────────────────────────────────────────────────────────────

BASE          = Path("/Users/rahul/Desktop/PCB Classifier")
MANIFEST      = BASE / "experiment" / "manifest.csv"
EXAMPLES_DIR  = BASE / "experiment" / "examples"
EXAMPLES_CSV  = BASE / "experiment" / "examples_manifest.csv"

N_PER_CATEGORY = 5   # Number of example images per category

CATEGORIES = ["Particulate", "Physical_Damage", "Conductor_Anomaly"]

# ── Sharpness Score ────────────────────────────────────────────────────────────

def sharpness(img_path: Path) -> float:
    """
    Laplacian variance — higher = sharper image.
    Returns 0.0 if image cannot be read.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


# ── Main ───────────────────────────────────────────────────────────────────────

def load_manifest():
    records = []
    with open(MANIFEST, newline="") as f:
        for row in csv.DictReader(f):
            records.append(row)
    return records


def select_examples(records):
    """
    For each category, score all training images by sharpness.
    Select top N, prioritising one image per original source label
    to maximise visual diversity across the examples.
    """
    # Group train images by category
    by_cat = defaultdict(list)
    for r in records:
        if r["split"] == "train":
            by_cat[r["category"]].append(r)

    selected = {}

    for cat in CATEGORIES:
        candidates = by_cat[cat]
        print(f"\n  {cat}: scoring {len(candidates)} candidates ...")

        # Score each image
        scored = []
        for r in candidates:
            p = Path(r["dest_path"])
            if not p.exists():
                continue
            score = sharpness(p)
            scored.append((score, r))

        # Sort by sharpness descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Pick top N prioritising diversity across original labels
        seen_labels = set()
        picks = []
        # First pass: one per original label
        for score, r in scored:
            if r["original_label"] not in seen_labels:
                picks.append((score, r))
                seen_labels.add(r["original_label"])
            if len(picks) >= N_PER_CATEGORY:
                break

        # Second pass: fill remaining slots from top scorers
        if len(picks) < N_PER_CATEGORY:
            for score, r in scored:
                if r not in [p[1] for p in picks]:
                    picks.append((score, r))
                if len(picks) >= N_PER_CATEGORY:
                    break

        selected[cat] = picks
        print(f"  Selected {len(picks)} examples:")
        for score, r in picks:
            print(f"    sharpness={score:7.1f}  label={r['original_label']:<25} {Path(r['dest_path']).name}")

    return selected


def copy_examples(selected):
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for cat, picks in selected.items():
        cat_dir = EXAMPLES_DIR / cat
        cat_dir.mkdir(exist_ok=True)

        for i, (score, r) in enumerate(picks):
            src = Path(r["dest_path"])
            dest = cat_dir / f"example_{i+1:02d}_{src.name}"
            shutil.copy2(src, dest)

            rows.append({
                "example_path": str(dest),
                "category": cat,
                "original_label": r["original_label"],
                "source": r["source"],
                "sharpness_score": f"{score:.2f}",
            })

    with open(EXAMPLES_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["example_path", "category", "original_label", "source", "sharpness_score"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  Examples saved → {EXAMPLES_DIR}")
    print(f"  Examples manifest → {EXAMPLES_CSV}")
    return rows


if __name__ == "__main__":
    print("=" * 60)
    print("  PCB Classifier — Example Selection")
    print("=" * 60)

    records = load_manifest()
    print(f"\n  Loaded {len(records)} records from manifest")

    selected = select_examples(records)
    copy_examples(selected)

    print("\n  Done.")
    print("=" * 60)

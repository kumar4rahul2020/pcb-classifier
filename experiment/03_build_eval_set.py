#!/usr/bin/env python3
"""
03_build_eval_set.py

Builds a balanced evaluation set from the validation split.
Guarantees:
    - No overlap with few-shot example images
    - Equal number of images per category (stratified)
    - Reproducible via fixed random seed

Output:
    experiment/eval_set.csv   manifest of evaluation images with ground truth
"""

import csv
import random
from pathlib import Path
from collections import defaultdict

# ── Configuration ──────────────────────────────────────────────────────────────

BASE          = Path("/Users/rahul/Desktop/PCB Classifier")
MANIFEST      = BASE / "experiment" / "manifest.csv"
EXAMPLES_CSV  = BASE / "experiment" / "examples_manifest.csv"
EVAL_CSV      = BASE / "experiment" / "eval_set.csv"

N_PER_CATEGORY = 100   # Evaluation images per category (300 total)
RANDOM_SEED    = 42

CATEGORIES = ["Particulate", "Physical_Damage", "Conductor_Anomaly"]

# ── Main ───────────────────────────────────────────────────────────────────────

def load_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_eval_set(manifest, examples):
    # Paths used as few-shot examples — must be excluded
    example_paths = {
        Path(r["example_path"]).name for r in examples
    }
    # Also exclude by source image name since examples are copies
    example_source_names = set()
    for r in examples:
        # example filename format: example_01_{original_name}
        parts = Path(r["example_path"]).name.split("_", 2)
        if len(parts) == 3:
            example_source_names.add(parts[2])

    # Group val images by category, excluding examples
    by_cat = defaultdict(list)
    for r in manifest:
        if r["split"] != "val":
            continue
        fname = Path(r["dest_path"]).name
        if fname in example_paths or fname in example_source_names:
            continue
        by_cat[r["category"]].append(r)

    print(f"\n  Available val images per category (after excluding examples):")
    for cat in CATEGORIES:
        print(f"    {cat:<22}: {len(by_cat[cat])}")

    # Sample N per category
    random.seed(RANDOM_SEED)
    eval_records = []

    for cat in CATEGORIES:
        pool = by_cat[cat]
        if len(pool) < N_PER_CATEGORY:
            print(f"\n  Warning: {cat} has only {len(pool)} val images "
                  f"(requested {N_PER_CATEGORY}). Using all available.")
            sampled = pool
        else:
            sampled = random.sample(pool, N_PER_CATEGORY)

        for r in sampled:
            eval_records.append({
                "image_path":     r["dest_path"],
                "true_category":  r["category"],
                "original_label": r["original_label"],
                "source":         r["source"],
            })

    return eval_records


def write_eval_set(records):
    with open(EVAL_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "true_category", "original_label", "source"]
        )
        writer.writeheader()
        writer.writerows(records)


def print_summary(records):
    counts = defaultdict(int)
    by_source = defaultdict(int)
    for r in records:
        counts[r["true_category"]] += 1
        by_source[r["source"]] += 1

    print(f"\n  {'Category':<22} {'Count':>8}")
    print(f"  {'-'*30}")
    for cat in CATEGORIES:
        print(f"  {cat:<22} {counts[cat]:>8}")
    print(f"  {'TOTAL':<22} {sum(counts.values()):>8}")

    print(f"\n  {'Source':<20} {'Count':>8}")
    print(f"  {'-'*28}")
    for src, count in sorted(by_source.items()):
        print(f"  {src:<20} {count:>8}")


if __name__ == "__main__":
    print("=" * 60)
    print("  PCB Classifier — Evaluation Set Builder")
    print("=" * 60)

    manifest = load_csv(MANIFEST)
    examples = load_csv(EXAMPLES_CSV)
    print(f"\n  Loaded {len(manifest)} manifest records")
    print(f"  Loaded {len(examples)} example records (will be excluded)")

    eval_records = build_eval_set(manifest, examples)
    print_summary(eval_records)
    write_eval_set(eval_records)

    print(f"\n  Eval set saved → {EVAL_CSV}")
    print(f"  Total evaluation images: {len(eval_records)}")
    print("\n  Done.")
    print("=" * 60)

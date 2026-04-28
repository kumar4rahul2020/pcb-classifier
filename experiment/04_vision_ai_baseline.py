#!/usr/bin/env python3
"""
04_vision_ai_baseline.py

Phase 1: Vision AI Baseline using GPT-4o with few-shot examples.

For each image in the evaluation set, sends:
    - A system prompt defining the task and categories
    - 5 example images per category (15 total) as reference
    - The evaluation image to classify

Records predicted category, confidence, and whether it was correct.

Usage:
    export OPENAI_API_KEY=your_key_here
    python3 experiment/04_vision_ai_baseline.py

    # Dry run (10 images only, to test before full run):
    python3 experiment/04_vision_ai_baseline.py --dry-run

    # Use a faster/cheaper model:
    python3 experiment/04_vision_ai_baseline.py --model gpt-4o-mini

Output:
    experiment/results/vision_ai_results.csv
    experiment/results/vision_ai_summary.txt
"""

import os
import csv
import json
import base64
import argparse
import time
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent.parent / ".env")

# ── Configuration ──────────────────────────────────────────────────────────────

BASE         = Path("/Users/rahul/Desktop/PCB Classifier")
EXAMPLES_CSV = BASE / "experiment" / "examples_manifest.csv"
EVAL_CSV     = BASE / "experiment" / "eval_set.csv"
RESULTS_DIR  = BASE / "experiment" / "results"
RESULTS_CSV  = RESULTS_DIR / "vision_ai_results.csv"
SUMMARY_TXT  = RESULTS_DIR / "vision_ai_summary.txt"

DEFAULT_MODEL   = "gpt-4o"
RETRY_LIMIT     = 3
RETRY_DELAY_SEC = 5

CATEGORIES = ["Particulate", "Physical_Damage", "Conductor_Anomaly"]

CATEGORY_DESCRIPTIONS = {
    "Particulate": (
        "Foreign object deposits — physical particles, dust, metallic debris, "
        "or unwanted material sitting on the PCB surface conductor or base material."
    ),
    "Physical_Damage": (
        "Structurally compromised components — missing solder balls, missing holes, "
        "mouse bite edge damage, or physically absent/displaced components."
    ),
    "Conductor_Anomaly": (
        "Electrical conductor defects — solder shorts, open circuits, cold solder joints, "
        "spur formations, insufficient or excessive solder on pads."
    ),
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def encode_image(path: Path) -> str:
    """Base64-encode an image for the API."""
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def image_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    return {"jpg": "image/jpeg", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".png": "image/png"}.get(ext, "image/jpeg")


def load_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_examples_by_category(examples):
    by_cat = defaultdict(list)
    for r in examples:
        by_cat[r["category"]].append(r)
    return by_cat


# ── Prompt Construction ────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert PCB (Printed Circuit Board) surface inspector \
specialising in electronic packaging reliability for data center environments.

Your task is to classify a PCB surface image into exactly one of these three categories:

1. Particulate
   Foreign object deposits — physical particles, dust, metallic debris, or unwanted \
material sitting on the PCB surface conductor or base material.

2. Physical_Damage
   Structurally compromised components — missing solder balls, missing holes, mouse bite \
edge damage, or physically absent or displaced components.

3. Conductor_Anomaly
   Electrical conductor defects — solder shorts, open circuits, cold solder joints, \
spur formations, insufficient or excessive solder on pads.

You will first be shown labeled example images for each category, then asked to classify \
a new image.

Always respond in this exact JSON format (no markdown, no extra text):
{
  "category": "<Particulate|Physical_Damage|Conductor_Anomaly>",
  "confidence": "<High|Medium|Low>",
  "reason": "<one concise sentence>"
}"""


def build_user_message(examples_by_cat, eval_image_path: Path):
    """
    Build the user message content list:
        - labeled examples for each category
        - the evaluation image to classify
    """
    content = []

    content.append({
        "type": "text",
        "text": "Here are labeled reference examples for each category:\n"
    })

    for cat in CATEGORIES:
        content.append({
            "type": "text",
            "text": f"\n── {cat} ──\n{CATEGORY_DESCRIPTIONS[cat]}\n"
        })
        for ex in examples_by_cat.get(cat, []):
            p = Path(ex["example_path"])
            if not p.exists():
                continue
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image_media_type(p)};base64,{encode_image(p)}",
                    "detail": "high",
                },
            })

    content.append({
        "type": "text",
        "text": (
            "\nNow classify the following PCB image. "
            "Respond only with the JSON format specified."
        ),
    })
    content.append({
        "type": "image_url",
        "image_url": {
            "url": f"data:{image_media_type(eval_image_path)};base64,"
                   f"{encode_image(eval_image_path)}",
            "detail": "high",
        },
    })

    return content


# ── API Call ───────────────────────────────────────────────────────────────────

def classify_image(client, model, examples_by_cat, eval_image_path):
    """Call GPT-4o and parse the JSON response. Retries on failure."""
    content = build_user_message(examples_by_cat, eval_image_path)

    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": content},
                ],
                max_tokens=150,
                temperature=0,
                timeout=30,
            )
            raw = response.choices[0].message.content.strip()

            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            parsed = json.loads(raw)
            category   = parsed.get("category", "").strip()
            confidence = parsed.get("confidence", "").strip()
            reason     = parsed.get("reason", "").strip()

            if category not in CATEGORIES:
                raise ValueError(f"Unknown category in response: {category!r}")

            return category, confidence, reason, raw

        except Exception as e:
            if attempt < RETRY_LIMIT:
                print(f"    Attempt {attempt} failed: {e}. Retrying in {RETRY_DELAY_SEC}s ...")
                time.sleep(RETRY_DELAY_SEC)
            else:
                return "ERROR", "N/A", str(e), ""


# ── Evaluation Loop ────────────────────────────────────────────────────────────

def run_evaluation(client, model, examples_by_cat, eval_records, dry_run):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if dry_run:
        # Sample 10 images (balanced) for a quick test
        from random import seed, sample
        seed(42)
        by_cat = defaultdict(list)
        for r in eval_records:
            by_cat[r["true_category"]].append(r)
        eval_records = []
        for cat in CATEGORIES:
            eval_records.extend(sample(by_cat[cat], min(4, len(by_cat[cat]))))
        print(f"\n  DRY RUN — evaluating {len(eval_records)} images\n")
    else:
        print(f"\n  Evaluating {len(eval_records)} images with {model} ...\n")

    results = []
    correct = 0
    total = len(eval_records)

    # Resume: load already-processed image paths
    done_paths = set()
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV) as f:
            for row in csv.DictReader(f):
                done_paths.add(row["image_path"])
    if done_paths:
        print(f"  Resuming — {len(done_paths)} already done, {len(eval_records) - len(done_paths)} remaining")

    with open(RESULTS_CSV, "a" if done_paths else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_path", "true_category", "predicted_category",
            "confidence", "correct", "reason", "source"
        ])
        if not done_paths:
            writer.writeheader()

        for i, record in enumerate(eval_records, 1):
            img_path = Path(record["image_path"])
            true_cat = record["true_category"]

            if str(img_path) in done_paths:
                continue

            predicted, confidence, reason, _ = classify_image(
                client, model, examples_by_cat, img_path
            )

            is_correct = predicted == true_cat
            if is_correct:
                correct += 1

            row = {
                "image_path":        str(img_path),
                "true_category":     true_cat,
                "predicted_category": predicted,
                "confidence":        confidence,
                "correct":           "Y" if is_correct else "N",
                "reason":            reason,
                "source":            record.get("source", ""),
            }
            writer.writerow(row)
            results.append(row)

            marker = "✓" if is_correct else "✗"
            print(f"  [{i:>3}/{total}] {marker} true={true_cat:<22} "
                  f"pred={predicted:<22} conf={confidence}")

    return results, correct, total


# ── Summary ────────────────────────────────────────────────────────────────────

def print_and_save_summary(results, correct, total, model):
    overall_acc = correct / total * 100 if total > 0 else 0

    # Per-category accuracy
    cat_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        cat = r["true_category"]
        cat_stats[cat]["total"] += 1
        if r["correct"] == "Y":
            cat_stats[cat]["correct"] += 1

    # Confusion matrix
    confusion = defaultdict(lambda: defaultdict(int))
    for r in results:
        confusion[r["true_category"]][r["predicted_category"]] += 1

    lines = []
    lines.append("=" * 60)
    lines.append("  Vision AI Baseline — Results Summary")
    lines.append(f"  Model: {model}")
    lines.append("=" * 60)
    lines.append(f"\n  Overall Accuracy: {correct}/{total} = {overall_acc:.1f}%\n")

    lines.append(f"  {'Category':<22} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    lines.append(f"  {'-'*48}")
    for cat in CATEGORIES:
        s = cat_stats[cat]
        acc = s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
        lines.append(f"  {cat:<22} {s['correct']:>8} {s['total']:>8} {acc:>9.1f}%")

    lines.append(f"\n  Confusion Matrix (rows=true, cols=predicted):")
    lines.append(f"  {'':22}" + "".join(f"{c[:10]:>12}" for c in CATEGORIES))
    lines.append(f"  {'-'*60}")
    for true_cat in CATEGORIES:
        row = f"  {true_cat:<22}"
        for pred_cat in CATEGORIES:
            row += f"{confusion[true_cat][pred_cat]:>12}"
        lines.append(row)

    lines.append("\n  Decision Gate:")
    if overall_acc >= 85:
        lines.append(f"  ✓ PASS ({overall_acc:.1f}% ≥ 85%) — Proceed to fine-tuning")
    elif overall_acc >= 70:
        lines.append(f"  ~ REVIEW ({overall_acc:.1f}% — 70-85%) — Tune prompt or add examples")
    else:
        lines.append(f"  ✗ FAIL ({overall_acc:.1f}% < 70%) — Rethink categories or approach")

    lines.append("=" * 60)

    summary = "\n".join(lines)
    print("\n" + summary)

    with open(SUMMARY_TXT, "w") as f:
        f.write(summary)
    print(f"\n  Results → {RESULTS_CSV}")
    print(f"  Summary → {SUMMARY_TXT}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Vision AI Baseline Evaluation")
    parser.add_argument("--model",   default=DEFAULT_MODEL,
                        help="OpenAI model to use (default: gpt-4o)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run on 12 images only to test setup")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("\n  Error: OPENAI_API_KEY environment variable not set.")
        print("  Run:  export OPENAI_API_KEY=your_key_here\n")
        raise SystemExit(1)

    client = OpenAI(api_key=api_key)

    print("=" * 60)
    print("  PCB Classifier — Vision AI Baseline")
    print(f"  Model: {args.model}")
    print("=" * 60)

    examples  = load_csv(EXAMPLES_CSV)
    eval_recs = load_csv(EVAL_CSV)
    examples_by_cat = build_examples_by_category(examples)

    print(f"\n  Loaded {len(examples)} examples ({len(CATEGORIES)} categories)")
    print(f"  Loaded {len(eval_recs)} evaluation images")

    if not args.dry_run:
        # Cost estimate using GPT-4o current pricing:
        # Images at low detail = 85 tokens each; text prompt ~500 tokens; output ~100 tokens
        n_imgs_per_call = sum(len(v) for v in examples_by_cat.values()) + 1
        input_tokens  = len(eval_recs) * (n_imgs_per_call * 85 + 500)
        output_tokens = len(eval_recs) * 100
        est_cost_4o   = (input_tokens * 2.50 + output_tokens * 10.00) / 1_000_000
        est_cost_mini = (input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000
        print(f"\n  Estimated cost (gpt-4o):      ~${est_cost_4o:.2f}")
        print(f"  Estimated cost (gpt-4o-mini): ~${est_cost_mini:.2f}")
        print(f"\n  Tip: use --dry-run first to verify setup, then run full.")
        confirm = input("\n  Proceed? (y/n): ").strip().lower()
        if confirm != "y":
            print("  Cancelled.")
            return

    results, correct, total = run_evaluation(
        client, args.model, examples_by_cat, eval_recs, args.dry_run
    )
    print_and_save_summary(results, correct, total, args.model)


if __name__ == "__main__":
    main()

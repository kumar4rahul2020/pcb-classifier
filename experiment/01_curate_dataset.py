#!/usr/bin/env python3
"""
01_curate_dataset.py

Combines DsPCBSD+, VOC_PCB, and PCB-AoI into a unified classification
dataset with three data-center-relevant categories:

    Particulate       - foreign object deposits on PCB surface
    Physical_Damage   - missing or structurally compromised components
    Conductor_Anomaly - solder and conductor electrical defects

Output:
    experiment/dataset/train/{category}/   images
    experiment/dataset/val/{category}/     images
    experiment/manifest.csv                full record of every image
"""

import json
import shutil
import zipfile
import xml.etree.ElementTree as ET
import csv
import random
from pathlib import Path
from collections import defaultdict

# ── Configuration ──────────────────────────────────────────────────────────────

BASE       = Path("/Users/rahul/Desktop/PCB Classifier")
DSPCP_DIR  = BASE / "DsPCBSD+"
VOC_ZIP    = BASE / "VOC_PCB.zip"
AOI_DIR    = BASE / "PCB AOI "
ARCHIVE_ZIP = BASE / "archive.zip"
OUT_DIR    = BASE / "experiment" / "dataset"
MANIFEST   = BASE / "experiment" / "manifest.csv"
VOC_EXTRACT = BASE / "VOC_PCB"

INCLUDE_AUGMENTED = False   # True = include rotation_90/270 VOC variants
VAL_SPLIT         = 0.20
RANDOM_SEED       = 42

# ── Label Mappings ─────────────────────────────────────────────────────────────

# DsPCBSD+ COCO category IDs (1-indexed)
DSPCP_MAP = {
    1: "Conductor_Anomaly",  # SH  - Solder Hole
    2: "Conductor_Anomaly",  # SP  - Solder Pad
    3: "Conductor_Anomaly",  # SC  - Solder Cloud
    4: "Conductor_Anomaly",  # OP  - Open Pad
    5: "Physical_Damage",    # MB  - Missing Ball
    6: "Conductor_Anomaly",  # HB  - Head in Ball
    7: "Conductor_Anomaly",  # CS  - Cold Solder
    8: "Particulate",        # CFO - Conductor Foreign Object
    9: "Particulate",        # BMFO- Base Material Foreign Object
}

VOC_MAP = {
    "missing_hole":    "Physical_Damage",
    "mouse_bite":      "Physical_Damage",
    "open_circuit":    "Conductor_Anomaly",
    "short":           "Conductor_Anomaly",
    "spur":            "Particulate",
    "spurious_copper": "Particulate",
}

AOI_MAP = {
    "Bad_podu":     "Conductor_Anomaly",
    "Bad_qiaojiao": "Physical_Damage",
}

CATEGORIES = ["Particulate", "Physical_Damage", "Conductor_Anomaly"]

# ── Helpers ────────────────────────────────────────────────────────────────────

def bbox_area(bbox):
    """COCO bbox [x, y, w, h] → area."""
    return bbox[2] * bbox[3]


def dominant_category_from_coco(image_id, annotations, category_map):
    """
    For a COCO image, find the annotation with the largest bounding box
    whose category maps to one of our target categories.
    Returns (mapped_category, original_label_name) or (None, None).
    """
    candidates = [a for a in annotations if a["image_id"] == image_id
                  and a["category_id"] in category_map]
    if not candidates:
        return None, None
    best = max(candidates, key=lambda a: bbox_area(a["bbox"]))
    return category_map[best["category_id"]], best["category_id"]


def dominant_category_from_voc(xml_path, label_map):
    """
    Parse a Pascal VOC XML file, find the object with the largest bounding
    box whose name maps to one of our target categories.
    Returns (mapped_category, original_label) or (None, None).
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        return None, None

    best_area = -1
    best_cat = None
    best_label = None

    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in label_map:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        try:
            xmin = float(bndbox.findtext("xmin"))
            ymin = float(bndbox.findtext("ymin"))
            xmax = float(bndbox.findtext("xmax"))
            ymax = float(bndbox.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        area = (xmax - xmin) * (ymax - ymin)
        if area > best_area:
            best_area = area
            best_cat = label_map[name]
            best_label = name

    return best_cat, best_label


def setup_dirs():
    for split in ("train", "val"):
        for cat in CATEGORIES:
            (OUT_DIR / split / cat).mkdir(parents=True, exist_ok=True)


def copy_image(src: Path, split: str, category: str, prefix: str) -> Path:
    """Copy image to dataset folder with a namespaced filename."""
    dest_dir = OUT_DIR / split / category
    dest = dest_dir / f"{prefix}_{src.name}"
    if not dest.exists():
        shutil.copy2(src, dest)
    return dest


# ── Source 1: DsPCBSD+ ─────────────────────────────────────────────────────────

def process_dspcp():
    print("\n── DsPCBSD+ ──────────────────────────────────────────────")
    records = []

    for split, json_name, img_dir in [
        ("train", "instances_train2017.json", "train2017"),
        ("val",   "instances_val2017.json",   "val2017"),
    ]:
        json_path = DSPCP_DIR / "Data_COCO" / "annotations" / json_name
        images_dir = DSPCP_DIR / "Data_COCO" / img_dir

        with open(json_path) as f:
            coco = json.load(f)

        # Index annotations by image_id
        ann_by_image = defaultdict(list)
        for ann in coco["annotations"]:
            ann_by_image[ann["image_id"]].append(ann)

        # Map image_id → filename
        id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}

        skipped = 0
        for image_id, filename in id_to_file.items():
            img_path = images_dir / filename
            if not img_path.exists():
                skipped += 1
                continue

            anns = ann_by_image.get(image_id, [])
            cat, orig = dominant_category_from_coco(image_id, anns, DSPCP_MAP)
            if cat is None:
                skipped += 1
                continue

            dest = copy_image(img_path, split, cat, "dspcp")
            records.append({
                "dest_path": str(dest),
                "category": cat,
                "original_label": str(orig),
                "source": "DsPCBSD+",
                "split": split,
            })

        print(f"  {split}: {len(records)} processed, {skipped} skipped")

    return records


# ── Source 2: VOC_PCB ──────────────────────────────────────────────────────────

def extract_voc_if_needed():
    if VOC_EXTRACT.exists():
        print("  VOC_PCB already extracted, skipping.")
        return
    print("  Extracting VOC_PCB.zip ...")
    with zipfile.ZipFile(VOC_ZIP) as zf:
        zf.extractall(BASE)
    print("  Done.")


def process_voc():
    print("\n── VOC_PCB ───────────────────────────────────────────────")
    extract_voc_if_needed()

    ann_dir = VOC_EXTRACT / "Annotations"
    img_dir = VOC_EXTRACT / "JPEGImages"

    xml_files = list(ann_dir.glob("*.xml"))
    print(f"  Found {len(xml_files)} annotation files")

    records = []
    random.seed(RANDOM_SEED)

    # Filter augmented variants if not wanted
    if not INCLUDE_AUGMENTED:
        xml_files = [f for f in xml_files
                     if not (f.stem.startswith("rotation_") or
                             f.stem.startswith("l_"))]
        print(f"  After filtering augmented: {len(xml_files)} files")

    # Build full list then split 80/20
    all_items = []
    skipped = 0
    for xml_path in xml_files:
        img_path = img_dir / (xml_path.stem + ".jpg")
        if not img_path.exists():
            skipped += 1
            continue
        cat, orig = dominant_category_from_voc(xml_path, VOC_MAP)
        if cat is None:
            skipped += 1
            continue
        all_items.append((img_path, cat, orig))

    print(f"  {len(all_items)} usable, {skipped} skipped")

    random.shuffle(all_items)
    n_val = int(len(all_items) * VAL_SPLIT)
    splits = (["val"] * n_val) + (["train"] * (len(all_items) - n_val))

    for (img_path, cat, orig), split in zip(all_items, splits):
        dest = copy_image(img_path, split, cat, "voc")
        records.append({
            "dest_path": str(dest),
            "category": cat,
            "original_label": orig,
            "source": "VOC_PCB",
            "split": split,
        })

    return records


# ── Source 3: PCB-AoI ──────────────────────────────────────────────────────────

def process_aoi_folder(ann_dir: Path, img_dir: Path, split: str):
    """Process one PCB-AoI split folder (train_data or test_data)."""
    records = []
    skipped = 0

    for xml_path in sorted(ann_dir.glob("*.xml")):
        # Images may be .jpeg or .jpg
        stem = xml_path.stem
        img_path = None
        for ext in (".jpeg", ".jpg"):
            candidate = img_dir / (stem + ext)
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            skipped += 1
            continue

        cat, orig = dominant_category_from_voc(xml_path, AOI_MAP)
        if cat is None:
            skipped += 1
            continue

        dest = copy_image(img_path, split, cat, "aoi")
        records.append({
            "dest_path": str(dest),
            "category": cat,
            "original_label": orig,
            "source": "PCB-AoI",
            "split": split,
        })

    return records, skipped


def process_aoi_zip(zip_path: Path, split: str):
    """Process PCB-AoI data from archive.zip (extracts to temp in memory)."""
    records = []
    skipped = 0
    extract_dir = BASE / "aoi_archive_tmp"

    if not extract_dir.exists():
        print(f"  Extracting {zip_path.name} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

    ann_dir = extract_dir / "test_data" / "Annotations"
    img_dir = extract_dir / "test_data" / "JPEGImages"

    if not ann_dir.exists():
        print(f"  Warning: {ann_dir} not found in archive")
        return records, skipped

    r, s = process_aoi_folder(ann_dir, img_dir, split)
    return r, s


def process_aoi():
    print("\n── PCB-AoI ───────────────────────────────────────────────")
    records = []

    # Existing train_data folder → train split
    train_ann = AOI_DIR / "train_data" / "Annotations"
    train_img = AOI_DIR / "train_data" / "JPEGImages"
    r, s = process_aoi_folder(train_ann, train_img, "train")
    records.extend(r)
    print(f"  train_data: {len(r)} processed, {s} skipped")

    # Existing test_data folder → val split
    test_ann = AOI_DIR / "test_data" / "Annotations"
    test_img = AOI_DIR / "test_data" / "JPEGImages"
    r, s = process_aoi_folder(test_ann, test_img, "val")
    records.extend(r)
    print(f"  test_data:  {len(r)} processed, {s} skipped")

    # archive.zip → additional val images
    if ARCHIVE_ZIP.exists():
        r, s = process_aoi_zip(ARCHIVE_ZIP, "val")
        records.extend(r)
        print(f"  archive.zip:{len(r)} processed, {s} skipped")

    return records


# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(records):
    print("\n── Dataset Summary ───────────────────────────────────────")
    by_split_cat = defaultdict(int)
    by_source = defaultdict(int)

    for r in records:
        by_split_cat[(r["split"], r["category"])] += 1
        by_source[r["source"]] += 1

    print(f"\n  {'Category':<22} {'Train':>8} {'Val':>8} {'Total':>8}")
    print(f"  {'-'*46}")
    for cat in CATEGORIES:
        tr = by_split_cat[("train", cat)]
        vl = by_split_cat[("val", cat)]
        print(f"  {cat:<22} {tr:>8} {vl:>8} {tr+vl:>8}")
    total_tr = sum(by_split_cat[("train", c)] for c in CATEGORIES)
    total_vl = sum(by_split_cat[("val", c)] for c in CATEGORIES)
    print(f"  {'TOTAL':<22} {total_tr:>8} {total_vl:>8} {total_tr+total_vl:>8}")

    print(f"\n  {'Source':<20} {'Images':>8}")
    print(f"  {'-'*28}")
    for src, count in sorted(by_source.items()):
        print(f"  {src:<20} {count:>8}")
    print(f"  {'TOTAL':<20} {sum(by_source.values()):>8}")


def write_manifest(records):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dest_path", "category", "original_label", "source", "split"]
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"\n  Manifest saved → {MANIFEST}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  PCB Classifier — Dataset Curation")
    print("=" * 60)

    setup_dirs()

    all_records = []
    all_records.extend(process_dspcp())
    all_records.extend(process_voc())
    all_records.extend(process_aoi())

    print_summary(all_records)
    write_manifest(all_records)

    print("\n  Done. Dataset written to:", OUT_DIR)
    print("=" * 60)

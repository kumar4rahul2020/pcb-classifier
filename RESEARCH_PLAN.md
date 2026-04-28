# Research Plan: A Comparative Study of Deep Learning Architectures for Automated Classification of Particulate Contaminants on Electronic Packaging Surfaces

---

## 1. Overview

This study benchmarks five deep learning architectures for automated classification of particulate contaminants and surface anomalies on PCB surfaces, motivated by reliability challenges in data center environments. Models are trained and evaluated on a curated dataset derived from three publicly available PCB defect datasets, remapped to categories relevant to data center maintenance workflows.

---

## 2. Problem Statement

Particulate contamination — including foreign object deposits, metallic debris, and conductive particles — represents a critical reliability threat to IT equipment in data centers, particularly those employing airside economization strategies. Current inspection methods are manual, inconsistent, and unscalable. This study evaluates whether modern deep learning classifiers can automate this inspection task effectively.

---

## 3. Dataset Strategy

### 3.1 Source Datasets

| Dataset | Images | Format | Location |
|---|---|---|---|
| DsPCBSD+ | 10,259 | COCO + YOLO | `DsPCBSD+/` |
| VOC_PCB (TDD-PCB) | ~1,500 | Pascal VOC XML | `VOC_PCB.zip` |
| PCB-AoI | ~1,400 | Pascal VOC XML | `PCB AOI /` + `archive.zip` |

### 3.2 Label Remapping

Foreign object and surface anomaly categories from all three datasets are remapped to three data center-relevant classification categories:

| Target Category | Data Center Meaning | Source Labels |
|---|---|---|
| **Particulate / Foreign Object** | Physical particles, debris, or unwanted material deposits on PCB surface — directly analogous to dust and metallic contamination found in data center environments | CFO, BMFO (DsPCBSD+) · spurious_copper, spur (VOC_PCB) |
| **Physical Damage** | Missing or structurally compromised components — reliability risk from mechanical stress or contamination-induced degradation | MB (DsPCBSD+) · missing_hole, mouse_bite (VOC_PCB) · Bad_qiaojiao (PCB-AoI) |
| **Conductor Anomaly** | Solder and conductor defects representing electrical reliability risks — cold joints, opens, and shorts that can cause premature failure | SH, SP, SC, OP, HB, CS (DsPCBSD+) · open_circuit, short (VOC_PCB) · Bad_podu (PCB-AoI) |

### 3.3 Framing Justification

> Foreign object deposits on PCB surfaces — including conductor and base material contaminants captured in the CFO and BMFO categories — are functionally equivalent to particulate contamination from the perspective of automated visual detection. Both manifest as visually anomalous surface deposits that automated inspection must identify and flag for maintenance action.

### 3.4 Dataset Limitations

- **Oxidation / corrosion** is not represented in any source dataset. This is noted as a gap and identified as future work.
- **Clean / uncontaminated** boards are not explicitly labeled in source datasets. Classification scope is limited to boards already identified as anomalous, reflecting realistic data center inspection workflows where boards are examined following anomaly alerts or scheduled maintenance.
- Source datasets originate from manufacturing contexts. Applicability to field-deployed data center hardware is discussed as a generalization consideration.

---

## 4. Data Curation Pipeline

### Step 1: Extract and Inventory
- Extract `VOC_PCB.zip` and `archive.zip`
- Parse COCO annotations from DsPCBSD+
- Parse Pascal VOC XML annotations from PCB-AoI and VOC_PCB
- Count images per original category across all three datasets

### Step 2: Remap Labels
- Apply label mapping table (Section 3.2)
- For images with multiple defect annotations, assign category based on dominant defect (largest bounding box area)
- Discard images whose annotations map entirely to unlisted categories

### Step 3: Auto-Select Few-Shot Examples
- For each of the 3 categories, select 5 representative images from the training portion
- Selection criteria (automated):
  - Single defect per image (unambiguous label)
  - Largest defect bounding box area (defect clearly visible)
  - Highest image sharpness score (Laplacian variance)
- Output: 15 example images saved to `experiment/examples/`

### Step 4: Build Evaluation Set
- Sample 100 images per category from the validation portion = 300 images total
- Stratified sampling — equal representation across all 3 categories
- No overlap with few-shot example images
- Output: evaluation manifest saved to `experiment/eval_set.csv`

### Step 5: Quality Check
- Verify no image appears in both examples and evaluation set
- Verify class distribution is balanced
- Visually inspect 10 random images per category

---

## 5. Experiment Design

### 5.1 Phase 1: Vision AI Baseline (Prompt + Few-Shot Examples)

**Goal:** Establish a fast baseline before training any custom model. Validate that the classification task is solvable and measure how much custom training improves over a general vision model.

**Method:**
- Send each evaluation image to a Vision AI API (Claude / GPT-4o)
- Prompt includes role context, category definitions, 5 example images per category, and strict output format
- Record predicted category, confidence, and reasoning for each image

**Output:** Baseline accuracy per category + overall accuracy

---

### 5.2 Phase 2: Fine-Tuned Model Benchmarking

**Goal:** Core contribution of the paper — benchmark five architectures on the classification task.

**Models:**

| Model | Parameters | Key Characteristic |
|---|---|---|
| ResNet-50 | 25M | Deep residual connections, reliable baseline |
| VGG-16 | 138M | Simple sequential architecture, well-established |
| EfficientNet-B0 | 5.3M | Compound scaling, accuracy-efficiency balance |
| MobileNetV3-Small | 2.5M | Lightweight, optimized for edge deployment |
| Vision Transformer (ViT-B/16) | 86M | Attention-based, global context modeling |

**Training Protocol:**
- Transfer learning from ImageNet pretrained weights
- Fine-tune on curated dataset (80% train / 20% validation)
- Input resolution: 224×224 (resize from 226×226 source images)
- Optimizer: AdamW
- Learning rate: 1e-4 with cosine decay
- Epochs: 30 with early stopping (patience = 5)
- Batch size: 32
- Data augmentation: horizontal flip, rotation (±15°), color jitter

**Evaluation Metrics:**

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision (per class) | How often predictions are correct |
| Recall (per class) | How often actual defects are caught |
| F1-Score (per class) | Harmonic mean of precision and recall |
| Confusion Matrix | Where models misclassify |
| Inference Time (ms) | Deployment feasibility |
| Parameter Count | Computational cost |

---

## 6. Deliverables

### Code
```
experiment/
├── 01_curate_dataset.py       # Extract, remap labels, build train/val split
├── 02_select_examples.py      # Auto-select few-shot examples per category
├── 03_build_eval_set.py       # Sample balanced evaluation set
├── 04_vision_ai_baseline.py   # Run Phase 1 Vision AI evaluation
├── 05_train_models.py         # Fine-tune all five architectures
├── 06_evaluate_models.py      # Run evaluation, compute all metrics
├── 07_analyze_results.py      # Generate tables, confusion matrices, plots
├── examples/                  # 15 selected few-shot example images
├── eval_set.csv               # Evaluation set manifest
└── results/                   # Model outputs, metrics, figures
```

### Paper Outputs
- Accuracy / F1 comparison table across all five models
- Confusion matrix per model
- Inference time vs. accuracy plot
- Parameter count vs. accuracy plot
- Discussion of best architecture for data center deployment

---

## 7. Decision Gates

| Gate | Criteria | If Passed | If Failed |
|---|---|---|---|
| Vision AI baseline | Overall accuracy > 70% | Proceed to fine-tuning | Revisit category definitions and prompt |
| Fine-tuned models | Best model F1 > 85% | Write up results | Investigate data quality, add augmentation |
| Category balance | No category < 200 images | Proceed | Resample or merge underrepresented categories |

---

## 8. Limitations to Address in Paper

1. **Dataset origin:** Source datasets are from manufacturing contexts, not field-deployed data center hardware. Generalization to in-situ contamination is an open question.
2. **No oxidation category:** No publicly available labeled dataset covers oxidation or corrosion on PCB surfaces. Identified as a gap for future work.
3. **No clean baseline:** Classification is scoped to anomalous boards. A clean vs. contaminated binary classifier is identified as a complementary future direction.
4. **Image resolution:** Source images are 226×226px — small relative to full-board inspection images. Results may differ at higher resolutions.

---

## 9. Timeline

| Week | Tasks |
|---|---|
| 1 | Extract datasets · Run curation script · Verify label remapping |
| 2 | Select few-shot examples · Build eval set · Run Vision AI baseline |
| 3 | Fine-tune ResNet-50 and VGG-16 |
| 4 | Fine-tune EfficientNet, MobileNetV3, ViT |
| 5 | Run full evaluation · Generate metrics and figures |
| 6 | Write paper draft |
| 7 | Revise and finalize |

---

## 10. Open Questions

- [ ] Can SEM-level contamination images be sourced from published data center reliability studies (iNEMI, ASHRAE TC 9.9) to serve as a generalization test set?
- [ ] Should VOC_PCB augmented variants (rotation_90, rotation_270) be included or excluded to avoid data leakage?
- [ ] Target venue confirmed as InterPACK or a journal?

# PCB Surface Defect Classifier

A comparative study of deep learning architectures and GPT-4o few-shot classification
for automated PCB surface defect detection — motivated by data center reliability.

## Results Summary

| Model | Accuracy | Macro F1 | Params | ms/img |
|---|---|---|---|---|
| GPT-4o (few-shot) | 46.7% | — | ~1.8T | ~8000 |
| ViT-B/16 | **81.0%** | **81.1%** | 85.8M | 96 |
| ResNet-50 | 80.7% | 80.9% | 23.5M | **36** |
| EfficientNet-B0 | 80.7% | 80.8% | **4.0M** | 150 |
| VGG-16 | 79.7% | 79.5% | 134.3M | 98 |
| MobileNetV3-Small | 75.0% | 75.1% | 1.5M | 52 |

Fine-tuned models outperform GPT-4o by up to **+34.3 percentage points**.

## Categories

| Category | Description |
|---|---|
| Particulate | Foreign object deposits, dust, metallic debris on PCB surface |
| Physical Damage | Missing solder balls, missing holes, mouse bite edge damage |
| Conductor Anomaly | Solder shorts, open circuits, cold joints, spur formations |

## Dataset

300-image evaluation set (100 per category) from three public datasets:
- **DsPCBSD+** — 10,259 images, COCO format
- **VOC_PCB (TDD-PCB)** — ~1,500 images, Pascal VOC format
- **PCB-AoI** — ~1,400 images, Pascal VOC format

## Project Structure

```
experiment/
├── 01_curate_dataset.py       # Extract and remap labels
├── 02_select_examples.py      # Auto-select few-shot examples
├── 03_build_eval_set.py       # Build balanced eval set
├── 04_vision_ai_baseline.py   # GPT-4o few-shot evaluation
├── 05_train_models.py         # Fine-tune all 5 architectures
├── 06_evaluate_models.py      # Evaluate on 300-image eval set
├── 07_analyze_results.py      # Generate paper figures
├── kaggle_kernel/             # Kaggle training notebook
├── examples/                  # 15 few-shot reference images
├── eval_set.csv               # Evaluation manifest
└── results/                   # Metrics, figures, summaries
models/                        # Training logs and summaries
paper/                         # LaTeX + Word paper draft
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env           # add your OPENAI_API_KEY
```

## Training

Models were trained on Kaggle (T4 x2 GPU). To retrain:
```bash
cd experiment/kaggle_kernel
export KAGGLE_API_TOKEN=your_token
kaggle kernels push -p .
```

## Paper

Submitted to ASME InterPACK. Draft in `paper/main.tex` (Overleaf-ready).

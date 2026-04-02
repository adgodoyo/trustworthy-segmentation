# A Multi-Lens Framework for Trustworthy Multi-Organ Abdominal Segmentation

MSc AI coursework — Medical Imaging, Imperial College London, 2025.

## Overview

This repository implements a four-lens trustworthiness evaluation framework for multi-organ abdominal segmentation. Rather than optimising segmentation accuracy, the project asks: **when should a clinician trust a model's prediction, and why?**

A 2.5D Evidential U-Net is trained on a provided CT dataset (7 organs, 40 patients). Four independent trust signals are then extracted and compared:

| Lens | Level | Trust Signal | What It Detects |
|------|-------|-------------|-----------------|
| **L1** Uncertainty | Model-intrinsic | Epistemic uncertainty (K/S) | Pixel-level ambiguity |
| **L2** Explainability | Representation | Background attention fraction | Fragile spatial reasoning |
| **L3** Plausibility | Geometry | 3D shape z-score | Structural implausibility |
| **L4** Graph | Cross-instance | GNN correction confidence | Relational inconsistency |

The central finding is that **trust emerges from disagreement**: predictions trusted by one lens but flagged by another — confident yet structurally implausible, or well-calibrated yet relationally inconsistent — represent the most clinically dangerous cases, invisible to any single metric.

## Key Results

- **0.87 mean Dice** across 7 organs, but 23% of organ predictions fall below 0.80
- **ECE = 0.016** — well-calibrated in-distribution, but epistemic uncertainty **decreases** under distribution shift (the model becomes confidently wrong)
- **3D plausibility** (AUROC = 0.958) is the strongest standalone trust signal and automatically detects a ground-truth pancreas annotation anomaly
- The **organ-instance graph** learns anatomically meaningful relationships (r = 0.49 with co-occurrence, p = 0.025) and its correction confidence strengthens as a trust signal with deeper message passing (rho = +0.50 at 6 layers)
- **Combined graph features achieve AUROC = 0.994** for failure prediction

### Evidential Uncertainty Maps

![Uncertainty Maps](outputs/figures/04_uncertainty_maps_examples.png)

Four consecutive CT test slices showing (left to right): input image, predicted segmentation, aleatoric uncertainty, and epistemic uncertainty. Aleatoric uncertainty peaks at organ boundaries where tissue classes compete; epistemic uncertainty highlights regions where the model lacks confident evidence. Despite strong in-distribution calibration, this signal paradoxically *decreases* under distribution shift — motivating the multi-lens approach.

### GNN Attention: Quality-Aware Organ Dependencies

![Attention Quality Analysis](outputs/figures/17_attention_quality_analysis.png)

**Left**: Attention weight distributions for well-segmented (green, Dice > 0.8) vs poorly-segmented (red) organs. Poorly segmented organs receive higher attention — the GNN "looks harder" at predictions that don't fit their relational context. **Right**: Attention by source-target quality. The Low→High bar (0.310) exceeds High→High (0.271), showing that struggling organs disproportionately attend to reliable neighbours — a quality-aware behaviour that emerged from training without being explicitly designed.

## Repository Structure

```
trustworthy-segmentation/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml              # All hyperparameters and paths
├── src/
│   ├── data/                      # Dataset, preprocessing, augmentation
│   ├── models/                    # U-Net, evidential head, organ graph GAT
│   ├── lenses/                    # Lens 1-4 analysis modules
│   ├── evaluation/                # Metrics, disagreement, selective prediction
│   └── utils/                     # Config, logging, reproducibility, visualisation
├── scripts/
│   ├── 00_verify_data.py          # Data integrity + orientation check
│   ├── 01_preprocess.py           # Label cleaning, class weights, manifests
│   ├── 02_train_unet.py           # Train 2.5D Evidential U-Net
│   ├── 03_inference.py            # Predict on all splits
│   ├── 04_lens1_uncertainty.py    # Uncertainty maps + calibration
│   ├── 05_lens2_explainability.py # Grad-CAM attention decomposition
│   ├── 06_lens3_plausibility.py   # 3D shape metrics + pancreas anomaly
│   ├── 07_train_gnn.py            # Train organ-instance GAT
│   ├── 08_lens4_volumetric.py     # Graph attention analysis
│   ├── 09_disagreement_analysis.py# Cross-lens disagreement matrix
│   ├── 10_distribution_shift.py   # Corruption + cross-modality experiments
│   ├── 11_selective_prediction.py # Risk-coverage curves
│   ├── 12_generate_figures.py     # Baseline publication figures
│   ├── 13_enhanced_figures.py     # Enhanced multi-panel figures
│   ├── 14_gnn_evaluation.py       # GNN before/after Dice analysis
│   ├── 15_gnn_spatial_evaluation.py # Inter-slice flow + leave-one-out
│   ├── 16_gnn_depth_experiment.py # 2-8 layer depth comparison
│   ├── 17_gnn_interpretability.py # Trust features + AUROC analysis
│   └── 18_paper_figures.py        # Final paper-quality figures
├── tests/                         # Unit tests (27 tests, all passing)
├── notebooks/                     # EDA and 3D reconstruction notebooks
├── report/                        # LaTeX source + paper figures
├── outputs/
│   ├── analysis/                  # All numerical results (CSV, JSON, PT)
│   ├── figures/                   # All generated figures (38 total)
│   └── tables/                    # Summary tables
├── checkpoints/                   # Model weights (gitignored, see below)
└── logs/                          # Training logs (gitignored)
```

## Reproducing Results

### Prerequisites

```bash
pip install -r requirements.txt
```

Requires Python 3.10+, PyTorch 2.0+. Tested on Apple M4 (MPS backend) and CPU.

### Data

Place the provided dataset at any path and pass it via `--data-root`:

```
<data-root>/
├── ct_256/{train,val,test}/npz/   # CT slices as .npz (image + label)
└── mr_256/{train,val,test}/npz/   # MR slices as .npz
```

### Full Pipeline

Run scripts in order. Each checks that its dependencies exist:

```bash
export DATA_ROOT="/path/to/processed_data"

# Data verification and preprocessing
python scripts/00_verify_data.py --config configs/default.yaml --data-root $DATA_ROOT
python scripts/01_preprocess.py --config configs/default.yaml --data-root $DATA_ROOT

# Train U-Net (~2-3 hours on MPS)
python scripts/02_train_unet.py --config configs/default.yaml --data-root $DATA_ROOT --modality ct_256

# Inference on all splits
for split in train val test; do
  python scripts/03_inference.py --config configs/default.yaml --data-root $DATA_ROOT --modality ct_256 --split $split
done

# Lens analyses (can run in parallel after inference)
python scripts/04_lens1_uncertainty.py --config configs/default.yaml --modality ct_256
python scripts/05_lens2_explainability.py --config configs/default.yaml --modality ct_256
python scripts/06_lens3_plausibility.py --config configs/default.yaml --modality ct_256

# GNN training and analysis
python scripts/07_train_gnn.py --config configs/default.yaml --modality ct_256
python scripts/08_lens4_volumetric.py --config configs/default.yaml --modality ct_256

# Cross-lens and shift experiments
python scripts/09_disagreement_analysis.py --config configs/default.yaml --modality ct_256
python scripts/10_distribution_shift.py --config configs/default.yaml --modality ct_256
python scripts/11_selective_prediction.py --config configs/default.yaml --modality ct_256

# Figures
python scripts/12_generate_figures.py --config configs/default.yaml --modality ct_256
python scripts/13_enhanced_figures.py --config configs/default.yaml --data-root $DATA_ROOT --modality ct_256

# GNN depth experiment (trains 4 additional models)
python scripts/16_gnn_depth_experiment.py --config configs/default.yaml --data-root $DATA_ROOT --modality ct_256
python scripts/17_gnn_interpretability.py --config configs/default.yaml --data-root $DATA_ROOT --modality ct_256
```

### Tests

```bash
python -m pytest tests/ -v  # 27 tests, all passing
```

### Checkpoints

Model weights are gitignored due to size. After running the pipeline:
- `checkpoints/ct_256_evidential_unet/best_model.pt` — Best U-Net (val Dice 0.84)
- `checkpoints/ct_256_organ_gat/best_gnn.pt` — Best 2-layer GAT
- `checkpoints/ct_256_organ_gat/depth_{4,6,8}_best.pt` — Deeper GAT variants

## Compiling the Report

```bash
cd report/
pdflatex Report.tex
```

Requires a LaTeX distribution with the `llncs` class (included in TeX Live).

## License

Coursework submission — Imperial College London, 2025.

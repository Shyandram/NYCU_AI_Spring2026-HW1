# AI HW1 — Taiwan Stock Market Next-Day Return Prediction

**NYCU AI Capstone, Spring 2026**
**Author:** Shyang-En Weng (413551036)

## Overview

Predict next-day price movement direction of Taiwan Stock Exchange (TWSE)-listed
stocks from technical indicators and market context. Framed as 4-class classification:

| Label | Condition |
|-------|-----------|
| 0 — Big Drop    | next-day return < −1% |
| 1 — Slight Drop | −1% ≤ return < 0%     |
| 2 — Slight Rise | 0% ≤ return < +1%     |
| 3 — Big Rise    | return ≥ +1%          |

Dataset: **13,636 samples × 22 features**, 62 TWSE tickers, 2025-02-10 to 2025-12-29.

## Repository Structure

```
├── config.py               # yfinance settings & constants
├── data_collection.py      # Download OHLCV data via yfinance
├── feature_engineering.py  # Build technical indicators & labels
├── train.py                # Random Forest & SVM (5-fold CV, metrics, plots)
├── lstm_train.py           # LSTM sequence model (PyTorch, 20-day windows)
├── experiments.py          # Experiments: learning curves, SMOTE, PCA (RF & SVM)
├── requirements.txt        # Python dependencies
├── data/                   # dataset.csv and metadata
├── results/                # Metrics CSVs & all result figures
└── latex/                  # LaTeX report source
    ├── main.tex            # Full report source
    ├── main.pdf            # Compiled report
    ├── build.sh            # Install LaTeX packages & compile
    └── figures/            # Figures used in the report
```

## Setup

```bash
pip install -r requirements.txt
```

For LSTM training with CUDA (requires PyTorch with CUDA 12.8):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Usage

```bash
# 1. Collect data
python data_collection.py

# 2. Build features & labels
python feature_engineering.py

# 3. Train Random Forest + SVM baselines
python train.py

# 4. Train LSTM
python lstm_train.py

# 5. Run experiments (learning curves, SMOTE, PCA)
python experiments.py
```

## Models

| Model | Description |
|-------|-------------|
| **Random Forest** | 200 trees, balanced class weights, min 5 samples/leaf |
| **SVM (RBF)** | C=10, gamma=scale, balanced weights, Platt scaling for probabilities |
| **LSTM** | 3-layer, hidden=64, dropout=0.3, 20-day input sequences (PyTorch) |

## Results (5-fold Stratified CV)

| Model | Accuracy | F1 (macro) | AUROC |
|-------|----------|------------|-------|
| Random Forest  | 0.407 ± 0.009 | 0.395 ± 0.009 | 0.667 ± 0.004 |
| SVM (RBF)      | 0.354 ± 0.007 | 0.352 ± 0.007 | 0.635 ± 0.004 |
| LSTM (3-layer) | 0.368 ± 0.009 | 0.305 ± 0.008 | 0.636 ± 0.008 |

Random chance baseline: 25% accuracy (4 balanced classes).

## Experiments

1. **Learning curves** — all three models evaluated at 10/25/50/75/100% of training data
2. **SMOTE** — synthetic oversampling of minority class applied inside each fold
3. **PCA** — dimensionality reduction retaining 95% variance (22 → 13 components)

## Compile Report

```bash
cd latex
bash build.sh   # installs required LaTeX packages and compiles main.pdf
```

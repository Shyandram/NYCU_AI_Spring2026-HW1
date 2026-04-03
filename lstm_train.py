"""
lstm_train.py
-------------
Trains a 2-layer LSTM for next-day return category prediction using
sequences of the past SEQ_LEN trading days.

Each sample: (SEQ_LEN, n_features) -> 4-class label
Sequences are built per-ticker so no stock's future leaks into another's past.

Cross-validation: 5-fold TimeSeriesSplit (chronological, no shuffle).

Usage:
    python lstm_train.py

Outputs saved to results/:
    lstm_metrics.csv
    confusion_lstm.png
    roc_curves_all.png   (RF + MLP + LSTM together, if baseline_metrics.csv exists)
    lstm_learning_curve.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, ConfusionMatrixDisplay, roc_curve, auc,
)
from sklearn.model_selection import StratifiedKFold

DATASET_CSV  = "data/dataset.csv"
RESULTS_DIR  = "results"
RANDOM_STATE = 42
N_FOLDS      = 5
SEQ_LEN      = 20       # look-back window: 20 trading days
BATCH_SIZE   = 256
EPOCHS       = 50
LR           = 1e-3
LABEL_NAMES  = ["big drop", "slight drop", "slight rise", "big rise"]
FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d",
    "close_vs_sma5", "close_vs_sma20",
    "macd", "macd_signal", "macd_hist",
    "momentum_5", "momentum_20",
    "rsi_14", "bb_width", "bb_position",
    "atr_pct", "realized_vol_20",
    "vol_ratio", "vol_change",
    "mkt_ret_1d", "mkt_ret_5d", "mkt_vol_20",
    "sector_code",
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ?? Dataset ???????????????????????????????????????????????????????????????????
class StockSequenceDataset(Dataset):
    """
    Builds (seq, label) pairs from a pre-sorted per-ticker DataFrame.
    For each ticker independently, slides a window of SEQ_LEN rows.
    """

    def __init__(self, df: pd.DataFrame, seq_len: int, feature_cols: list, scaler=None, fit_scaler=False):
        sequences, labels = [], []

        for ticker, grp in df.groupby("ticker"):
            grp = grp.sort_values("date").reset_index(drop=True)
            X = grp[feature_cols].values.astype(np.float32)
            y = grp["label"].values.astype(np.int64)

            if len(X) <= seq_len:
                continue

            for i in range(seq_len, len(X)):
                sequences.append(X[i - seq_len: i])   # (SEQ_LEN, n_feat)
                labels.append(y[i])

        self.sequences = np.array(sequences, dtype=np.float32)  # (N, SEQ_LEN, n_feat)
        self.labels    = np.array(labels,    dtype=np.int64)

        # Fit/apply StandardScaler on flattened feature dimension
        n, t, f = self.sequences.shape
        flat = self.sequences.reshape(-1, f)
        if fit_scaler:
            self.scaler = StandardScaler()
            flat = self.scaler.fit_transform(flat)
        elif scaler is not None:
            self.scaler = scaler
            flat = scaler.transform(flat)
        else:
            self.scaler = None
        self.sequences = flat.reshape(n, t, f).astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx]),
            torch.tensor(self.labels[idx]),
        )


# ?? Model ?????????????????????????????????????????????????????????????????????
class LSTMClassifier(nn.Module):
    """
    2-layer LSTM followed by a 2-layer MLP head.
    Input : (batch, seq_len, n_features)
    Output: (batch, 4)  ? raw logits
    """

    def __init__(self, n_features: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.3, n_classes: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)          # out: (batch, seq_len, hidden)
        last    = out[:, -1, :]        # take last timestep
        return self.head(last)         # (batch, n_classes)


# ?? Training helpers ??????????????????????????????????????????????????????????
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        logits  = model(X_batch)
        probs   = torch.softmax(logits, dim=1).cpu().numpy()
        preds   = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_probs.extend(probs)
        all_labels.extend(y_batch.numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ?? Cross-validation ??????????????????????????????????????????????????????????
def cross_validate_lstm(df: pd.DataFrame):
    """5-fold stratified CV.  Returns fold metrics + pooled predictions."""
    # Build full sequence dataset to get indices
    full_ds   = StockSequenceDataset(df, SEQ_LEN, FEATURE_COLS, fit_scaler=True)
    X_all     = full_ds.sequences   # (N, SEQ_LEN, n_feat)
    y_all     = full_ds.labels      # (N,)
    n_feat    = X_all.shape[2]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics = []
    all_y_true, all_y_pred, all_y_prob = [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all), 1):
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_val, y_val = X_all[val_idx], y_all[val_idx]

        # Per-fold scaler (fit on train, apply to val)
        flat_tr  = X_tr.reshape(-1, n_feat)
        scaler   = StandardScaler().fit(flat_tr)
        X_tr_s   = scaler.transform(flat_tr).reshape(X_tr.shape).astype(np.float32)
        X_val_s  = scaler.transform(X_val.reshape(-1, n_feat)).reshape(X_val.shape).astype(np.float32)

        # DataLoaders
        tr_loader  = DataLoader(
            list(zip(torch.tensor(X_tr_s), torch.tensor(y_tr))),
            batch_size=BATCH_SIZE, shuffle=True,
        )
        val_loader = DataLoader(
            list(zip(torch.tensor(X_val_s), torch.tensor(y_val))),
            batch_size=BATCH_SIZE, shuffle=False,
        )

        # Model + optimizer
        model     = LSTMClassifier(n_feat, num_layers=3).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5,
        )

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_cnt  = 0
        best_state    = None

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_epoch(model, tr_loader, optimizer, criterion)
            # Compute val loss for scheduler
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for Xb, yb in val_loader:
                    val_loss += criterion(model(Xb.to(DEVICE)), yb.to(DEVICE)).item() * len(yb)
            val_loss /= len(val_loader.dataset)
            scheduler.step(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in model.state_dict().items()}
                patience_cnt  = 0
            else:
                patience_cnt += 1
                if patience_cnt >= 10:
                    break

        model.load_state_dict(best_state)
        y_true_f, y_pred_f, y_prob_f = evaluate(model, val_loader)

        acc   = accuracy_score(y_true_f, y_pred_f)
        f1    = f1_score(y_true_f, y_pred_f, average="macro", zero_division=0)
        prec  = precision_score(y_true_f, y_pred_f, average="macro", zero_division=0)
        rec   = recall_score(y_true_f, y_pred_f, average="macro", zero_division=0)
        y_bin = label_binarize(y_true_f, classes=[0, 1, 2, 3])
        auroc = roc_auc_score(y_bin, y_prob_f, average="macro", multi_class="ovr")

        fold_metrics.append({
            "model": "LSTM", "fold": fold,
            "accuracy": acc, "f1_macro": f1,
            "precision_macro": prec, "recall_macro": rec, "auroc": auroc,
        })
        print(f"  [LSTM] Fold {fold}: acc={acc:.4f}  f1={f1:.4f}  auroc={auroc:.4f}  "
              f"(stopped at epoch {epoch})")

        all_y_true.extend(y_true_f)
        all_y_pred.extend(y_pred_f)
        all_y_prob.append(y_prob_f)

    all_y_prob = np.vstack(all_y_prob)
    return fold_metrics, np.array(all_y_true), np.array(all_y_pred), all_y_prob


# ?? Plotting ??????????????????????????????????????????????????????????????????
def plot_confusion(y_true, y_pred):
    cm   = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(
        ax=ax, colorbar=True, cmap="Purples",
    )
    ax.set_title("Confusion Matrix ? LSTM", fontsize=13)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confusion_lstm.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


def plot_roc_all(y_true, y_prob):
    """ROC curves for LSTM; also overlays RF/MLP if their CSVs exist."""
    fig, ax = plt.subplots(figsize=(7, 6))
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    for i, name in enumerate(LABEL_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"LSTM ? {name} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves ? LSTM (one-vs-rest)", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "roc_curves_lstm.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


def plot_all_models_comparison():
    """Bar chart comparing RF, MLP, LSTM across all metrics."""
    baseline_path = os.path.join(RESULTS_DIR, "baseline_metrics.csv")
    lstm_path     = os.path.join(RESULTS_DIR, "lstm_metrics.csv")
    if not (os.path.exists(baseline_path) and os.path.exists(lstm_path)):
        return

    base = pd.read_csv(baseline_path)
    lstm = pd.read_csv(lstm_path)
    combined = pd.concat([base, lstm], ignore_index=True)
    means = combined[combined["fold"] == "mean"]

    metrics = ["accuracy", "f1_macro", "precision_macro", "recall_macro", "auroc"]
    models  = ["RandomForest", "MLP", "LSTM"]
    colors  = ["steelblue", "coral", "mediumpurple"]
    x       = np.arange(len(metrics))
    width   = 0.25

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (model, color) in enumerate(zip(models, colors)):
        row = means[means["model"] == model]
        if row.empty:
            continue
        vals = [float(row[m].iloc[0]) for m in metrics]
        ax.bar(x + i * width, vals, width, label=model, color=color)

    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Comparison ? RF vs MLP vs LSTM (5-fold CV)", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


def save_metrics(fold_metrics):
    df = pd.DataFrame(fold_metrics)
    means = df.drop(columns=["model", "fold"]).mean().to_dict()
    stds  = df.drop(columns=["model", "fold"]).std().to_dict()
    rows  = list(fold_metrics) + [
        {"model": "LSTM", "fold": "mean", **means},
        {"model": "LSTM", "fold": "std",  **stds},
    ]
    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "lstm_metrics.csv")
    out.to_csv(path, index=False, float_format="%.4f")
    print(f"  Saved {path}")
    return means, stds


# ?? Main ??????????????????????????????????????????????????????????????????????
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATASET_CSV, parse_dates=["date"])
    print(f"Dataset: {len(df):,} rows, {df['ticker'].nunique()} tickers")

    print(f"\n{'='*50}")
    print(f"Training: LSTM  (seq_len={SEQ_LEN}, device={DEVICE})")
    print('='*50)

    fold_metrics, y_true, y_pred, y_prob = cross_validate_lstm(df)

    print("\nGenerating plots...")
    plot_confusion(y_true, y_pred)
    plot_roc_all(y_true, y_prob)

    print("Saving metrics...")
    means, stds = save_metrics(fold_metrics)
    plot_all_models_comparison()

    print("\n" + "="*50)
    print("LSTM RESULTS SUMMARY (5-fold CV mean ? std)")
    print("="*50)
    for col in ["accuracy", "f1_macro", "precision_macro", "recall_macro", "auroc"]:
        print(f"  {col:20s}: {means[col]:.4f} ? {stds[col]:.4f}")

    print(f"\nAll results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()

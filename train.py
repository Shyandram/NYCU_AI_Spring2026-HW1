"""
train.py
--------
Trains Random Forest and SVM on the TWSE stock dataset.
Evaluates both models with 5-fold stratified cross-validation and
saves all metrics, confusion matrices, and ROC curves.

Usage:
    python train.py

Outputs (all saved to results/):
    baseline_metrics.csv        ? per-fold and mean/std metrics for both models
    confusion_randomforest.png  ? confusion matrix for Random Forest
    confusion_svm.png           ? confusion matrix for SVM
    roc_curves.png              ? ROC curves (one-vs-rest) for both models
    feature_importance.png      ? Random Forest feature importances
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, ConfusionMatrixDisplay,
    roc_curve, auc,
)
from sklearn.pipeline import Pipeline

DATASET_CSV  = "data/dataset.csv"
RESULTS_DIR  = "results"
RANDOM_STATE = 42
N_FOLDS      = 5
LABEL_NAMES  = ["big drop", "slight drop", "slight rise", "big rise"]

# Features used for training (exclude label and raw targets)
DROP_COLS = ["label", "ticker", "date"]


def load_dataset():
    df = pd.read_csv(DATASET_CSV)
    X = df.drop(columns=DROP_COLS)
    y = df["label"].values
    print(f"Dataset loaded: {X.shape[0]:,} samples, {X.shape[1]} features")
    print(f"Class distribution: { {i: (y==i).sum() for i in range(4)} }")
    return X.values, y, X.columns.tolist()


def build_models():
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    # SVM requires feature scaling; probability=True enables predict_proba for AUROC
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
            decision_function_shape="ovr",
        )),
    ])
    return {"RandomForest": rf, "SVM": svm}


# ?? Cross-validation ??????????????????????????????????????????????????????????
def cross_validate(name, model, X, y):
    """5-fold stratified CV; returns fold-level and aggregate metrics."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics = []
    all_y_true, all_y_pred, all_y_prob = [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)

        acc  = accuracy_score(y_val, y_pred)
        f1   = f1_score(y_val, y_pred, average="macro", zero_division=0)
        prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_val, y_pred, average="macro", zero_division=0)
        # AUROC (one-vs-rest, macro-average)
        y_bin = label_binarize(y_val, classes=[0, 1, 2, 3])
        auroc = roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")

        fold_metrics.append({
            "model": name, "fold": fold,
            "accuracy": acc, "f1_macro": f1,
            "precision_macro": prec, "recall_macro": rec, "auroc": auroc,
        })
        print(f"  [{name}] Fold {fold}: acc={acc:.4f}  f1={f1:.4f}  auroc={auroc:.4f}")

        all_y_true.extend(y_val)
        all_y_pred.extend(y_pred)
        all_y_prob.append(y_prob)

    all_y_prob = np.vstack(all_y_prob)
    return fold_metrics, np.array(all_y_true), np.array(all_y_pred), all_y_prob


# ?? Plotting helpers ??????????????????????????????????????????????????????????
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix ? {model_name}", fontsize=13)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"confusion_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


def plot_roc_curves(results: dict, y: np.ndarray):
    """Plot one-vs-rest ROC curves for each class, for both models."""
    classes = [0, 1, 2, 3]
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, (model_name, (_, y_true, _, y_prob)) in zip(axes, results.items()):
        y_bin = label_binarize(y_true, classes=classes)
        for i, cls_name in enumerate(LABEL_NAMES):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"{cls_name} (AUC={roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate", fontsize=11)
        ax.set_title(f"ROC Curves ? {model_name}", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


def plot_feature_importance(rf_model, feature_names):
    """Bar chart of top-20 RF feature importances."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(20), importances[indices], color="steelblue")
    ax.set_xticks(range(20))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Importance", fontsize=11)
    ax.set_title("Random Forest ? Top 20 Feature Importances", fontsize=13)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


def save_metrics(all_fold_metrics: list):
    df = pd.DataFrame(all_fold_metrics)

    # Append mean and std rows per model
    summary_rows = []
    for model_name, grp in df.groupby("model"):
        means = grp.drop(columns=["model", "fold"]).mean()
        stds  = grp.drop(columns=["model", "fold"]).std()
        summary_rows.append({"model": model_name, "fold": "mean", **means.to_dict()})
        summary_rows.append({"model": model_name, "fold": "std",  **stds.to_dict()})

    df_out = pd.concat([df, pd.DataFrame(summary_rows)], ignore_index=True)
    path = os.path.join(RESULTS_DIR, "baseline_metrics.csv")
    df_out.to_csv(path, index=False, float_format="%.4f")
    print(f"  Saved {path}")
    return df_out


# ?? Main ??????????????????????????????????????????????????????????????????????
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X, y, feature_names = load_dataset()
    models = build_models()

    all_fold_metrics = []
    results = {}   # model_name -> (fold_metrics, y_true, y_pred, y_prob)

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        print('='*50)
        fold_metrics, y_true, y_pred, y_prob = cross_validate(name, model, X, y)
        all_fold_metrics.extend(fold_metrics)
        results[name] = (fold_metrics, y_true, y_pred, y_prob)

        plot_confusion_matrix(y_true, y_pred, name)

    print("\nGenerating plots...")
    plot_roc_curves(results, y)

    # Feature importance from RF trained on full data
    rf_full = models["RandomForest"]
    rf_full.fit(X, y)
    plot_feature_importance(rf_full, feature_names)

    print("\nSaving metrics...")
    df_metrics = save_metrics(all_fold_metrics)

    # Print final summary table
    print("\n" + "="*60)
    print("BASELINE RESULTS SUMMARY (5-fold CV mean +/- std)")
    print("="*60)
    summary = df_metrics[df_metrics["fold"].isin(["mean", "std"])]
    for model_name in ["RandomForest", "SVM"]:
        m = summary[(summary["model"] == model_name) & (summary["fold"] == "mean")].iloc[0]
        s = summary[(summary["model"] == model_name) & (summary["fold"] == "std")].iloc[0]
        print(f"\n{model_name}:")
        for col in ["accuracy", "f1_macro", "precision_macro", "recall_macro", "auroc"]:
            print(f"  {col:20s}: {m[col]:.4f} +/- {s[col]:.4f}")

    print(f"\nAll results saved to {RESULTS_DIR}/")
    return results, rf_full, feature_names


if __name__ == "__main__":
    main()

"""
experiments.py
--------------
Runs three experiments on the TWSE stock dataset:

  Exp 1 ? Learning curves
          How do both models perform as training data grows?

  Exp 2 ? SMOTE
          Does oversampling the minority class improve performance?

  Exp 3 ? PCA
          Does dimensionality reduction hurt/help either model?

Usage:
    python experiments.py

Outputs (all saved to results/):
    exp1_learning_curves.png
    exp1_learning_curves.csv
    exp2_smote_metrics.csv
    exp2_smote_comparison.png
    exp3_pca_metrics.csv
    exp3_pca_comparison.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, accuracy_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

DATASET_CSV  = "data/dataset.csv"
RESULTS_DIR  = "results"
RANDOM_STATE = 42
N_FOLDS      = 5
DROP_COLS    = ["label", "ticker", "date"]


def load_dataset():
    df = pd.read_csv(DATASET_CSV)
    X = df.drop(columns=DROP_COLS).values
    y = df["label"].values
    print(f"Dataset: {X.shape[0]:,} samples x {X.shape[1]} features")
    return X, y


def make_rf():
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )


def make_svm():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf", C=10, gamma="scale",
            class_weight="balanced", probability=True,
            random_state=RANDOM_STATE, decision_function_shape="ovr",
        )),
    ])


def cv_scores(model, X, y):
    """Return mean accuracy, f1_macro, auroc from 5-fold CV."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    accs, f1s, aurocs = [], [], []

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        m = clone_model(model)
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_val)
        y_prob = m.predict_proba(X_val)
        y_bin  = label_binarize(y_val, classes=[0, 1, 2, 3])

        accs.append(accuracy_score(y_val, y_pred))
        f1s.append(f1_score(y_val, y_pred, average="macro", zero_division=0))
        aurocs.append(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))

    return np.mean(accs), np.mean(f1s), np.mean(aurocs)


def clone_model(model):
    """Return a fresh unfitted copy of the model."""
    from sklearn.base import clone
    return clone(model)


# ?? Experiment 1: Learning Curves ????????????????????????????????????????????
def experiment_learning_curves(X, y):
    print("\n" + "="*55)
    print("Experiment 1: Learning Curves")
    print("="*55)

    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    models = {"RandomForest": make_rf(), "SVM": make_svm()}
    rows = []

    for frac in fractions:
        n = max(int(len(X) * frac), N_FOLDS * 4)
        from sklearn.model_selection import train_test_split
        if frac < 1.0:
            X_sub, _, y_sub, _ = train_test_split(
                X, y, train_size=n, stratify=y, random_state=RANDOM_STATE,
            )
        else:
            X_sub, y_sub = X, y

        for name, model in models.items():
            acc, f1, auroc = cv_scores(model, X_sub, y_sub)
            rows.append({
                "fraction": frac, "n_samples": len(X_sub),
                "model": name, "accuracy": acc, "f1_macro": f1, "auroc": auroc,
            })
            print(f"  frac={frac:.2f}  n={len(X_sub):5d}  [{name:12s}]  "
                  f"acc={acc:.4f}  f1={f1:.4f}  auroc={auroc:.4f}")

    df = pd.DataFrame(rows)
    path_csv = os.path.join(RESULTS_DIR, "exp1_learning_curves.csv")
    df.to_csv(path_csv, index=False, float_format="%.4f")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel in zip(
        axes,
        ["f1_macro", "auroc"],
        ["F1 Score (Macro)", "AUROC (Macro OvR)"],
    ):
        for name, grp in df.groupby("model"):
            ax.plot(grp["n_samples"], grp[metric], marker="o", label=name)
        ax.set_xlabel("Number of Training Samples", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"Learning Curve -- {ylabel}", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path_png = os.path.join(RESULTS_DIR, "exp1_learning_curves.png")
    plt.savefig(path_png, dpi=150)
    plt.close()
    print(f"  Saved {path_csv} and {path_png}")
    return df


# ?? Experiment 2: SMOTE ???????????????????????????????????????????????????????
def experiment_smote(X, y):
    print("\n" + "="*55)
    print("Experiment 2: SMOTE vs. No SMOTE")
    print("="*55)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    configs = {
        ("RandomForest", "No SMOTE"): make_rf(),
        ("RandomForest", "SMOTE"): ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("rf", make_rf()),
        ]),
        ("SVM", "No SMOTE"): make_svm(),
        ("SVM", "SMOTE"): ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel="rbf", C=10, gamma="scale",
                class_weight="balanced", probability=True,
                random_state=RANDOM_STATE, decision_function_shape="ovr",
            )),
        ]),
    }

    for (model_name, condition), model in configs.items():
        accs, f1s, aurocs = [], [], []
        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            m = clone_model(model)
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_val)
            y_prob = m.predict_proba(X_val)
            y_bin  = label_binarize(y_val, classes=[0, 1, 2, 3])
            accs.append(accuracy_score(y_val, y_pred))
            f1s.append(f1_score(y_val, y_pred, average="macro", zero_division=0))
            aurocs.append(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))

        row = {
            "model": model_name, "condition": condition,
            "accuracy": np.mean(accs), "f1_macro": np.mean(f1s), "auroc": np.mean(aurocs),
        }
        rows.append(row)
        print(f"  [{model_name:12s}] {condition:9s}  "
              f"acc={row['accuracy']:.4f}  f1={row['f1_macro']:.4f}  auroc={row['auroc']:.4f}")

    df = pd.DataFrame(rows)
    path_csv = os.path.join(RESULTS_DIR, "exp2_smote_metrics.csv")
    df.to_csv(path_csv, index=False, float_format="%.4f")

    # Bar chart
    metrics = ["accuracy", "f1_macro", "auroc"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    x = np.arange(2)  # RF, SVM
    width = 0.35

    for ax, metric in zip(axes, metrics):
        for i, (condition, color) in enumerate([("No SMOTE", "steelblue"), ("SMOTE", "coral")]):
            vals = df[df["condition"] == condition][metric].values
            ax.bar(x + i * width, vals, width, label=condition, color=color)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(["Random Forest", "SVM"], fontsize=11)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
        ax.set_title(metric.upper(), fontsize=12)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Effect of SMOTE on Model Performance", fontsize=14)
    plt.tight_layout()
    path_png = os.path.join(RESULTS_DIR, "exp2_smote_comparison.png")
    plt.savefig(path_png, dpi=150)
    plt.close()
    print(f"  Saved {path_csv} and {path_png}")
    return df


# ?? Experiment 3: PCA ?????????????????????????????????????????????????????????
def experiment_pca(X, y):
    print("\n" + "="*55)
    print("Experiment 3: PCA Dimensionality Reduction")
    print("="*55)

    # Find number of PCA components to retain 95% variance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_components_95 = int(np.searchsorted(cum_var, 0.95)) + 1
    print(f"  PCA: {X.shape[1]} -> {n_components_95} components (95% variance retained)")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    configs = {
        ("RandomForest", "No PCA"): make_rf(),
        ("RandomForest", f"PCA-{n_components_95}"): Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=n_components_95, random_state=RANDOM_STATE)),
            ("rf",     make_rf()),
        ]),
        ("SVM", "No PCA"): make_svm(),
        ("SVM", f"PCA-{n_components_95}"): Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=n_components_95, random_state=RANDOM_STATE)),
            ("svm",    SVC(
                kernel="rbf", C=10, gamma="scale",
                class_weight="balanced", probability=True,
                random_state=RANDOM_STATE, decision_function_shape="ovr",
            )),
        ]),
    }

    rows = []
    for (model_name, condition), model in configs.items():
        accs, f1s, aurocs = [], [], []
        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            m = clone_model(model)
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_val)
            y_prob = m.predict_proba(X_val)
            y_bin  = label_binarize(y_val, classes=[0, 1, 2, 3])
            accs.append(accuracy_score(y_val, y_pred))
            f1s.append(f1_score(y_val, y_pred, average="macro", zero_division=0))
            aurocs.append(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))

        row = {
            "model": model_name, "condition": condition,
            "accuracy": np.mean(accs), "f1_macro": np.mean(f1s), "auroc": np.mean(aurocs),
        }
        rows.append(row)
        print(f"  [{model_name:12s}] {condition:12s}  "
              f"acc={row['accuracy']:.4f}  f1={row['f1_macro']:.4f}  auroc={row['auroc']:.4f}")

    df = pd.DataFrame(rows)
    path_csv = os.path.join(RESULTS_DIR, "exp3_pca_metrics.csv")
    df.to_csv(path_csv, index=False, float_format="%.4f")

    # Bar chart
    no_pca_label = "No PCA"
    pca_label    = f"PCA-{n_components_95}"
    metrics = ["accuracy", "f1_macro", "auroc"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    x = np.arange(2)
    width = 0.35

    for ax, metric in zip(axes, metrics):
        for i, (condition, color) in enumerate([(no_pca_label, "steelblue"), (pca_label, "mediumseagreen")]):
            vals = df[df["condition"] == condition][metric].values
            ax.bar(x + i * width, vals, width, label=condition, color=color)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(["Random Forest", "SVM"], fontsize=11)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
        ax.set_title(metric.upper(), fontsize=12)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Effect of PCA ({n_components_95} components, 95% variance) on Performance", fontsize=13)
    plt.tight_layout()
    path_png = os.path.join(RESULTS_DIR, "exp3_pca_comparison.png")
    plt.savefig(path_png, dpi=150)
    plt.close()
    print(f"  Saved {path_csv} and {path_png}")
    return df


# ?? Main ??????????????????????????????????????????????????????????????????????
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X, y = load_dataset()

    df1 = experiment_learning_curves(X, y)
    df2 = experiment_smote(X, y)
    df3 = experiment_pca(X, y)

    print("\n" + "="*55)
    print("All experiments complete. Results saved to results/")
    print("="*55)


if __name__ == "__main__":
    main()

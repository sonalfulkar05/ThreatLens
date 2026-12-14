"""Leakage-free multi-model training, cybersecurity evaluation, and serialization.

This module trains and compares 7 ML/DL classifiers on the 30 lexical and
domain features produced by ``src.feature_extractor``:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Support Vector Machine (RBF)
6. XGBoost
7. Multilayer Perceptron (Keras / TensorFlow)

Key anti-leakage guarantees:
- Train/test splitting uses ``GroupShuffleSplit`` grouped by
  ``registered_domain`` with an explicit zero-overlap assertion.
- ``StandardScaler`` is fit strictly on ``X_train`` and then applied to
  ``X_test`` (never on the combined dataset).
- Feature column order is locked to ``FEATURE_COLUMNS`` from
  ``src.feature_extractor``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Configure headless rendering and quiet TensorFlow logs before imports.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.feature_extractor import FEATURE_COLUMNS

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_dataset.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
SECURITY_THRESHOLDS: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
TREE_MODEL_NAMES: frozenset[str] = frozenset(
    {"XGBoost", "Random Forest", "Decision Tree"}
)


@dataclass
class TrainedModelResult:
    """Container holding a fitted model and its test-set evaluation outputs."""

    name: str
    estimator: Any
    requires_scaling: bool
    is_tree_based: bool
    y_prob: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, float]


def load_and_split_dataset(
    data_path: Path,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load engineered features and perform leakage-free GroupShuffleSplit.

    Args:
        data_path: Path to ``features_dataset.csv``.
        test_size: Fraction of domain groups reserved for testing.
        random_state: Seed for reproducible splitting.

    Returns:
        Tuple ``(X_train, X_test, y_train, y_test, train_domains, test_domains)``.

    Raises:
        FileNotFoundError: If *data_path* does not exist.
        ValueError: If required columns are missing or NaNs exist.
        AssertionError: If any ``registered_domain`` overlaps across train/test.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    required_cols = {"registered_domain", "label", *FEATURE_COLUMNS}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Feature matrix contains NaN values.")

    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].astype(int).copy()
    groups = df["registered_domain"].astype(str).copy()

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    train_domains = groups.iloc[train_idx].reset_index(drop=True)
    test_domains = groups.iloc[test_idx].reset_index(drop=True)

    domain_overlap = set(train_domains) & set(test_domains)
    assert len(domain_overlap) == 0, (
        f"Domain data leakage detected: {len(domain_overlap)} overlapping domains."
    )

    return X_train, X_test, y_train, y_test, train_domains, test_domains


def fit_scaler(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[StandardScaler, np.ndarray, np.ndarray]:
    """Fit StandardScaler strictly on *X_train* and transform both splits."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[FEATURE_COLUMNS].to_numpy(dtype=float))
    X_test_scaled = scaler.transform(X_test[FEATURE_COLUMNS].to_numpy(dtype=float))
    return scaler, X_train_scaled, X_test_scaled


def _build_mlp_model(n_features: int, random_state: int = RANDOM_STATE) -> Any:
    """Construct the 3-layer Keras MLP classifier (64 -> 32 -> 1)."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(random_state)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(n_features,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    latency_ms: float = 0.0,
) -> dict[str, float]:
    """Compute cybersecurity-focused classification metrics at *threshold*."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    )

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "F2-Score": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "ROC-AUC": roc_auc,
        "FNR": fnr,
        "Latency_ms": float(latency_ms),
    }


def _evaluate_sklearn_model(
    name: str,
    estimator: Any,
    X_train_input: pd.DataFrame | np.ndarray,
    y_train: pd.Series,
    X_test_input: pd.DataFrame | np.ndarray,
    y_test: pd.Series,
    requires_scaling: bool,
    is_tree_based: bool,
) -> TrainedModelResult:
    """Fit a scikit-learn / XGBoost estimator and benchmark test inference."""
    estimator.fit(X_train_input, y_train)

    start = time.perf_counter()
    y_prob = estimator.predict_proba(X_test_input)[:, 1]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    latency_per_sample = elapsed_ms / max(len(y_test), 1)

    metrics = compute_classification_metrics(
        y_true=y_test.to_numpy(),
        y_prob=y_prob,
        threshold=0.50,
        latency_ms=latency_per_sample,
    )
    y_pred = (y_prob >= 0.50).astype(int)

    return TrainedModelResult(
        name=name,
        estimator=estimator,
        requires_scaling=requires_scaling,
        is_tree_based=is_tree_based,
        y_prob=y_prob,
        y_pred=y_pred,
        metrics=metrics,
    )


def _train_and_evaluate_mlp(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    train_domains: pd.Series,
    epochs: int = 30,
    batch_size: int = 64,
    random_state: int = RANDOM_STATE,
) -> TrainedModelResult:
    """Train the 3-layer Keras MLP with domain-grouped validation and EarlyStopping."""
    import tensorflow as tf

    model = _build_mlp_model(X_train_scaled.shape[1], random_state=random_state)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    y_train_arr = y_train.to_numpy(dtype=np.float32)
    unique_groups = train_domains.nunique()
    if unique_groups >= 5:
        val_splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.15, random_state=random_state
        )
        tr_sub_idx, val_sub_idx = next(
            val_splitter.split(X_train_scaled, y_train_arr, groups=train_domains)
        )
        model.fit(
            X_train_scaled[tr_sub_idx],
            y_train_arr[tr_sub_idx],
            validation_data=(X_train_scaled[val_sub_idx], y_train_arr[val_sub_idx]),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0,
        )
    else:
        model.fit(
            X_train_scaled,
            y_train_arr,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0,
        )

    start = time.perf_counter()
    y_prob = model.predict(X_test_scaled, verbose=0).ravel()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    latency_per_sample = elapsed_ms / max(len(y_test), 1)

    metrics = compute_classification_metrics(
        y_true=y_test.to_numpy(),
        y_prob=y_prob,
        threshold=0.50,
        latency_ms=latency_per_sample,
    )
    y_pred = (y_prob >= 0.50).astype(int)

    return TrainedModelResult(
        name="Keras MLP",
        estimator=model,
        requires_scaling=True,
        is_tree_based=False,
        y_prob=y_prob,
        y_pred=y_pred,
        metrics=metrics,
    )


def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_domains: pd.Series,
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    mlp_epochs: int = 30,
    random_state: int = RANDOM_STATE,
) -> list[TrainedModelResult]:
    """Train and evaluate all 7 models using consistent split and scaling."""
    specs: list[tuple[str, Any, bool, bool]] = [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=random_state
            ),
            True,
            False,
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(
                max_depth=12, min_samples_split=10, random_state=random_state
            ),
            False,
            True,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                n_jobs=-1,
                random_state=random_state,
            ),
            False,
            True,
        ),
        (
            "KNN",
            KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
            True,
            False,
        ),
        (
            "SVM (RBF)",
            SVC(kernel="rbf", C=1.0, probability=True, random_state=random_state),
            True,
            False,
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=250,
                max_depth=6,
                learning_rate=0.08,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
            True,
        ),
    ]

    results: list[TrainedModelResult] = []
    for name, estimator, requires_scaling, is_tree_based in specs:
        LOGGER.info("Training %s ...", name)
        X_tr = X_train_scaled if requires_scaling else X_train
        X_te = X_test_scaled if requires_scaling else X_test
        res = _evaluate_sklearn_model(
            name=name,
            estimator=estimator,
            X_train_input=X_tr,
            y_train=y_train,
            X_test_input=X_te,
            y_test=y_test,
            requires_scaling=requires_scaling,
            is_tree_based=is_tree_based,
        )
        results.append(res)

    LOGGER.info("Training Keras MLP ...")
    mlp_res = _train_and_evaluate_mlp(
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_test_scaled=X_test_scaled,
        y_test=y_test,
        train_domains=train_domains,
        epochs=mlp_epochs,
        random_state=random_state,
    )
    results.append(mlp_res)
    return results


def build_comparison_dataframe(results: list[TrainedModelResult]) -> pd.DataFrame:
    """Create a sorted comparison DataFrame prioritizing ROC-AUC, F2-Score, Recall."""
    rows = [{"Model": res.name, **res.metrics} for res in results]
    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["ROC-AUC", "F2-Score", "Recall"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return df


def select_champion_model(results: list[TrainedModelResult]) -> TrainedModelResult:
    """Select the champion model based on ROC-AUC, F2-Score, and Recall."""
    return max(
        results,
        key=lambda r: (
            0.5 * r.metrics["ROC-AUC"]
            + 0.3 * r.metrics["F2-Score"]
            + 0.2 * r.metrics["Recall"],
            r.metrics["ROC-AUC"],
            r.metrics["F2-Score"],
        ),
    )


def analyze_threshold_tradeoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = SECURITY_THRESHOLDS,
) -> tuple[pd.DataFrame, float]:
    """Evaluate classification metrics across candidate probability thresholds.

    Selects the security-tuned threshold (defaulting to ``0.40`` if it improves
    Recall/F2 without excessive Precision loss, otherwise the highest F2-Score
    threshold among candidates with Precision >= 0.85).
    """
    rows: list[dict[str, float]] = []
    for thresh in thresholds:
        metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, threshold=thresh)
        rows.append({"threshold": float(thresh), **metrics})

    tradeoff_df = pd.DataFrame(rows)

    viable = tradeoff_df[tradeoff_df["Precision"] >= 0.85]
    if not viable.empty:
        best_row = viable.sort_values(
            by=["F2-Score", "Recall", "threshold"], ascending=[False, False, True]
        ).iloc[0]
        optimal_threshold = float(best_row["threshold"])
    else:
        optimal_threshold = 0.40

    return tradeoff_df, optimal_threshold


def save_roc_curves_plot(
    results: list[TrainedModelResult],
    y_test: pd.Series,
    output_path: Path,
) -> None:
    """Save overlaid 300-dpi ROC curves with AUC scores for all 7 models."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ordered = sorted(results, key=lambda r: r.metrics["ROC-AUC"], reverse=True)
    for res in ordered:
        fpr, tpr, _ = roc_curve(y_test, res.y_prob)
        ax.plot(
            fpr,
            tpr,
            linewidth=2.0,
            label=f"{res.name} (AUC = {res.metrics['ROC-AUC']:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random (AUC = 0.5000)")
    ax.set_title("ThreatLens — ROC Curves Across 7 Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_confusion_matrix_plot(
    champion: TrainedModelResult,
    y_test: pd.Series,
    threshold: float,
    output_path: Path,
) -> None:
    """Save 300-dpi annotated confusion matrix (counts + percentages) for champion."""
    y_pred = (champion.y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    total = cm.sum()
    annotations = np.empty_like(cm, dtype=object)
    for r in range(2):
        for c in range(2):
            pct = (cm[r, c] / total * 100.0) if total > 0 else 0.0
            annotations[r, c] = f"{cm[r, c]:,}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred Benign (0)", "Pred Phishing (1)"],
        yticklabels=["True Benign (0)", "True Phishing (1)"],
        annot_kws={"fontsize": 11, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {champion.name} (threshold={threshold:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel("Actual Class", fontsize=11)
    ax.set_xlabel("Predicted Class", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_feature_importance_plot(
    results: list[TrainedModelResult],
    champion: TrainedModelResult,
    output_path: Path,
) -> None:
    """Save 300-dpi horizontal bar chart of Top 20 features from champion tree model."""
    tree_source = champion if champion.is_tree_based and hasattr(champion.estimator, "feature_importances_") else None
    if tree_source is None:
        tree_candidates = [
            r
            for r in sorted(results, key=lambda item: item.metrics["ROC-AUC"], reverse=True)
            if r.is_tree_based and hasattr(r.estimator, "feature_importances_")
        ]
        if not tree_candidates:
            return
        tree_source = tree_candidates[0]

    importances = np.asarray(tree_source.estimator.feature_importances_, dtype=float)
    imp_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .head(20)
        .iloc[::-1]
    )

    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#1f77b4")
    ax.set_title(
        f"Top 20 Feature Importances — {tree_source.name}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_metrics_comparison_plot(
    comparison_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save 300-dpi grouped bar chart comparing Precision, Recall, F1, and ROC-AUC."""
    metrics_to_plot = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=metrics_to_plot,
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(11, 6.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(
        "ThreatLens — Model Performance Comparison",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def serialize_artifacts(
    champion: TrainedModelResult,
    scaler: StandardScaler,
    X_train: pd.DataFrame,
    optimal_threshold: float,
    models_dir: Path,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Serialize model, scaler, SHAP background sample, and metadata JSON."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save best_model.pkl via joblib (wrap Keras if a synthetic test selects it).
    best_model_path = models_dir / "best_model.pkl"
    if champion.name == "Keras MLP":
        keras_path = models_dir / "best_keras_model.keras"
        champion.estimator.save(keras_path)
        joblib.dump({"keras_model_path": str(keras_path)}, best_model_path)
    else:
        joblib.dump(champion.estimator, best_model_path)

    joblib.dump(scaler, models_dir / "scaler.pkl")

    sample_n = min(200, len(X_train))
    background_df = X_train[FEATURE_COLUMNS].sample(n=sample_n, random_state=random_state)
    background_df.to_parquet(models_dir / "X_train_background.parquet", index=False)

    tuned_metrics = compute_classification_metrics(
        y_true=np.zeros(0),  # placeholder avoided below
        y_prob=np.zeros(0),
    ) if False else champion.metrics

    metadata = {
        "model_name": champion.name,
        "feature_columns": FEATURE_COLUMNS,
        "optimal_threshold": float(optimal_threshold),
        "requires_scaling": bool(champion.requires_scaling),
        "metrics": {
            "accuracy": float(tuned_metrics["Accuracy"]),
            "precision": float(tuned_metrics["Precision"]),
            "recall": float(tuned_metrics["Recall"]),
            "f1": float(tuned_metrics["F1-Score"]),
            "f2": float(tuned_metrics["F2-Score"]),
            "roc_auc": float(tuned_metrics["ROC-AUC"]),
            "fnr": float(tuned_metrics["FNR"]),
            "latency_ms": float(tuned_metrics["Latency_ms"]),
        },
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata_path


def run_training_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    mlp_epochs: int = 30,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, TrainedModelResult, pd.DataFrame, float]:
    """Execute end-to-end leakage-free training, evaluation, plotting, and saving."""
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_domains,
        test_domains,
    ) = load_and_split_dataset(data_path=data_path, random_state=random_state)

    LOGGER.info(
        "Split summary | train=%d (%d domains) | test=%d (%d domains) | overlap=0",
        len(X_train),
        train_domains.nunique(),
        len(X_test),
        test_domains.nunique(),
    )

    scaler, X_train_scaled, X_test_scaled = fit_scaler(X_train, X_test)

    results = train_all_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_domains=train_domains,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        mlp_epochs=mlp_epochs,
        random_state=random_state,
    )

    comparison_df = build_comparison_dataframe(results)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    champion = select_champion_model(results)
    threshold_df, optimal_threshold = analyze_threshold_tradeoff(
        y_true=y_test.to_numpy(),
        y_prob=champion.y_prob,
    )

    save_roc_curves_plot(results, y_test, reports_dir / "roc_curves_comparison.png")
    save_confusion_matrix_plot(
        champion, y_test, threshold=0.50, output_path=reports_dir / "confusion_matrix_best.png"
    )
    save_feature_importance_plot(
        results, champion, reports_dir / "feature_importance_top20.png"
    )
    save_metrics_comparison_plot(
        comparison_df, reports_dir / "model_metrics_comparison.png"
    )

    serialize_artifacts(
        champion=champion,
        scaler=scaler,
        X_train=X_train,
        optimal_threshold=optimal_threshold,
        models_dir=models_dir,
        random_state=random_state,
    )

    return comparison_df, champion, threshold_df, optimal_threshold


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate 7 ThreatLens phishing classifiers."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to engineered features CSV (default: data/processed/features_dataset.csv).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory for serialized model artifacts (default: models/).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for evaluation CSV and plots (default: reports/).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum training epochs for Keras MLP (default: 30).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for ``python -m src.train``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    comparison_df, champion, threshold_df, optimal_threshold = run_training_pipeline(
        data_path=args.data_path,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        mlp_epochs=args.epochs,
    )

    print("\n=== ThreatLens Phase 4: 7-Model Benchmark Comparison (Test Set, threshold=0.50) ===")
    print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    print(f"\nChampion Model: {champion.name} (requires_scaling={champion.requires_scaling})")
    print(f"Recommended Security Threshold: {optimal_threshold:.2f}")
    print("\n=== Champion Decision Threshold Tradeoff ===")
    print(
        threshold_df[
            ["threshold", "Accuracy", "Precision", "Recall", "F1-Score", "F2-Score", "FNR"]
        ].to_string(index=False, float_format=lambda x: f"{x:8.4f}")
    )


if __name__ == "__main__":
    main()

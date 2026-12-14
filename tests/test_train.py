"""Unit tests for ThreatLens leakage-free training and artifact serialization."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.feature_extractor import FEATURE_COLUMNS, extract_features_batch
from src.train import (
    TrainedModelResult,
    analyze_threshold_tradeoff,
    compute_classification_metrics,
    fit_scaler,
    load_and_split_dataset,
    serialize_artifacts,
)


def _build_synthetic_features_csv(csv_path: Path, n_domains: int = 30) -> Path:
    """Create a small synthetic multi-URL-per-domain dataset for fast tests."""
    rows: list[dict[str, object]] = []
    for idx in range(n_domains):
        if idx % 2 == 0:
            domain = f"trusted-site-{idx}.org"
            for sub in ("", "docs.", "www."):
                rows.append(
                    {
                        "url": f"https://{sub}{domain}/about/page-{idx}",
                        "registered_domain": domain,
                        "label": 0,
                    }
                )
        else:
            domain = f"phish-alert-{idx}.xyz"
            for path in ("/login/verify", "/signin/account", "/update/secure"):
                rows.append(
                    {
                        "url": f"http://https-paypal.{domain}{path}?id={idx}999",
                        "registered_domain": domain,
                        "label": 1,
                    }
                )

    raw_df = pd.DataFrame(rows)
    features_df = extract_features_batch(raw_df, url_col="url")
    features_df.to_csv(csv_path, index=False)
    return csv_path


def test_group_shuffle_split_zero_domain_overlap(tmp_path: Path) -> None:
    """Verify GroupShuffleSplit prevents registered_domain overlap and locks columns."""
    csv_path = _build_synthetic_features_csv(tmp_path / "features.csv", n_domains=30)

    X_train, X_test, y_train, y_test, train_domains, test_domains = load_and_split_dataset(
        data_path=csv_path, test_size=0.2, random_state=42
    )

    assert len(set(train_domains) & set(test_domains)) == 0
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert list(X_test.columns) == FEATURE_COLUMNS
    assert len(X_train) + len(X_test) == 90
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_fit_scaler_zero_leakage(tmp_path: Path) -> None:
    """Verify StandardScaler statistics are computed strictly on X_train."""
    csv_path = _build_synthetic_features_csv(tmp_path / "features.csv", n_domains=30)
    X_train, X_test, _, _, _, _ = load_and_split_dataset(csv_path)

    scaler, X_train_scaled, X_test_scaled = fit_scaler(X_train, X_test)

    expected_train_means = X_train[FEATURE_COLUMNS].to_numpy(dtype=float).mean(axis=0)
    assert np.allclose(scaler.mean_, expected_train_means)
    assert np.allclose(X_train_scaled.mean(axis=0), 0.0, atol=1e-7)
    assert X_test_scaled.shape == (len(X_test), len(FEATURE_COLUMNS))


def test_serialization_prediction_parity_and_metadata(tmp_path: Path) -> None:
    """Verify serialized model, scaler, background, and metadata match training."""
    csv_path = _build_synthetic_features_csv(tmp_path / "features.csv", n_domains=40)
    X_train, X_test, y_train, y_test, _, _ = load_and_split_dataset(csv_path)
    scaler, _, _ = fit_scaler(X_train, X_test)

    clf = XGBClassifier(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    metrics = compute_classification_metrics(
        y_true=y_test.to_numpy(),
        y_prob=y_prob,
        threshold=0.50,
        latency_ms=0.05,
    )

    champion = TrainedModelResult(
        name="XGBoost",
        estimator=clf,
        requires_scaling=False,
        is_tree_based=True,
        y_prob=y_prob,
        y_pred=(y_prob >= 0.50).astype(int),
        metrics=metrics,
    )

    models_dir = tmp_path / "models"
    metadata_path = serialize_artifacts(
        champion=champion,
        scaler=scaler,
        X_train=X_train,
        optimal_threshold=0.40,
        models_dir=models_dir,
    )

    loaded_model = joblib.load(models_dir / "best_model.pkl")
    loaded_scaler = joblib.load(models_dir / "scaler.pkl")
    background_df = pd.read_parquet(models_dir / "X_train_background.parquet")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    reloaded_probs = loaded_model.predict_proba(X_test)[:, 1]
    assert np.allclose(reloaded_probs, y_prob)
    assert np.allclose(loaded_scaler.mean_, scaler.mean_)
    assert list(background_df.columns) == FEATURE_COLUMNS
    assert len(background_df) == min(200, len(X_train))

    assert metadata["model_name"] == "XGBoost"
    assert metadata["feature_columns"] == FEATURE_COLUMNS
    assert metadata["optimal_threshold"] == pytest.approx(0.40)
    assert metadata["requires_scaling"] is False
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert key in metadata["metrics"]


def test_analyze_threshold_tradeoff_recall_monotonic() -> None:
    """Verify lower probability thresholds yield >= Recall than higher thresholds."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.20, 0.35, 0.48, 0.42, 0.55, 0.80, 0.90])

    tradeoff_df, opt_thresh = analyze_threshold_tradeoff(y_true, y_prob)
    recall_at_40 = float(tradeoff_df.loc[tradeoff_df["threshold"] == 0.40, "Recall"].iloc[0])
    recall_at_50 = float(tradeoff_df.loc[tradeoff_df["threshold"] == 0.50, "Recall"].iloc[0])

    assert recall_at_40 >= recall_at_50
    assert 0.30 <= opt_thresh <= 0.60

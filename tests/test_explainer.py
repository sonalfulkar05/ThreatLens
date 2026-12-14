"""Unit tests for ThreatLens SHAP local and global explainability."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.explainer import (
    FEATURE_DESCRIPTIONS,
    PhishExplainer,
    _extract_positive_shap_and_base,
    format_feature_description,
    generate_global_shap_summary,
)
from src.feature_extractor import FEATURE_COLUMNS, extract_features_batch


def _create_mini_feature_frame() -> pd.DataFrame:
    """Build a small deterministic feature DataFrame for fast offline tests."""
    urls = [
        ("https://www.wikipedia.org/wiki/Machine_learning", 0),
        ("https://docs.python.org/3/library/urllib.parse.html", 0),
        ("https://www.github.com/features", 0),
        ("https://news.ycombinator.com/news", 0),
        ("https://support.mozilla.org/en-US/kb/firefox", 0),
        ("https://www.kernel.org/doc/html/latest/", 0),
        ("http://192.168.1.55:8080/login/verify?user=test", 1),
        ("http://https-paypal-secure.xyz/auth@evil.tk/signin", 1),
        ("http://verify-account-update.tk/login.php?id=99182", 1),
        ("http://10.0.0.15:8443/wallet/confirm?token=abc12345", 1),
        ("http://secure-banking-login.gq/password/reset", 1),
        ("http://credential-support.cf/signin?ref=998877", 1),
    ]
    raw_df = pd.DataFrame(
        {
            "url": [u for u, _ in urls],
            "registered_domain": [f"dom-{i}.test" for i in range(len(urls))],
            "label": [lbl for _, lbl in urls],
        }
    )
    return extract_features_batch(raw_df)


def _save_mock_artifacts(
    models_dir: Path,
    model_name: str,
    estimator: object,
    requires_scaling: bool,
    features_df: pd.DataFrame,
    scaler: StandardScaler | None = None,
) -> None:
    """Persist mock model artifacts in *models_dir* for PhishExplainer tests."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, models_dir / "best_model.pkl")
    if scaler is not None:
        joblib.dump(scaler, models_dir / "scaler.pkl")
    features_df[FEATURE_COLUMNS].to_parquet(
        models_dir / "X_train_background.parquet", index=False
    )
    metadata = {
        "model_name": model_name,
        "feature_columns": FEATURE_COLUMNS,
        "optimal_threshold": 0.40,
        "requires_scaling": requires_scaling,
        "metrics": {
            "accuracy": 0.95,
            "precision": 0.95,
            "recall": 0.95,
            "f1": 0.95,
            "roc_auc": 0.98,
        },
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def test_feature_descriptions_cover_all_30_features() -> None:
    """Verify every feature in FEATURE_COLUMNS has a human-readable description."""
    assert set(FEATURE_DESCRIPTIONS.keys()) == set(FEATURE_COLUMNS)
    assert len(FEATURE_DESCRIPTIONS) == 30

    assert "Missing HTTPS" in format_feature_description("is_https", 0, 0.45)
    assert "valid HTTPS" in format_feature_description("is_https", 1, -0.30)
    assert "registered domain name" in format_feature_description("has_ip_address", 0, -0.10)
    assert "raw IP address" in format_feature_description("has_ip_address", 1, 0.80)
    assert "No high-risk phishing keywords" in format_feature_description("sensitive_keyword_count", 0, 0.12)
    assert "Bare registered domain" in format_feature_description("subdomain_depth", 0, 0.50)


def test_extract_positive_shap_shapes_across_versions() -> None:
    """Verify SHAP output normalizer handles 2D, 3D, and list binary outputs."""
    sv_2d = np.array([[0.1, -0.2, 0.3]])
    out_2d, base_2d = _extract_positive_shap_and_base(sv_2d, np.float32(-0.5))
    assert out_2d.shape == (1, 3)
    assert np.allclose(out_2d, sv_2d)
    assert base_2d == -0.5

    sv_3d = np.zeros((2, 3, 2))
    sv_3d[:, :, 0] = -0.4
    sv_3d[:, :, 1] = 0.4
    out_3d, base_3d = _extract_positive_shap_and_base(sv_3d, np.array([-0.2, 0.2]))
    assert out_3d.shape == (2, 3)
    assert np.allclose(out_3d, 0.4)
    assert base_3d == 0.2

    sv_list = [np.full((1, 3), -0.6), np.full((1, 3), 0.6)]
    out_list, base_list = _extract_positive_shap_and_base(sv_list, [-0.1, 0.1])
    assert out_list.shape == (1, 3)
    assert np.allclose(out_list, 0.6)
    assert base_list == 0.1


def test_phish_explainer_tree_model_local_and_global(tmp_path: Path) -> None:
    """Verify TreeExplainer selection, local explanation schema, and global plot."""
    df = _create_mini_feature_frame()
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    rf = RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42)
    rf.fit(X, y)

    models_dir = tmp_path / "models"
    _save_mock_artifacts(
        models_dir=models_dir,
        model_name="Random Forest",
        estimator=rf,
        requires_scaling=False,
        features_df=df,
    )

    explainer = PhishExplainer(models_dir=models_dir)
    assert explainer.explainer_type == "TreeExplainer"

    result = explainer.explain_url("http://192.168.1.55:8080/login/verify?user=test")
    # Ensure fully JSON-serializable
    serialized = json.dumps(result)
    assert isinstance(serialized, str)

    assert result["url"] == "http://192.168.1.55:8080/login/verify?user=test"
    assert result["prediction"] in {"Phishing", "Legitimate"}
    assert result["label"] in {0, 1}
    assert 0.0 <= result["phishing_probability"] <= 1.0
    assert result["threshold_used"] == 0.4
    assert isinstance(result["base_value"], float)
    assert len(result["top_risk_factors"]) <= 5
    assert len(result["top_safe_factors"]) <= 3
    assert all(item["shap_value"] > 0 for item in result["top_risk_factors"])
    assert all(item["shap_value"] < 0 for item in result["top_safe_factors"])
    for item in [*result["top_risk_factors"], *result["top_safe_factors"]]:
        assert set(item.keys()) == {"feature", "value", "shap_value", "description"}

    summary_path = generate_global_shap_summary(
        explainer=explainer,
        data_path=tmp_path / "missing.csv",  # exercises background_df fallback
        output_path=tmp_path / "reports" / "shap_summary.png",
        max_samples=12,
    )
    assert summary_path.exists()
    assert summary_path.stat().st_size > 1000


def test_phish_explainer_scaled_linear_fallback(tmp_path: Path) -> None:
    """Verify scaled non-tree model fallback uses scaler and returns raw values."""
    df = _create_mini_feature_frame()
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.to_numpy(dtype=float))
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_scaled, y)

    models_dir = tmp_path / "models"
    _save_mock_artifacts(
        models_dir=models_dir,
        model_name="Logistic Regression",
        estimator=lr,
        requires_scaling=True,
        features_df=df,
        scaler=scaler,
    )

    explainer = PhishExplainer(models_dir=models_dir)
    assert explainer.explainer_type == "LinearExplainer"

    result = explainer.explain_url("http://https-paypal-secure.xyz/auth@evil.tk/signin")
    assert result["prediction"] == "Phishing"
    assert result["label"] == 1
    assert len(result["top_risk_factors"]) > 0
    # Raw unscaled values (e.g. integers >= 0) should be preserved in explanations
    for item in result["top_risk_factors"]:
        assert item["feature"] in FEATURE_COLUMNS
        assert item["value"] >= 0

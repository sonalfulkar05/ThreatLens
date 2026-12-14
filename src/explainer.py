"""Explainable AI (SHAP) module for ThreatLens local and global interpretability.

This module loads the trained champion model, feature scaler, and metadata from
``models/`` once inside :class:`PhishExplainer` so FastAPI and Streamlit can serve
real-time predictions accompanied by human-readable cybersecurity explanations.

It supports:
- **Local Explainability** via ``PhishExplainer.explain_url(url)``, returning
  structured top risk factors (pushing toward Phishing) and top safe factors
  (pushing toward Legitimate) translated into plain-English security insights.
- **Global Explainability** via ``generate_global_shap_summary()``, rendering a
  300-dpi beeswarm summary plot to ``reports/shap_summary.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.feature_extractor import FEATURE_COLUMNS, extract_url_features

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_dataset.csv"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "shap_summary.png"

TREE_MODEL_NAMES: frozenset[str] = frozenset(
    {"XGBoost", "Random Forest", "Decision Tree"}
)

# Plain-English cybersecurity descriptions for all 30 features in FEATURE_COLUMNS.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "url_length": "Unusual overall URL character length",
    "hostname_length": "Length of the full domain/hostname",
    "path_length": "Length of the URL path component",
    "query_length": "Length of the URL query string",
    "registered_domain_length": "Length of the registered domain name",
    "subdomain_depth": "Excessive subdomain nesting",
    "path_depth": "Depth of directory segments in the URL path",
    "longest_token_length": "Long concatenated alphanumeric word/token in URL",
    "dot_count": "High number of '.' characters in the URL",
    "hyphen_count": "High number of '-' hyphens in the URL",
    "hostname_hyphen_count": "Hyphens inside hostname (common in brand spoofing)",
    "underscore_count": "Number of '_' underscore characters in the URL",
    "slash_count": "Number of '/' path delimiters in the URL",
    "question_mark_count": "Number of '?' query delimiters in the URL",
    "equal_count": "Number of '=' parameter assignments in the URL",
    "ampersand_count": "Number of '&' query parameter separators",
    "at_symbol_present": "Contains '@' symbol used to obscure the true destination host",
    "digit_count": "High number of numeric digits in the URL",
    "digit_ratio": "High proportion of numeric digits in the URL",
    "hostname_digit_count": "Numeric digits embedded inside the hostname",
    "special_char_ratio": "Proportion of non-alphanumeric special characters in URL",
    "url_shannon_entropy": "Unusually high character randomness (entropy) in URL",
    "hostname_shannon_entropy": "Unusually high character randomness (entropy) in domain",
    "is_https": "Missing HTTPS encryption",
    "https_in_domain": "Embeds 'http/https' inside the domain name to spoof security",
    "has_ip_address": "Uses a raw IP address instead of a registered domain name",
    "has_port": "Specifies an explicit non-standard network port",
    "is_shortened_url": "Uses a known URL shortener that masks the final destination",
    "is_suspicious_tld": "Uses a top-level domain frequently abused in phishing campaigns",
    "sensitive_keyword_count": "Contains high-risk phishing keywords (e.g., login, verify, secure)",
}

_SAFE_BINARY_DESCRIPTIONS: dict[str, str] = {
    "at_symbol_present": "No '@' redirection symbol present",
    "https_in_domain": "No spoofed 'http/https' token embedded in domain",
    "has_ip_address": "Uses a registered domain name rather than a raw IP address",
    "has_port": "No explicit non-standard network port specified",
    "is_shortened_url": "Direct URL (does not mask destination via URL shortener)",
    "is_suspicious_tld": "Uses a standard/low-abuse top-level domain",
}


def format_feature_description(
    feature: str,
    value: float | int,
    shap_value: float,
) -> str:
    """Translate a feature name, value, and SHAP direction into plain English."""
    num_val = float(value)

    if feature == "is_https":
        if num_val == 0 and shap_value > 0:
            return "Missing HTTPS encryption"
        if num_val == 1 and shap_value < 0:
            return "Uses valid HTTPS protocol"
        return "HTTPS encryption indicator"

    if feature in _SAFE_BINARY_DESCRIPTIONS:
        if int(round(num_val)) == 0:
            return _SAFE_BINARY_DESCRIPTIONS[feature]
        return FEATURE_DESCRIPTIONS[feature]

    if feature == "sensitive_keyword_count":
        if int(round(num_val)) == 0:
            return "No high-risk phishing keywords detected in URL"
        return FEATURE_DESCRIPTIONS[feature]

    if feature == "subdomain_depth":
        depth = int(round(num_val))
        if depth == 0:
            return "Bare registered domain (no subdomain prefix)"
        if depth == 1:
            return "Single subdomain level (e.g., www)"
        return f"Deep subdomain nesting ({depth} levels)"

    if feature == "longest_token_length":
        tok_len = int(round(num_val))
        if tok_len >= 15:
            return f"Long concatenated alphanumeric token ({tok_len} chars)"
        return f"Short/moderate alphanumeric token length ({tok_len} chars)"

    if feature in {"digit_count", "hostname_digit_count"}:
        count = int(round(num_val))
        target = "hostname" if feature == "hostname_digit_count" else "URL"
        if count == 0:
            return f"No numeric digits in {target}"
        return f"Contains {count} numeric digit(s) in {target}"

    if feature == "digit_ratio":
        if num_val == 0.0:
            return "Zero numeric digits in URL"
        return f"Numeric digit density in URL ({num_val:.1%})"

    if feature in {"hyphen_count", "hostname_hyphen_count"}:
        count = int(round(num_val))
        target = "hostname" if feature == "hostname_hyphen_count" else "URL"
        if count == 0:
            return f"No hyphens in {target}"
        if feature == "hostname_hyphen_count":
            return f"Contains {count} hyphen(s) in hostname (common in brand spoofing)"
        return f"Contains {count} hyphen(s) in URL"

    if feature == "underscore_count":
        count = int(round(num_val))
        if count == 0:
            return "No '_' underscores in URL"
        return f"Contains {count} '_' underscore(s) in URL"

    if feature == "url_shannon_entropy":
        return (
            "Unusually high character randomness (entropy) in URL"
            if shap_value > 0
            else "Normal/predictable character entropy in URL"
        )

    if feature == "hostname_shannon_entropy":
        return (
            "Unusually high character randomness (entropy) in domain"
            if shap_value > 0
            else "Normal/predictable character entropy in domain"
        )

    if feature in {
        "url_length",
        "hostname_length",
        "path_length",
        "query_length",
        "registered_domain_length",
    }:
        label_name = feature.replace("_", " ")
        if shap_value < 0:
            return f"Typical {label_name} ({int(round(num_val))} chars) matching legitimate URLs"
        return f"Distinctive {label_name} ({int(round(num_val))} chars)"

    return FEATURE_DESCRIPTIONS.get(feature, feature.replace("_", " ").capitalize())


def _to_python_scalar(value: float | int | np.number) -> float | int:
    """Convert NumPy scalars cleanly to native Python int or float."""
    if isinstance(value, (np.integer, int)):
        return int(value)
    return float(value)


def _is_tree_model(model: Any, model_name: str) -> bool:
    """Return True if *model* supports exact ``shap.TreeExplainer``."""
    if model_name in TREE_MODEL_NAMES:
        return True
    module_name = type(model).__module__
    class_name = type(model).__name__
    if isinstance(model, DecisionTreeClassifier):
        return True
    if "xgboost" in module_name or "XGB" in class_name:
        return True
    if "sklearn.ensemble" in module_name and hasattr(model, "estimators_"):
        return True
    return False


def _load_background_frame(models_dir: Path, feature_columns: list[str]) -> pd.DataFrame | None:
    """Load background reference data from ``X_train_background.parquet`` or ``.csv``."""
    parquet_path = models_dir / "X_train_background.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        return df[feature_columns]

    csv_path = models_dir / "X_train_background.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        return df[feature_columns]

    return None


def _extract_positive_shap_and_base(
    raw_shap_values: Any,
    raw_expected_value: Any,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP values across SHAP versions to (n_samples, n_features) for class 1."""
    if hasattr(raw_shap_values, "values"):
        values = np.asarray(raw_shap_values.values, dtype=float)
        if getattr(raw_shap_values, "base_values", None) is not None:
            raw_expected_value = raw_shap_values.base_values
    elif isinstance(raw_shap_values, list):
        target = raw_shap_values[1] if len(raw_shap_values) > 1 else raw_shap_values[0]
        values = np.asarray(target, dtype=float)
    else:
        values = np.asarray(raw_shap_values, dtype=float)

    if values.ndim == 3:
        # Binary classifiers in newer SHAP versions may return (n_samples, n_features, 2).
        class_idx = 1 if values.shape[2] > 1 else 0
        values = values[:, :, class_idx]
    elif values.ndim == 1:
        values = values.reshape(1, -1)

    expected_arr = np.asarray(raw_expected_value, dtype=float).ravel()
    if expected_arr.size >= 2:
        base_value = float(expected_arr[1])
    elif expected_arr.size == 1:
        base_value = float(expected_arr[0])
    else:
        base_value = 0.0

    return values, base_value


class PhishExplainer:
    """Reusable predictor + SHAP local explainer for ThreatLens URLs."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        metadata_path = self.models_dir / "model_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

        self.metadata: dict[str, Any] = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        self.model_name: str = str(self.metadata["model_name"])
        self.feature_columns: list[str] = list(
            self.metadata.get("feature_columns", FEATURE_COLUMNS)
        )
        self.optimal_threshold: float = float(
            self.metadata.get("optimal_threshold", 0.50)
        )
        self.requires_scaling: bool = bool(
            self.metadata.get("requires_scaling", False)
        )

        model_path = self.models_dir / "best_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Serialized model not found: {model_path}")
        loaded_model = joblib.load(model_path)

        self._is_keras = False
        if isinstance(loaded_model, dict) and "keras_model_path" in loaded_model:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(loaded_model["keras_model_path"])
            self._is_keras = True
        else:
            self.model = loaded_model

        scaler_path = self.models_dir / "scaler.pkl"
        self.scaler = joblib.load(scaler_path) if scaler_path.exists() else None
        if self.requires_scaling and self.scaler is None:
            raise FileNotFoundError(
                f"Model requires scaling but scaler.pkl was not found in {self.models_dir}"
            )

        self.background_df = _load_background_frame(
            self.models_dir, self.feature_columns
        )
        self.explainer, self.explainer_type = self._initialize_explainer()

    def _prepare_model_input(self, features_df: pd.DataFrame) -> pd.DataFrame | np.ndarray:
        """Apply StandardScaler if required by the loaded champion model."""
        ordered_df = features_df[self.feature_columns]
        if self.requires_scaling and self.scaler is not None:
            return self.scaler.transform(ordered_df.to_numpy(dtype=float))
        return ordered_df

    def _predict_positive_proba(self, model_input: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict class-1 (Phishing) probability across sklearn, XGBoost, and Keras."""
        if self._is_keras:
            return np.asarray(self.model.predict(model_input, verbose=0), dtype=float).ravel()
        probs = self.model.predict_proba(model_input)
        return np.asarray(probs[:, 1], dtype=float).ravel()

    def _initialize_explainer(self) -> tuple[Any, str]:
        """Select TreeExplainer for tree models or Linear/KernelExplainer otherwise."""
        if not self._is_keras and _is_tree_model(self.model, self.model_name):
            LOGGER.info("Initializing shap.TreeExplainer for %s", self.model_name)
            return shap.TreeExplainer(self.model), "TreeExplainer"

        if self.background_df is None or self.background_df.empty:
            raise FileNotFoundError(
                f"Non-tree model {self.model_name!r} requires X_train_background in {self.models_dir}"
            )

        bg_input = self._prepare_model_input(self.background_df)

        if isinstance(self.model, LogisticRegression) or (
            hasattr(self.model, "coef_") and not self._is_keras
        ):
            LOGGER.info("Initializing shap.LinearExplainer for %s", self.model_name)
            return shap.LinearExplainer(self.model, bg_input), "LinearExplainer"

        LOGGER.info("Initializing shap.KernelExplainer for %s", self.model_name)
        sample_size = min(50, len(self.background_df))
        if isinstance(bg_input, pd.DataFrame):
            bg_sample = bg_input.sample(n=sample_size, random_state=42)
        else:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(bg_input), size=sample_size, replace=False)
            bg_sample = bg_input[idx]

        def _predict_fn(data: np.ndarray) -> np.ndarray:
            if not self.requires_scaling and isinstance(bg_input, pd.DataFrame):
                frame = pd.DataFrame(data, columns=self.feature_columns)
                return self._predict_positive_proba(frame)
            return self._predict_positive_proba(data)

        return shap.KernelExplainer(_predict_fn, bg_sample), "KernelExplainer"

    def compute_shap_matrix(
        self,
        features_df: pd.DataFrame,
    ) -> tuple[np.ndarray, float]:
        """Compute class-1 SHAP value matrix for a DataFrame of engineered features."""
        model_input = self._prepare_model_input(features_df)
        if self.explainer_type == "KernelExplainer":
            raw_sv = self.explainer.shap_values(np.asarray(model_input, dtype=float), silent=True)
        else:
            raw_sv = self.explainer.shap_values(model_input)
        return _extract_positive_shap_and_base(raw_sv, self.explainer.expected_value)

    def explain_url(
        self,
        url: str,
        threshold: float | None = None,
        top_risk: int = 5,
        top_safe: int = 3,
    ) -> dict[str, Any]:
        """Predict phishing probability and generate human-readable SHAP factors."""
        raw_features = extract_url_features(url)
        features_df = pd.DataFrame([raw_features])[self.feature_columns]

        model_input = self._prepare_model_input(features_df)
        phishing_prob = float(self._predict_positive_proba(model_input)[0])

        threshold_used = float(self.optimal_threshold if threshold is None else threshold)
        label = int(phishing_prob >= threshold_used)
        prediction = "Phishing" if label == 1 else "Legitimate"

        shap_matrix, base_value = self.compute_shap_matrix(features_df)
        shap_row = shap_matrix[0]

        risk_items: list[dict[str, Any]] = []
        safe_items: list[dict[str, Any]] = []

        for idx, feature_name in enumerate(self.feature_columns):
            shap_val = float(shap_row[idx])
            feat_val = _to_python_scalar(raw_features[feature_name])
            entry = {
                "feature": feature_name,
                "value": feat_val,
                "shap_value": round(shap_val, 4),
                "description": format_feature_description(
                    feature_name, feat_val, shap_val
                ),
            }
            if shap_val > 0.0:
                risk_items.append(entry)
            elif shap_val < 0.0:
                safe_items.append(entry)

        risk_items.sort(key=lambda item: item["shap_value"], reverse=True)
        safe_items.sort(key=lambda item: item["shap_value"])

        return {
            "url": url,
            "prediction": prediction,
            "label": label,
            "phishing_probability": round(phishing_prob, 4),
            "threshold_used": round(threshold_used, 4),
            "base_value": round(float(base_value), 4),
            "top_risk_factors": risk_items[:top_risk],
            "top_safe_factors": safe_items[:top_safe],
        }


def generate_global_shap_summary(
    explainer: PhishExplainer,
    data_path: Path = DEFAULT_DATA_PATH,
    output_path: Path = DEFAULT_SUMMARY_PATH,
    max_samples: int = 500,
    random_state: int = 42,
) -> Path:
    """Compute global SHAP values and save a 300-dpi summary beeswarm plot."""
    data_path = Path(data_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if data_path.exists():
        df = pd.read_csv(data_path)
        sample_df = df[explainer.feature_columns]
    elif explainer.background_df is not None:
        sample_df = explainer.background_df[explainer.feature_columns]
    else:
        raise FileNotFoundError(f"No feature dataset found at {data_path}")

    if len(sample_df) > max_samples:
        sample_df = sample_df.sample(n=max_samples, random_state=random_state).reset_index(
            drop=True
        )

    shap_matrix, _ = explainer.compute_shap_matrix(sample_df)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_matrix,
        sample_df,
        feature_names=explainer.feature_columns,
        max_display=20,
        show=False,
    )
    plt.title(
        f"ThreatLens — Global SHAP Feature Impact ({explainer.model_name})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    LOGGER.info("Saved global SHAP summary plot to %s", output_path)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ThreatLens SHAP local & global explainability."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing serialized model artifacts (default: models/).",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Feature dataset CSV for global SHAP summary (default: data/processed/features_dataset.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Output PNG path for global SHAP summary plot (default: reports/shap_summary.png).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Maximum sample size for global SHAP summary plot (default: 500).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for ``python -m src.explainer``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    explainer = PhishExplainer(models_dir=args.models_dir)
    summary_path = generate_global_shap_summary(
        explainer=explainer,
        data_path=args.data_path,
        output_path=args.output,
        max_samples=args.max_samples,
    )

    sample_urls = [
        "http://192.168.1.55:8080/login/verify?user=test",
        "http://https-paypal-secure.xyz/auth@evil.tk/signin",
        "https://www.wikipedia.org/wiki/Machine_learning",
    ]
    print(f"\n=== ThreatLens Phase 5: SHAP Explainability ({explainer.explainer_type}) ===")
    print(f"Global SHAP summary plot saved to: {summary_path}\n")
    for sample_url in sample_urls:
        explanation = explainer.explain_url(sample_url)
        print(json.dumps(explanation, indent=2))
        print("-" * 60)


if __name__ == "__main__":
    main()

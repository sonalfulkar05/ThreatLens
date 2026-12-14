"""Lexical and domain feature extraction pipeline for ThreatLens.

This module serves as the **single source of truth** for transforming raw URL
strings into 30 deterministic numerical features across four categories:

- Group A: Length & Structural Metrics (8 features)
- Group B: Special Character & Delimiter Counts (9 features)
- Group C: Character Composition & Shannon Entropy (6 features)
- Group D: Security Indicators, Obfuscation & Phishing Heuristics (7 features)

Both offline batch feature generation (``extract_features_batch``) and live
API/SHAP inference (``extract_url_features``) execute the exact same function
and column ordering (``FEATURE_COLUMNS``) to eliminate training-serving skew.

Cybersecurity Safety:
    All features are derived strictly offline from the URL text and parsed
    structural components via ``src.url_parser``. No DNS queries, WHOIS
    lookups, or HTTP requests are ever performed.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.url_parser import ParsedURL, parse_url

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "urls_dataset.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "features_dataset.csv"

_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_STANDARD_PORTS_BY_SCHEME: dict[str, int] = {
    "http": 80,
    "https": 443,
}

URL_SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rebrand.ly",
        "rb.gy",
        "cutt.ly",
        "shorturl.at",
        "tiny.cc",
        "bl.ink",
        "lnkd.in",
        "trib.al",
        "s.id",
        "v.gd",
        "adf.ly",
        "bit.do",
        "soo.gd",
        "shorte.st",
        "mcaf.ee",
        "clk.im",
    }
)

SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "buzz",
        "club",
        "online",
        "site",
        "work",
        "icu",
        "click",
        "cfd",
        "sbs",
        "link",
        "cam",
        "rest",
        "monster",
    }
)

SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "wallet",
    "password",
    "credential",
    "paypal",
    "support",
    "billing",
)

GROUP_A_COLUMNS: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "registered_domain_length",
    "subdomain_depth",
    "path_depth",
    "longest_token_length",
)

GROUP_B_COLUMNS: tuple[str, ...] = (
    "dot_count",
    "hyphen_count",
    "hostname_hyphen_count",
    "underscore_count",
    "slash_count",
    "question_mark_count",
    "equal_count",
    "ampersand_count",
    "at_symbol_present",
)

GROUP_C_COLUMNS: tuple[str, ...] = (
    "digit_count",
    "digit_ratio",
    "hostname_digit_count",
    "special_char_ratio",
    "url_shannon_entropy",
    "hostname_shannon_entropy",
)

GROUP_D_COLUMNS: tuple[str, ...] = (
    "is_https",
    "https_in_domain",
    "has_ip_address",
    "has_port",
    "is_shortened_url",
    "is_suspicious_tld",
    "sensitive_keyword_count",
)

FEATURE_COLUMNS: list[str] = [
    *GROUP_A_COLUMNS,
    *GROUP_B_COLUMNS,
    *GROUP_C_COLUMNS,
    *GROUP_D_COLUMNS,
]


def compute_shannon_entropy(text: str) -> float:
    """Compute base-2 Shannon entropy (bits per character) for *text*.

    Returns ``0.0`` for empty strings.
    """
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)
    return float(entropy)


def _extract_length_and_structural_features(parsed: ParsedURL) -> dict[str, int]:
    """Group A: Extract 8 length and structural hierarchy features."""
    raw_url = parsed.raw_url
    subdomain_depth = (
        len([part for part in parsed.subdomain.split(".") if part])
        if parsed.subdomain
        else 0
    )
    path_depth = len([seg for seg in parsed.path.split("/") if seg])
    tokens = _ALNUM_TOKEN_RE.findall(raw_url)
    longest_token_length = max((len(tok) for tok in tokens), default=0)

    return {
        "url_length": len(raw_url),
        "hostname_length": len(parsed.hostname),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "registered_domain_length": len(parsed.registered_domain),
        "subdomain_depth": subdomain_depth,
        "path_depth": path_depth,
        "longest_token_length": longest_token_length,
    }


def _extract_delimiter_features(parsed: ParsedURL) -> dict[str, int]:
    """Group B: Extract 9 special-character and delimiter count features."""
    raw_url = parsed.raw_url
    return {
        "dot_count": raw_url.count("."),
        "hyphen_count": raw_url.count("-"),
        "hostname_hyphen_count": parsed.hostname.count("-"),
        "underscore_count": raw_url.count("_"),
        "slash_count": raw_url.count("/"),
        "question_mark_count": raw_url.count("?"),
        "equal_count": raw_url.count("="),
        "ampersand_count": raw_url.count("&"),
        "at_symbol_present": int("@" in raw_url),
    }


def _extract_composition_and_entropy_features(
    parsed: ParsedURL,
) -> dict[str, float | int]:
    """Group C: Extract 6 character-composition ratios and Shannon entropy metrics."""
    raw_url = parsed.raw_url
    url_len = len(raw_url)

    digit_count = sum(1 for ch in raw_url if "0" <= ch <= "9")
    hostname_digit_count = sum(1 for ch in parsed.hostname if "0" <= ch <= "9")
    special_count = sum(1 for ch in raw_url if not (ch.isascii() and ch.isalnum()))

    digit_ratio = digit_count / url_len if url_len > 0 else 0.0
    special_char_ratio = special_count / url_len if url_len > 0 else 0.0

    return {
        "digit_count": digit_count,
        "digit_ratio": float(digit_ratio),
        "hostname_digit_count": hostname_digit_count,
        "special_char_ratio": float(special_char_ratio),
        "url_shannon_entropy": compute_shannon_entropy(raw_url),
        "hostname_shannon_entropy": compute_shannon_entropy(parsed.hostname),
    }


def _extract_security_heuristic_features(parsed: ParsedURL) -> dict[str, int]:
    """Group D: Extract 7 security, obfuscation, and phishing heuristic indicators."""
    hostname = parsed.hostname
    lower_url = parsed.raw_url.lower()

    is_https = int(parsed.protocol == "https")
    https_in_domain = int("https" in hostname or "http" in hostname)
    has_ip_address = int(parsed.is_ip_address)
    has_port = int(
        parsed.port is not None
        and parsed.port != _STANDARD_PORTS_BY_SCHEME.get(parsed.protocol)
    )
    is_shortened_url = int(parsed.registered_domain in URL_SHORTENER_DOMAINS)
    is_suspicious_tld = int(parsed.suffix in SUSPICIOUS_TLDS)
    sensitive_keyword_count = sum(
        1 for keyword in SENSITIVE_KEYWORDS if keyword in lower_url
    )

    return {
        "is_https": is_https,
        "https_in_domain": https_in_domain,
        "has_ip_address": has_ip_address,
        "has_port": has_port,
        "is_shortened_url": is_shortened_url,
        "is_suspicious_tld": is_suspicious_tld,
        "sensitive_keyword_count": sensitive_keyword_count,
    }


def extract_url_features(url: str) -> dict[str, float | int]:
    """Extract all 30 lexical and domain features for a single URL string.

    This function is the single source of truth shared by batch training data
    generation and real-time FastAPI/SHAP inference.

    Args:
        url: Raw URL string to featurize.

    Returns:
        Dictionary mapping each name in :data:`FEATURE_COLUMNS` (in exact order)
        to its ``int`` or ``float`` feature value.

    Raises:
        ValueError: If *url* is invalid/empty or produces non-finite features.
    """
    parsed = parse_url(url)

    features: dict[str, float | int] = {}
    features.update(_extract_length_and_structural_features(parsed))
    features.update(_extract_delimiter_features(parsed))
    features.update(_extract_composition_and_entropy_features(parsed))
    features.update(_extract_security_heuristic_features(parsed))

    ordered = {col: features[col] for col in FEATURE_COLUMNS}
    for col, value in ordered.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite value produced for feature {col!r}: {value}")
    return ordered


def extract_features_batch(
    df: pd.DataFrame,
    url_col: str = "url",
) -> pd.DataFrame:
    """Apply :func:`extract_url_features` over a DataFrame of URLs.

    Preserves ``url`` (or *url_col*), ``registered_domain``, and ``label`` when
    present in *df*, followed by the 30 columns in :data:`FEATURE_COLUMNS`.

    Args:
        df: Input DataFrame containing at least *url_col*.
        url_col: Column name containing raw URL strings (default ``"url"``).

    Returns:
        DataFrame with preserved metadata columns and all 30 numerical features.

    Raises:
        ValueError: If *url_col* is missing or extracted features contain NaN/inf.
    """
    if url_col not in df.columns:
        raise ValueError(f"Input DataFrame is missing required URL column: {url_col!r}")

    preserved_cols = [
        col for col in (url_col, "registered_domain", "label") if col in df.columns
    ]

    if df.empty:
        return pd.DataFrame(columns=[*preserved_cols, *FEATURE_COLUMNS])

    feature_rows = [extract_url_features(str(raw_url)) for raw_url in df[url_col].tolist()]
    features_df = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)

    if features_df.isna().any().any():
        raise ValueError("Extracted feature matrix contains NaN values.")
    if not np.isfinite(features_df.to_numpy(dtype=float)).all():
        raise ValueError("Extracted feature matrix contains infinite values.")

    metadata_df = df[preserved_cols].reset_index(drop=True)
    return pd.concat([metadata_df, features_df], axis=1)


def summarize_feature_separation(
    df: pd.DataFrame,
    label_col: str = "label",
    top_n: int = 10,
) -> pd.DataFrame:
    """Compute per-feature class means and Pearson correlation with *label_col*.

    Returns a DataFrame sorted by descending absolute correlation.
    """
    if label_col not in df.columns:
        raise ValueError(f"Column {label_col!r} is required to summarize separation.")

    labels = df[label_col].astype(float)
    feature_matrix = df[FEATURE_COLUMNS].astype(float)
    correlations = feature_matrix.apply(lambda col: col.corr(labels)).fillna(0.0)

    benign_means = feature_matrix[labels == 0].mean()
    phish_means = feature_matrix[labels == 1].mean()

    summary = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "benign_mean": [float(benign_means[c]) for c in FEATURE_COLUMNS],
            "phish_mean": [float(phish_means[c]) for c in FEATURE_COLUMNS],
            "pearson_corr": [float(correlations[c]) for c in FEATURE_COLUMNS],
        }
    )
    summary["abs_corr"] = summary["pearson_corr"].abs()
    summary = (
        summary.sort_values(by="abs_corr", ascending=False)
        .drop(columns=["abs_corr"])
        .reset_index(drop=True)
    )
    return summary.head(top_n)


def build_feature_dataset(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load processed URLs, extract all 30 features, validate, and save CSV."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input URL dataset not found: {input_path}")

    urls_df = pd.read_csv(input_path)
    features_df = extract_features_batch(urls_df, url_col="url")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)
    LOGGER.info("Saved engineered dataset (%s) to %s", features_df.shape, output_path)
    return features_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 30 lexical and domain features for ThreatLens."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Input cleaned URL CSV path (default: data/processed/urls_dataset.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output engineered feature CSV path (default: data/processed/features_dataset.csv).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for ``python -m src.feature_extractor``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    df = build_feature_dataset(input_path=args.input, output_path=args.output)

    feature_matrix = df[FEATURE_COLUMNS]
    nan_count = int(feature_matrix.isna().sum().sum())
    inf_count = int((~np.isfinite(feature_matrix.to_numpy(dtype=float))).sum())

    print("\n=== ThreatLens Phase 3: Feature Engineering Summary ===")
    print(f"Dataset shape       : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Feature count       : {len(FEATURE_COLUMNS)} numerical features")
    print(f"Missing (NaN) count : {nan_count}")
    print(f"Infinite value count: {inf_count}")

    if "label" in df.columns:
        counts = df["label"].value_counts().to_dict()
        print(f"Label distribution  : {counts}")
        top_features = summarize_feature_separation(df, label_col="label", top_n=10)
        print("\nTop 10 Features by |Pearson Correlation| with label (0=Benign, 1=Phishing):")
        print(top_features.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))


if __name__ == "__main__":
    main()

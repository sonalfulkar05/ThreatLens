"""Unit tests for ThreatLens lexical and domain feature extraction."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.feature_extractor import (
    FEATURE_COLUMNS,
    compute_shannon_entropy,
    extract_features_batch,
    extract_url_features,
)


def _assert_valid_feature_dict(features: dict[str, float | int]) -> None:
    """Assert exact 30-column alignment and zero NaN/inf values."""
    assert list(features.keys()) == FEATURE_COLUMNS
    assert len(features) == 30
    for key, val in features.items():
        assert isinstance(val, (int, float)), f"{key} should be numeric, got {type(val)}"
        assert math.isfinite(float(val)), f"{key} produced non-finite value: {val}"


def test_feature_columns_definition() -> None:
    """Verify exactly 30 unique, deterministically ordered feature columns."""
    assert len(FEATURE_COLUMNS) == 30
    assert len(set(FEATURE_COLUMNS)) == 30


def test_shannon_entropy_edge_cases() -> None:
    """Verify base-2 Shannon entropy on empty, constant, and uniform strings."""
    assert compute_shannon_entropy("") == pytest.approx(0.0)
    assert compute_shannon_entropy("aaaa") == pytest.approx(0.0)
    assert compute_shannon_entropy("ab") == pytest.approx(1.0)
    assert compute_shannon_entropy("abcd") == pytest.approx(2.0)


def test_extract_standard_benign_url() -> None:
    """Verify feature extraction on a standard benign Wikipedia URL."""
    url = "https://www.wikipedia.org/wiki/Machine_learning"
    features = extract_url_features(url)
    _assert_valid_feature_dict(features)

    assert features["url_length"] == len(url)
    assert features["hostname_length"] == len("www.wikipedia.org")
    assert features["path_length"] == len("/wiki/Machine_learning")
    assert features["query_length"] == 0
    assert features["registered_domain_length"] == len("wikipedia.org")
    assert features["subdomain_depth"] == 1
    assert features["path_depth"] == 2
    assert features["longest_token_length"] == len("wikipedia")

    assert features["dot_count"] == 2
    assert features["hyphen_count"] == 0
    assert features["hostname_hyphen_count"] == 0
    assert features["underscore_count"] == 1
    assert features["slash_count"] == 4
    assert features["question_mark_count"] == 0
    assert features["equal_count"] == 0
    assert features["ampersand_count"] == 0
    assert features["at_symbol_present"] == 0

    assert features["digit_count"] == 0
    assert features["digit_ratio"] == pytest.approx(0.0)
    assert features["hostname_digit_count"] == 0
    assert features["special_char_ratio"] == pytest.approx(8 / len(url))
    assert features["url_shannon_entropy"] > 3.0
    assert features["hostname_shannon_entropy"] > 2.5

    assert features["is_https"] == 1
    assert features["https_in_domain"] == 0
    assert features["has_ip_address"] == 0
    assert features["has_port"] == 0
    assert features["is_shortened_url"] == 0
    assert features["is_suspicious_tld"] == 0
    assert features["sensitive_keyword_count"] == 0


def test_extract_ip_based_phishing_url() -> None:
    """Verify IP literal, non-standard port, query, and keyword detection."""
    url = "http://192.168.1.55:8080/login/verify?user=test"
    features = extract_url_features(url)
    _assert_valid_feature_dict(features)

    assert features["url_length"] == len(url)
    assert features["hostname_length"] == len("192.168.1.55")
    assert features["path_length"] == len("/login/verify")
    assert features["query_length"] == len("user=test")
    assert features["registered_domain_length"] == 0
    assert features["subdomain_depth"] == 0
    assert features["path_depth"] == 2

    assert features["dot_count"] == 3
    assert features["slash_count"] == 4
    assert features["question_mark_count"] == 1
    assert features["equal_count"] == 1
    assert features["at_symbol_present"] == 0

    assert features["digit_count"] == 13
    assert features["hostname_digit_count"] == 9
    assert features["digit_ratio"] == pytest.approx(13 / len(url))

    assert features["is_https"] == 0
    assert features["https_in_domain"] == 0
    assert features["has_ip_address"] == 1
    assert features["has_port"] == 1
    assert features["is_shortened_url"] == 0
    assert features["is_suspicious_tld"] == 0
    assert features["sensitive_keyword_count"] == 2  # login, verify


def test_extract_at_symbol_and_spoofed_https_domain() -> None:
    """Verify @ redirection, spoofed HTTPS domain, hyphens, TLD, and keywords."""
    url = "http://https-paypal-secure.xyz/auth@evil.tk/signin"
    features = extract_url_features(url)
    _assert_valid_feature_dict(features)

    assert features["hyphen_count"] == 2
    assert features["hostname_hyphen_count"] == 2
    assert features["at_symbol_present"] == 1
    assert features["is_https"] == 0
    assert features["https_in_domain"] == 1
    assert features["is_suspicious_tld"] == 1
    assert features["sensitive_keyword_count"] == 3  # paypal, secure, signin

    # Also verify authority-level userinfo '@' spoofing resolves real host TLD
    userinfo_url = "https://www.paypal.com@evil.tk/signin?a=1&b=2"
    userinfo_features = extract_url_features(userinfo_url)
    _assert_valid_feature_dict(userinfo_features)
    assert userinfo_features["at_symbol_present"] == 1
    assert userinfo_features["ampersand_count"] == 1
    assert userinfo_features["equal_count"] == 2
    assert userinfo_features["is_https"] == 1
    assert userinfo_features["is_suspicious_tld"] == 1  # .tk
    assert userinfo_features["sensitive_keyword_count"] == 2  # paypal, signin


def test_extract_shortened_url() -> None:
    """Verify URL shortener recognition and standard structural metrics."""
    url = "https://bit.ly/3xYzAbC"
    features = extract_url_features(url)
    _assert_valid_feature_dict(features)

    assert features["registered_domain_length"] == len("bit.ly")
    assert features["subdomain_depth"] == 0
    assert features["path_depth"] == 1
    assert features["digit_count"] == 1
    assert features["hostname_digit_count"] == 0
    assert features["is_https"] == 1
    assert features["is_shortened_url"] == 1
    assert features["is_suspicious_tld"] == 0
    assert features["sensitive_keyword_count"] == 0


def test_standard_vs_nonstandard_ports() -> None:
    """Verify standard ports 80/443 return has_port=0 while others return 1."""
    assert extract_url_features("http://example.com:80/login")["has_port"] == 0
    assert extract_url_features("https://example.com:443/login")["has_port"] == 0
    assert extract_url_features("https://example.com:8443/login")["has_port"] == 1
    assert extract_url_features("http://example.com:443/login")["has_port"] == 1


def test_batch_extraction_matches_single_url_zero_skew() -> None:
    """Verify extract_features_batch preserves metadata and matches single extraction."""
    urls = [
        "https://www.wikipedia.org/wiki/Machine_learning",
        "http://192.168.1.55:8080/login/verify?user=test",
        "http://https-paypal-secure.xyz/auth@evil.tk/signin",
        "https://bit.ly/3xYzAbC",
    ]
    input_df = pd.DataFrame(
        {
            "url": urls,
            "registered_domain": ["wikipedia.org", "192.168.1.55", "https-paypal-secure.xyz", "bit.ly"],
            "source": ["tranco", "openphish", "openphish", "phishtank"],
            "label": [0, 1, 1, 1],
        }
    )

    batch_df = extract_features_batch(input_df)
    assert list(batch_df.columns) == ["url", "registered_domain", "label", *FEATURE_COLUMNS]
    assert len(batch_df) == len(urls)
    assert batch_df[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert np.isfinite(batch_df[FEATURE_COLUMNS].to_numpy(dtype=float)).all()

    for idx, url in enumerate(urls):
        single = extract_url_features(url)
        row = batch_df.iloc[idx]
        for col in FEATURE_COLUMNS:
            assert row[col] == pytest.approx(single[col])


def test_batch_empty_and_validation_errors() -> None:
    """Verify empty batch returns expected schema and invalid inputs raise ValueError."""
    empty_df = pd.DataFrame(columns=["url", "registered_domain", "label"])
    out_empty = extract_features_batch(empty_df)
    assert out_empty.empty
    assert list(out_empty.columns) == ["url", "registered_domain", "label", *FEATURE_COLUMNS]

    with pytest.raises(ValueError):
        extract_features_batch(pd.DataFrame({"wrong_col": ["https://example.com"]}))

    with pytest.raises(ValueError):
        extract_url_features("")

"""Unit tests for ThreatLens data ingestion, cleaning, and balancing pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    DATASET_COLUMNS,
    build_dataset,
    clean_and_balance_dataset,
    normalize_and_parse_url,
    synthesize_benign_urls,
)


def test_normalize_and_parse_url_valid_and_ip() -> None:
    """Verify valid HTTP/HTTPS URLs and IP literals normalize cleanly."""
    res = normalize_and_parse_url("  https://login.bank.co.uk/auth?next=1  ")
    assert res == ("https://login.bank.co.uk/auth?next=1", "bank.co.uk")

    ip_res = normalize_and_parse_url("http://192.168.1.55/admin.php")
    assert ip_res == ("http://192.168.1.55/admin.php", "192.168.1.55")


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        None,
        "ftp://files.example.com/archive.zip",
        "javascript:alert(1)",
        "example.com/no-scheme",
        "https://example.com/has space",
        "https://example.com/\x00bad",
    ],
)
def test_normalize_and_parse_url_rejects_invalid(bad_url: object) -> None:
    """Verify non-HTTP schemes, malformed strings, and whitespace are rejected."""
    assert normalize_and_parse_url(bad_url) is None  # type: ignore[arg-type]


def test_clean_and_balance_dedup_conflict_and_schema() -> None:
    """Verify deduplication, domain-overlap resolution, balance, and schema."""
    phishing_records = [
        ("https://login.evil-phish1.com/verify", "openphish"),
        ("https://login.evil-phish1.com/verify", "phishtank"),  # exact duplicate
        ("https://auth.evil-phish2.net/signin", "openphish"),
        ("https://shared-abused.org/phish-page", "openphish"),
        ("ftp://ignored.invalid/file", "openphish"),  # invalid scheme
    ]
    benign_records = [
        ("https://shared-abused.org/home", "tranco"),  # domain conflict with phish!
        ("https://www.good-site1.com/docs", "tranco"),
        ("https://www.good-site2.org/about", "tranco"),
        ("https://www.good-site3.io/pricing", "tranco"),
        ("https://www.good-site4.co.uk/blog", "tranco"),
    ]

    df = clean_and_balance_dataset(
        phishing_records=phishing_records,
        benign_records=benign_records,
        target_per_class=3,
        max_per_phish_domain=5,
        seed=42,
    )

    assert list(df.columns) == DATASET_COLUMNS
    assert len(df) == 6
    assert df["label"].value_counts().to_dict() == {0: 3, 1: 3}
    assert pd.api.types.is_integer_dtype(df["label"])
    assert df["registered_domain"].isna().sum() == 0
    assert (df["registered_domain"] != "").all()

    # Ensure conflicting domain was removed from benign side (label 0)
    benign_domains = set(df.loc[df["label"] == 0, "registered_domain"])
    phish_domains = set(df.loc[df["label"] == 1, "registered_domain"])
    assert benign_domains.isdisjoint(phish_domains)
    assert "shared-abused.org" not in benign_domains


def test_clean_and_balance_reproducibility_and_empty_error() -> None:
    """Verify deterministic sampling with seed and error on empty pools."""
    phish = [(f"https://phish{i}.example.com/login", "openphish") for i in range(10)]
    benign = [(f"https://benign{i}.example.org/docs", "tranco") for i in range(10)]

    df1 = clean_and_balance_dataset(phish, benign, target_per_class=5, seed=42)
    df2 = clean_and_balance_dataset(phish, benign, target_per_class=5, seed=42)
    pd.testing.assert_frame_equal(df1, df2)

    with pytest.raises(ValueError):
        clean_and_balance_dataset([("ftp://bad.com", "openphish")], benign)


def test_synthesize_benign_urls_excludes_domains_and_adds_diversity() -> None:
    """Verify Tranco synthesis avoids root-only bias and skips phishing domains."""
    domains = [f"trusted{i}.com" for i in range(40)]
    excluded = {"trusted0.com", "trusted1.com"}

    records = synthesize_benign_urls(
        domains=domains,
        excluded_domains=excluded,
        target_count=30,
        seed=42,
    )

    assert len(records) == 30
    urls = [u for u, _ in records]
    parsed_domains = {normalize_and_parse_url(u)[1] for u in urls}  # type: ignore[index]
    assert parsed_domains.isdisjoint(excluded)

    # Ensure mix of paths/queries (not all bare root domains)
    has_non_root_path = sum(1 for u in urls if u.count("/") > 2 and not u.endswith("/"))
    assert has_non_root_path > 10


def test_build_dataset_offline_end_to_end(tmp_path: Path) -> None:
    """Verify build_dataset runs fully offline from cached raw feeds."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    output_csv = tmp_path / "processed" / "urls_dataset.csv"

    (raw_dir / "openphish.txt").write_text(
        "\n".join(f"https://login.phish-domain-{i}.com/verify?id={i}" for i in range(12)),
        encoding="utf-8",
    )
    (raw_dir / "tranco_top1m.csv").write_text(
        "\n".join(f"{i+1},safe-domain-{i}.org" for i in range(25)),
        encoding="utf-8",
    )
    # Provide empty phish_db cache to avoid network calls in offline mode
    (raw_dir / "phishing_database.txt").write_text("", encoding="utf-8")

    df = build_dataset(
        raw_dir=raw_dir,
        output_path=output_csv,
        target_per_class=10,
        seed=42,
        offline=True,
    )

    assert output_csv.exists()
    loaded = pd.read_csv(output_csv)
    assert list(loaded.columns) == DATASET_COLUMNS
    assert len(loaded) == 20
    assert loaded["label"].value_counts().to_dict() == {0: 10, 1: 10}

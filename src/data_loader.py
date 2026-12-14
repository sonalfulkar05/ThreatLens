"""Real-world URL ingestion, cleaning, and anti-bias balancing pipeline.

This module fetches phishing URLs from trusted public threat-intelligence feeds
(OpenPhish, PhishTank, and Phishing.Database) and benign domains from the Tranco
Top-1M ranking list, caches raw feeds under ``data/raw/``, normalizes and
deduplicates records, extracts ``registered_domain`` via ``src.url_parser`` to
prevent domain-level data leakage, eliminates URL path bias on benign samples,
and writes a balanced dataset to ``data/processed/urls_dataset.csv``.

Cybersecurity Safety:
    All URLs inside the feeds are treated strictly as inert text strings.
    HTTP requests are made *only* to trusted feed/ranking endpoints.
"""

from __future__ import annotations

import argparse
import io
import logging
import random
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from src.url_parser import parse_url

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "urls_dataset.csv"

OPENPHISH_URL = "https://openphish.com/feed.txt"
PHISHTANK_URL = "https://data.phishtank.com/data/online-valid.csv"
PHISHING_DB_URL = (
    "https://raw.githubusercontent.com/mitchellkrogza/"
    "Phishing.Database/master/phishing-links-ACTIVE.txt"
)
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"

REQUEST_HEADERS = {"User-Agent": "ThreatLens-Research/1.0"}
DATASET_COLUMNS = ["url", "registered_domain", "source", "label"]

# Realistic benign URL structure templates calibrated to avoid URL path,
# subdomain, scheme, or auth-keyword bias against real phishing URLs.
_BENIGN_SUBDOMAINS: tuple[tuple[str, float], ...] = (
    ("", 0.40),
    ("www.", 0.28),
    ("docs.", 0.05),
    ("support.", 0.04),
    ("blog.", 0.05),
    ("shop.", 0.04),
    ("app.", 0.04),
    ("portal.", 0.03),
    ("account.", 0.03),
    ("news.", 0.02),
    ("help.", 0.02),
)

_BENIGN_ROOT_PATHS: tuple[str, ...] = ("", "/")

_BENIGN_SUBPATHS: tuple[str, ...] = (
    "/about",
    "/about-us",
    "/pricing",
    "/contact",
    "/products",
    "/products/overview",
    "/services",
    "/docs",
    "/docs/getting-started",
    "/docs/api/reference",
    "/blog",
    "/blog/2026/security-update",
    "/news/latest",
    "/support",
    "/support/help-center",
    "/privacy-policy",
    "/terms-of-service",
    "/careers",
    "/login",
    "/signin",
    "/account/settings",
    "/user/profile",
    "/auth/login",
    "/security/verify",
    "/dashboard",
    "/status",
)

_BENIGN_QUERY_PATHS: tuple[str, ...] = (
    "/search?q=documentation&page=2",
    "/products?category=cloud&sort=popular",
    "/login?redirect=%2Fdashboard",
    "/account?tab=billing&lang=en",
    "/article?id=4821&ref=nav",
    "/download?platform=win64&version=3.1",
    "/docs?section=quickstart&v=2",
    "/help?topic=account-recovery",
    "/catalog?filter=featured&limit=20",
    "/events?year=2026&region=global",
)


def _weighted_choice(rng: random.Random, choices: tuple[tuple[str, float], ...]) -> str:
    """Select an item from *(value, weight)* pairs deterministically."""
    values = [item for item, _ in choices]
    weights = [weight for _, weight in choices]
    return rng.choices(values, weights=weights, k=1)[0]


def normalize_and_parse_url(raw_url: str) -> tuple[str, str] | None:
    """Validate, normalize, and extract ``(url, registered_domain)`` safely.

    Only explicit ``http://`` and ``https://`` URLs without internal whitespace
    and with a non-empty hostname are retained. For IP-literal hosts where
    ``registered_domain`` is empty, the IP hostname is returned as the grouping
    key so train/test grouping remains non-null.
    """
    if not isinstance(raw_url, str):
        return None

    cleaned = raw_url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None

    try:
        parsed = parse_url(cleaned)
    except ValueError:
        return None

    if parsed.protocol not in {"http", "https"} or not parsed.hostname:
        return None

    group_domain = parsed.registered_domain or parsed.hostname
    if not group_domain:
        return None

    return parsed.raw_url, group_domain


def _download_text(url: str, timeout: int = 30) -> str:
    """Fetch text from a trusted feed endpoint with explicit error handling."""
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.text


def fetch_openphish(
    raw_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> list[str]:
    """Load phishing URLs from OpenPhish community feed or local cache."""
    cache_path = raw_dir / "openphish.txt"
    if cache_path.exists() and (offline or not refresh):
        LOGGER.info("Loading OpenPhish feed from cache: %s", cache_path)
        text = cache_path.read_text(encoding="utf-8", errors="ignore")
    elif offline:
        LOGGER.warning("Offline mode enabled and %s not found; skipping OpenPhish.", cache_path)
        return []
    else:
        try:
            LOGGER.info("Downloading OpenPhish feed from %s", OPENPHISH_URL)
            text = _download_text(OPENPHISH_URL, timeout=25)
            raw_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
        except requests.RequestException as exc:
            LOGGER.warning("OpenPhish download failed (%s).", exc)
            if cache_path.exists():
                text = cache_path.read_text(encoding="utf-8", errors="ignore")
            else:
                return []

    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def fetch_phishtank(
    raw_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> list[str]:
    """Load verified phishing URLs from PhishTank CSV or local cache.

    PhishTank frequently enforces HTTP 429 rate limits on unauthenticated
    downloads; on failure, this logs instructions for placing a static CSV
    at ``data/raw/phishtank.csv`` and returns cleanly so fallback feeds run.
    """
    cache_path = raw_dir / "phishtank.csv"
    if cache_path.exists() and (offline or not refresh):
        LOGGER.info("Loading PhishTank CSV from cache: %s", cache_path)
    elif offline:
        LOGGER.info("Offline mode enabled and %s not found; skipping PhishTank.", cache_path)
        return []
    else:
        try:
            LOGGER.info("Downloading PhishTank feed from %s", PHISHTANK_URL)
            text = _download_text(PHISHTANK_URL, timeout=60)
            raw_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
        except requests.RequestException as exc:
            LOGGER.warning(
                "PhishTank download unavailable (%s). To use a static export, "
                "download online-valid.csv manually and save it to %s.",
                exc,
                cache_path,
            )
            if not cache_path.exists():
                return []

    try:
        df = pd.read_csv(cache_path, usecols=lambda c: c.lower() == "url")
    except Exception as exc:
        LOGGER.warning("Failed to parse %s (%s); skipping PhishTank.", cache_path, exc)
        return []

    url_cols = [col for col in df.columns if col.lower() == "url"]
    if not url_cols:
        return []
    return df[url_cols[0]].dropna().astype(str).tolist()


def fetch_phishing_database(
    raw_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> list[str]:
    """Load active phishing URLs from Phishing.Database or local cache."""
    cache_path = raw_dir / "phishing_database.txt"
    if cache_path.exists() and (offline or not refresh):
        LOGGER.info("Loading Phishing.Database feed from cache: %s", cache_path)
        text = cache_path.read_text(encoding="utf-8", errors="ignore")
    elif offline:
        LOGGER.warning("Offline mode enabled and %s not found; skipping Phishing.Database.", cache_path)
        return []
    else:
        try:
            LOGGER.info("Downloading Phishing.Database feed from %s", PHISHING_DB_URL)
            text = _download_text(PHISHING_DB_URL, timeout=45)
            raw_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
        except requests.RequestException as exc:
            LOGGER.warning("Phishing.Database download failed (%s).", exc)
            if cache_path.exists():
                text = cache_path.read_text(encoding="utf-8", errors="ignore")
            else:
                return []

    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def fetch_tranco_domains(
    raw_dir: Path,
    refresh: bool = False,
    offline: bool = False,
    max_rank: int = 100_000,
) -> list[str]:
    """Load top benign domains from the Tranco Top-1M list or local cache."""
    cache_path = raw_dir / "tranco_top1m.csv"
    if not cache_path.exists() or (refresh and not offline):
        if offline and not cache_path.exists():
            raise FileNotFoundError(
                f"Offline mode enabled and Tranco cache not found at {cache_path}."
            )
        LOGGER.info("Downloading Tranco Top-1M archive from %s", TRANCO_ZIP_URL)
        response = requests.get(TRANCO_ZIP_URL, headers=REQUEST_HEADERS, timeout=60)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            csv_names = [name for name in zf.namelist() if name.endswith(".csv")]
            if not csv_names:
                raise ValueError("Tranco ZIP archive did not contain a CSV file.")
            raw_dir.mkdir(parents=True, exist_ok=True)
            with zf.open(csv_names[0]) as src_file:
                cache_path.write_bytes(src_file.read())
    else:
        LOGGER.info("Loading Tranco Top-1M list from cache: %s", cache_path)

    df = pd.read_csv(
        cache_path,
        header=None,
        names=["rank", "domain"],
        nrows=max_rank,
        dtype={"rank": "int64", "domain": "string"},
    )
    return df["domain"].dropna().astype(str).str.strip().tolist()


def load_local_benign_csv(raw_dir: Path) -> list[str]:
    """Optionally load additional benign URLs from ``data/raw/benign_urls.csv``."""
    local_path = raw_dir / "benign_urls.csv"
    if not local_path.exists():
        return []
    LOGGER.info("Loading local benign URLs from %s", local_path)
    df = pd.read_csv(local_path)
    url_cols = [col for col in df.columns if col.lower() == "url"]
    if not url_cols:
        return []
    return df[url_cols[0]].dropna().astype(str).tolist()


def synthesize_benign_urls(
    domains: Iterable[str],
    excluded_domains: set[str],
    target_count: int,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Construct realistic, path-diverse benign URLs from Tranco domains.

    Why this exists:
        Bare root domains (e.g., ``https://google.com``) lack paths, queries,
        and subdomains, whereas phishing URLs frequently contain deep paths and
        auth keywords. Mixing protocols, subdomains, root paths, subpaths
        (including legitimate ``/login`` and ``/account`` routes), and query
        strings prevents the classifier from learning trivial structural shortcuts.
    """
    rng = random.Random(seed)
    candidate_domains: list[str] = []
    seen_registered: set[str] = set()

    for raw_domain in domains:
        parsed_pair = normalize_and_parse_url(f"https://{raw_domain.strip()}")
        if parsed_pair is None:
            continue
        _, reg_domain = parsed_pair
        if reg_domain in excluded_domains or reg_domain in seen_registered:
            continue
        seen_registered.add(reg_domain)
        candidate_domains.append(reg_domain)

    rng.shuffle(candidate_domains)

    records: list[tuple[str, str]] = []
    for reg_domain in candidate_domains:
        if len(records) >= target_count:
            break

        scheme = "https" if rng.random() < 0.78 else "http"
        subdomain = _weighted_choice(rng, _BENIGN_SUBDOMAINS)
        host = f"{subdomain}{reg_domain}"

        roll = rng.random()
        if roll < 0.25:
            suffix = rng.choice(_BENIGN_ROOT_PATHS)
        elif roll < 0.80:
            suffix = rng.choice(_BENIGN_SUBPATHS)
        else:
            suffix = rng.choice(_BENIGN_QUERY_PATHS)

        records.append((f"{scheme}://{host}{suffix}", "tranco"))

    return records


def _collect_clean_records(
    raw_records: Iterable[tuple[str, str]],
) -> pd.DataFrame:
    """Normalize, parse, and deduplicate ``(raw_url, source)`` pairs."""
    seen_urls: set[str] = set()
    rows: list[dict[str, str]] = []

    for raw_url, source in raw_records:
        parsed_pair = normalize_and_parse_url(raw_url)
        if parsed_pair is None:
            continue
        normalized_url, reg_domain = parsed_pair
        if normalized_url in seen_urls:
            continue
        seen_urls.add(normalized_url)
        rows.append(
            {
                "url": normalized_url,
                "registered_domain": reg_domain,
                "source": source,
            }
        )

    return pd.DataFrame(rows, columns=["url", "registered_domain", "source"])


def _sample_with_domain_cap(
    df: pd.DataFrame,
    target_count: int,
    max_per_domain: int | None,
    seed: int,
) -> pd.DataFrame:
    """Sample up to *target_count* rows while optionally capping rows per domain."""
    if df.empty:
        return df

    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if max_per_domain is not None and max_per_domain > 0:
        capped = (
            shuffled.groupby("registered_domain", sort=False)
            .head(max_per_domain)
            .reset_index(drop=True)
        )
    else:
        capped = shuffled

    if len(capped) > target_count:
        return capped.sample(n=target_count, random_state=seed).reset_index(drop=True)
    return capped


def clean_and_balance_dataset(
    phishing_records: Iterable[tuple[str, str]],
    benign_records: Iterable[tuple[str, str]],
    target_per_class: int = 5000,
    max_per_phish_domain: int | None = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Clean, deduplicate, resolve conflicts, and balance phishing/benign URLs.

    Args:
        phishing_records: Iterable of ``(url, source)`` pairs for label ``1``.
        benign_records: Iterable of ``(url, source)`` pairs for label ``0``.
        target_per_class: Desired number of rows per class (default ``5000``).
        max_per_phish_domain: Optional cap on phishing URLs per
            ``registered_domain`` to prevent single-host dominance across splits.
        seed: Random seed for reproducible sampling and shuffling.

    Returns:
        Balanced DataFrame with columns ``['url', 'registered_domain', 'source', 'label']``.
    """
    phish_df = _collect_clean_records(phishing_records)
    benign_df = _collect_clean_records(benign_records)

    if phish_df.empty or benign_df.empty:
        raise ValueError("Both phishing and benign record pools must be non-empty after cleaning.")

    # Resolve exact URL conflicts and domain-level overlaps safely: remove any
    # domain present in the phishing pool from the benign pool so GroupShuffleSplit
    # never observes conflicting labels for the same registered_domain.
    phish_urls = set(phish_df["url"])
    phish_domains = set(phish_df["registered_domain"])

    url_conflicts = int(benign_df["url"].isin(phish_urls).sum())
    domain_conflicts = int(benign_df["registered_domain"].isin(phish_domains).sum())
    if url_conflicts or domain_conflicts:
        LOGGER.info(
            "Resolved %d exact URL conflicts and %d domain-level overlaps from benign pool.",
            url_conflicts,
            domain_conflicts,
        )
        benign_df = benign_df[
            ~benign_df["url"].isin(phish_urls)
            & ~benign_df["registered_domain"].isin(phish_domains)
        ].reset_index(drop=True)

    phish_sampled = _sample_with_domain_cap(
        phish_df,
        target_count=target_per_class,
        max_per_domain=max_per_phish_domain,
        seed=seed,
    )
    # If domain capping reduced the pool below target_per_class, top up from uncapped rows.
    if len(phish_sampled) < target_per_class and len(phish_df) > len(phish_sampled):
        remaining = phish_df[~phish_df["url"].isin(set(phish_sampled["url"]))]
        needed = min(target_per_class - len(phish_sampled), len(remaining))
        if needed > 0:
            extra = remaining.sample(n=needed, random_state=seed)
            phish_sampled = pd.concat([phish_sampled, extra], ignore_index=True)

    benign_sampled = _sample_with_domain_cap(
        benign_df,
        target_count=target_per_class,
        max_per_domain=1,
        seed=seed,
    )
    if len(benign_sampled) < target_per_class and len(benign_df) > len(benign_sampled):
        remaining = benign_df[~benign_df["url"].isin(set(benign_sampled["url"]))]
        needed = min(target_per_class - len(benign_sampled), len(remaining))
        if needed > 0:
            extra = remaining.sample(n=needed, random_state=seed)
            benign_sampled = pd.concat([benign_sampled, extra], ignore_index=True)

    balanced_count = min(len(phish_sampled), len(benign_sampled), target_per_class)
    if balanced_count < target_per_class:
        LOGGER.warning(
            "Available clean pools yielded %d rows per class (target was %d). "
            "Add a static CSV to data/raw/phishtank.csv to increase phishing volume.",
            balanced_count,
            target_per_class,
        )

    phish_final = phish_sampled.sample(n=balanced_count, random_state=seed).copy()
    phish_final["label"] = 1

    benign_final = benign_sampled.sample(n=balanced_count, random_state=seed).copy()
    benign_final["label"] = 0

    combined = (
        pd.concat([phish_final, benign_final], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    combined["label"] = combined["label"].astype(int)
    return combined[DATASET_COLUMNS]


def build_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    target_per_class: int = 5000,
    seed: int = 42,
    refresh: bool = False,
    offline: bool = False,
) -> pd.DataFrame:
    """Execute the full ingestion, cleaning, balancing, and export pipeline."""
    raw_dir = Path(raw_dir)
    output_path = Path(output_path)

    openphish_urls = fetch_openphish(raw_dir, refresh=refresh, offline=offline)
    phishtank_urls = fetch_phishtank(raw_dir, refresh=refresh, offline=offline)

    phishing_records: list[tuple[str, str]] = [
        *((u, "phishtank") for u in phishtank_urls),
        *((u, "openphish") for u in openphish_urls),
    ]

    # Use Phishing.Database if OpenPhish + PhishTank do not yield enough clean URLs
    # (common when PhishTank rate-limits with HTTP 429).
    if len(phishing_records) < target_per_class * 3:
        phish_db_urls = fetch_phishing_database(raw_dir, refresh=refresh, offline=offline)
        # Pre-sample a reproducible subset before parsing all ~780k lines for speed,
        # keeping a wide safety margin for deduplication and domain capping.
        rng = random.Random(seed)
        sample_size = min(len(phish_db_urls), max(target_per_class * 8, 40_000))
        sampled_db_urls = rng.sample(phish_db_urls, sample_size) if phish_db_urls else []
        phishing_records.extend((u, "phishing_database") for u in sampled_db_urls)

    # Identify phishing domains first so Tranco synthesis excludes them upfront.
    phish_domains: set[str] = set()
    for raw_url, _ in phishing_records:
        parsed_pair = normalize_and_parse_url(raw_url)
        if parsed_pair is not None:
            phish_domains.add(parsed_pair[1])

    local_benign_urls = load_local_benign_csv(raw_dir)
    benign_records: list[tuple[str, str]] = [
        (u, "custom_benign") for u in local_benign_urls
    ]

    remaining_benign_needed = max(0, target_per_class * 2 - len(benign_records))
    if remaining_benign_needed > 0:
        tranco_domains = fetch_tranco_domains(raw_dir, refresh=refresh, offline=offline)
        benign_records.extend(
            synthesize_benign_urls(
                domains=tranco_domains,
                excluded_domains=phish_domains,
                target_count=remaining_benign_needed,
                seed=seed,
            )
        )

    dataset = clean_and_balance_dataset(
        phishing_records=phishing_records,
        benign_records=benign_records,
        target_per_class=target_per_class,
        max_per_phish_domain=5,
        seed=seed,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    LOGGER.info("Saved %d rows to %s", len(dataset), output_path)
    return dataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ThreatLens balanced phishing/benign URL dataset."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory for cached raw threat-intel and ranking feeds.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV path for the cleaned dataset.",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=5000,
        help="Target number of URLs per class (default: 5000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download of raw feeds even if cached locally.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only locally cached files in data/raw/ without network calls.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for ``python -m src.data_loader``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    df = build_dataset(
        raw_dir=args.raw_dir,
        output_path=args.output,
        target_per_class=args.target_per_class,
        seed=args.seed,
        refresh=args.refresh,
        offline=args.offline,
    )
    counts = df["label"].value_counts().to_dict()
    sources = df["source"].value_counts().to_dict()
    LOGGER.info("Dataset summary | total=%d | labels=%s | sources=%s", len(df), counts, sources)


if __name__ == "__main__":
    main()

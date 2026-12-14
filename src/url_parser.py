"""Safe, offline URL parsing utilities for ThreatLens.

This module strictly treats all URLs as raw text strings and never performs
live DNS lookups or HTTP requests. It combines ``urllib.parse.urlsplit`` with
an offline ``tldextract`` Public Suffix List snapshot to decompose URLs into
structural components for downstream feature engineering and UI inspection.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

import tldextract

# Match an explicit RFC-style scheme followed by '://' so host:port strings
# (e.g. 'localhost:8080/login') are not misread as scheme='localhost'.
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")

# Disable remote Public Suffix List fetches so parsing stays 100% offline,
# deterministic, and safe in air-gapped CI or cybersecurity sandboxes.
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


@dataclass(frozen=True)
class ParsedURL:
    """Immutable decomposition of a URL string into structural components."""

    raw_url: str
    normalized_url: str
    protocol: str
    has_explicit_protocol: bool
    subdomain: str
    domain: str
    suffix: str
    registered_domain: str
    hostname: str
    port: int | None
    path: str
    query: str
    query_params: dict[str, list[str]]
    fragment: str
    is_ip_address: bool
    has_userinfo: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def _is_ip_literal(hostname: str) -> bool:
    """Return True if *hostname* is a valid IPv4 or IPv6 literal."""
    if not hostname:
        return False
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _prepare_parse_target(raw_url: str) -> tuple[str, bool]:
    """Return (parse_target, has_explicit_protocol) for safe urlsplit parsing."""
    if _SCHEME_RE.match(raw_url):
        return raw_url, True
    if raw_url.startswith("//"):
        return f"http:{raw_url}", False
    return f"http://{raw_url}", False


def parse_url(url: str) -> ParsedURL:
    """Safely decompose a raw URL string without making any network requests.

    Args:
        url: Raw URL string to parse (e.g., ``"https://login.example.co.uk/auth?next=home"``).

    Returns:
        A :class:`ParsedURL` instance containing protocol, subdomain, domain,
        suffix/TLD, path, query parameters, and structural metadata.

    Raises:
        ValueError: If *url* is not a non-empty string or contains null bytes.
    """
    if not isinstance(url, str):
        raise ValueError("URL must be a string.")

    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL must be a non-empty string.")
    if "\x00" in cleaned:
        raise ValueError("URL must not contain null bytes.")

    parse_target, has_explicit_protocol = _prepare_parse_target(cleaned)
    split = urlsplit(parse_target)

    protocol = split.scheme.lower() if has_explicit_protocol else ""
    hostname = (split.hostname or "").lower()

    # Accessing split.port raises ValueError on malformed or out-of-range ports
    # (common in adversarial/obfuscated phishing URLs); degrade gracefully.
    try:
        port = split.port
    except ValueError:
        port = None

    is_ip = _is_ip_literal(hostname)
    if is_ip:
        subdomain = ""
        domain = hostname
        suffix = ""
        registered_domain = ""
    elif hostname:
        extracted = _TLD_EXTRACTOR(hostname)
        subdomain = extracted.subdomain.lower()
        domain = extracted.domain.lower()
        suffix = extracted.suffix.lower()
        registered_domain = (
            f"{domain}.{suffix}" if domain and suffix else domain
        )
    else:
        subdomain = ""
        domain = ""
        suffix = ""
        registered_domain = ""

    query_params = parse_qs(split.query, keep_blank_values=True)
    has_userinfo = bool(split.username or split.password)

    return ParsedURL(
        raw_url=cleaned,
        normalized_url=parse_target,
        protocol=protocol,
        has_explicit_protocol=has_explicit_protocol,
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=registered_domain,
        hostname=hostname,
        port=port,
        path=split.path,
        query=split.query,
        query_params=query_params,
        fragment=split.fragment,
        is_ip_address=is_ip,
        has_userinfo=has_userinfo,
    )

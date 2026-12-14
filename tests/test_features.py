"""Unit tests for ThreatLens URL parsing and edge cases."""

from __future__ import annotations

import pytest

from src.url_parser import ParsedURL, parse_url


def test_parse_standard_https_url() -> None:
    """Verify decomposition of a standard HTTPS URL with subdomain and query params."""
    result = parse_url(
        "https://secure.login.example.com:8443/auth/signin?user=alice&next=%2Fhome#top"
    )

    assert isinstance(result, ParsedURL)
    assert result.protocol == "https"
    assert result.has_explicit_protocol is True
    assert result.subdomain == "secure.login"
    assert result.domain == "example"
    assert result.suffix == "com"
    assert result.registered_domain == "example.com"
    assert result.hostname == "secure.login.example.com"
    assert result.port == 8443
    assert result.path == "/auth/signin"
    assert result.query == "user=alice&next=%2Fhome"
    assert result.query_params == {"user": ["alice"], "next": ["/home"]}
    assert result.fragment == "top"
    assert result.is_ip_address is False
    assert result.has_userinfo is False


def test_parse_multipart_tld() -> None:
    """Verify tldextract handles multi-part public suffixes like co.uk."""
    result = parse_url("https://mail.portal.bank.co.uk/verify")

    assert result.subdomain == "mail.portal"
    assert result.domain == "bank"
    assert result.suffix == "co.uk"
    assert result.registered_domain == "bank.co.uk"


def test_parse_schemeless_url_and_host_port() -> None:
    """Verify scheme-less URLs and host:port strings are parsed accurately."""
    bare = parse_url("  PayPal.COM/signin?cmd=_login  ")
    assert bare.protocol == ""
    assert bare.has_explicit_protocol is False
    assert bare.domain == "paypal"
    assert bare.suffix == "com"
    assert bare.path == "/signin"
    assert bare.query_params == {"cmd": ["_login"]}

    host_port = parse_url("localhost:8080/api/v1")
    assert host_port.protocol == ""
    assert host_port.has_explicit_protocol is False
    assert host_port.hostname == "localhost"
    assert host_port.port == 8080
    assert host_port.path == "/api/v1"


def test_parse_protocol_relative_url() -> None:
    """Verify protocol-relative URLs keep protocol empty and extract host."""
    result = parse_url("//cdn.assets.example.org/app.js")

    assert result.protocol == ""
    assert result.has_explicit_protocol is False
    assert result.subdomain == "cdn.assets"
    assert result.domain == "example"
    assert result.suffix == "org"
    assert result.path == "/app.js"


def test_parse_ipv4_and_ipv6_urls() -> None:
    """Verify IP literal URLs are flagged and avoid bogus TLD splits."""
    ipv4 = parse_url("http://192.168.1.50:8000/admin/login.php")
    assert ipv4.is_ip_address is True
    assert ipv4.hostname == "192.168.1.50"
    assert ipv4.domain == "192.168.1.50"
    assert ipv4.subdomain == ""
    assert ipv4.suffix == ""
    assert ipv4.port == 8000
    assert ipv4.path == "/admin/login.php"

    ipv6 = parse_url("http://[::1]:9090/status")
    assert ipv6.is_ip_address is True
    assert ipv6.hostname == "::1"
    assert ipv6.domain == "::1"
    assert ipv6.port == 9090
    assert ipv6.path == "/status"


def test_parse_phishing_obfuscation_edge_cases() -> None:
    """Verify userinfo '@' spoofing, invalid ports, and blank query params."""
    spoofed = parse_url("https://www.paypal.com@evil-phish.tk/login?token=&id=1&id=2")
    assert spoofed.has_userinfo is True
    assert spoofed.hostname == "evil-phish.tk"
    assert spoofed.domain == "evil-phish"
    assert spoofed.suffix == "tk"
    assert spoofed.query_params == {"token": [""], "id": ["1", "2"]}

    bad_port = parse_url("http://phish.example.com:99999/update")
    assert bad_port.hostname == "phish.example.com"
    assert bad_port.port is None
    assert bad_port.path == "/update"


def test_parse_url_to_dict() -> None:
    """Verify ParsedURL.to_dict returns expected dictionary fields."""
    data = parse_url("https://example.com/path?a=1").to_dict()
    assert data["protocol"] == "https"
    assert data["domain"] == "example"
    assert data["suffix"] == "com"
    assert data["query_params"] == {"a": ["1"]}


@pytest.mark.parametrize(
    "invalid_input",
    [
        "",
        "   ",
        "\t\n",
        None,
        12345,
        "https://example.com/\x00evil",
    ],
)
def test_parse_url_invalid_inputs_raise_value_error(invalid_input: object) -> None:
    """Verify invalid or empty inputs raise ValueError cleanly."""
    with pytest.raises(ValueError):
        parse_url(invalid_input)  # type: ignore[arg-type]

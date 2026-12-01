"""Static phishing and suspicious URL analysis module.

All checks are strictly static (regular expressions and urllib.parse);
this module NEVER opens, fetches, resolves, or visits any extracted URL.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import unquote, urlparse

# Common URL shorteners frequently abused in phishing & spam campaigns
URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rb.gy",
        "cutt.ly",
        "shorturl.at",
        "tiny.cc",
        "lnkd.in",
        "rebrand.ly",
        "s.id",
        "bl.ink",
        "v.gd",
        "cli.gs",
        "adf.ly",
        "bit.do",
        "mcaf.ee",
        "soo.gd",
        "tiny.pl",
        "x.co",
        "u.to",
        "qr.ae",
        "tr.im",
    }
)

# High-risk TLDs commonly abused in disposable/phishing infrastructure
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "click",
        "work",
        "zip",
        "mov",
        "icu",
        "buzz",
        "rest",
        "loan",
        "cam",
        "monster",
        "surf",
        "quest",
        "cfd",
        "sbs",
        "shop",
        "support",
    }
)

# Brand keywords often abused in misleading subdomains or path spoofing
PROTECTED_BRAND_KEYWORDS: tuple[str, ...] = (
    "paypal",
    "microsoft",
    "office365",
    "outlook",
    "apple",
    "icloud",
    "amazon",
    "google",
    "gmail",
    "netflix",
    "chase",
    "bankofamerica",
    "wellsfargo",
    "citibank",
    "hsbc",
    "barclays",
    "dhl",
    "fedex",
    "usps",
    "ups",
    "irs",
    "linkedin",
    "facebook",
    "instagram",
    "coinbase",
    "binance",
    "dropbox",
    "docusign",
    "adobe",
)

# Official registrable domains corresponding to brand keywords (used to avoid
# flagging legitimate brand URLs such as login.microsoftonline.com or www.paypal.com)
OFFICIAL_BRAND_DOMAINS: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com", "paypalobjects.com"),
    "microsoft": ("microsoft.com", "microsoftonline.com", "live.com", "office.com", "azure.com"),
    "office365": ("office.com", "office365.com", "microsoft.com", "microsoftonline.com"),
    "outlook": ("outlook.com", "live.com", "microsoft.com"),
    "apple": ("apple.com", "icloud.com"),
    "icloud": ("icloud.com", "apple.com"),
    "amazon": ("amazon.com", "amazon.co.uk", "amazon.in", "aws.amazon.com"),
    "google": ("google.com", "accounts.google.com", "googleapis.com"),
    "gmail": ("gmail.com", "google.com"),
    "netflix": ("netflix.com",),
    "chase": ("chase.com", "jpmorganchase.com"),
    "bankofamerica": ("bankofamerica.com",),
    "wellsfargo": ("wellsfargo.com",),
    "citibank": ("citi.com", "citibank.com"),
    "hsbc": ("hsbc.com", "hsbc.co.uk"),
    "barclays": ("barclays.co.uk", "barclays.com"),
    "dhl": ("dhl.com",),
    "fedex": ("fedex.com",),
    "usps": ("usps.com",),
    "ups": ("ups.com",),
    "irs": ("irs.gov",),
    "linkedin": ("linkedin.com",),
    "facebook": ("facebook.com", "fb.com"),
    "instagram": ("instagram.com",),
    "coinbase": ("coinbase.com",),
    "binance": ("binance.com",),
    "dropbox": ("dropbox.com",),
    "docusign": ("docusign.com", "docusign.net"),
    "adobe": ("adobe.com",),
}

SUSPICIOUS_URL_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "update",
    "billing",
    "password",
    "credential",
    "webscr",
    "banking",
    "wallet",
    "confirm",
    "suspend",
    "unlock",
    "security-check",
    "auth",
    "recover",
    "reset",
    "invoice",
    "payroll",
)

DANGEROUS_EXTENSIONS: tuple[str, ...] = (
    ".exe",
    ".scr",
    ".bat",
    ".cmd",
    ".vbs",
    ".js",
    ".hta",
    ".msi",
    ".ps1",
    ".zip",
    ".rar",
    ".iso",
    ".apk",
)

# Multi-part public suffixes so domains like example.co.uk aren't treated as 3-level subdomains
SECOND_LEVEL_PUBLIC_SUFFIXES: frozenset[str] = frozenset(
    {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "co.in", "co.jp", "com.br"}
)

_RAW_URL_REGEX = re.compile(
    r"""
    (?:
        (?:https?|hxxps?|ftp)://[^\s<>'"()\[\]{}]+
        |
        (?:https?|hxxps?)\[://\][^\s<>'"()\[\]{}]+
        |
        \bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s<>'"()\[\]{}]*)?
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


@dataclass
class URLFinding:
    """Detailed static analysis result for a single extracted URL."""

    raw_url: str
    normalized_url: str
    domain: str
    is_suspicious: bool
    is_shortened: bool = False
    is_ip_based: bool = False
    has_punycode: bool = False
    severity: str = "Safe"
    risk_points: int = 0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class URLAnalysisReport:
    """Aggregate URL analysis results across an email."""

    urls_found: list[str]
    total_urls: int
    suspicious_urls: list[URLFinding]
    all_findings: list[URLFinding]
    shortened_url_count: int
    ip_url_count: int
    punycode_url_count: int
    total_url_risk: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "urls_found": self.urls_found,
            "total_urls": self.total_urls,
            "suspicious_urls": [u.to_dict() for u in self.suspicious_urls],
            "all_findings": [u.to_dict() for u in self.all_findings],
            "shortened_url_count": self.shortened_url_count,
            "ip_url_count": self.ip_url_count,
            "punycode_url_count": self.punycode_url_count,
            "total_url_risk": self.total_url_risk,
            "summary": self.summary,
        }


def _deobfuscate_url(raw_url: str) -> tuple[str, bool]:
    """Normalize defanged URLs (e.g., hxxp://, [.]) while tracking obfuscation."""
    was_obfuscated = False
    normalized = raw_url.strip().rstrip(".,;!?)\"'")
    if re.search(r"hxxps?", normalized, re.IGNORECASE) or "[.]" in normalized or "[://]" in normalized:
        was_obfuscated = True
    normalized = re.sub(r"^hxxps?", lambda m: "https" if m.group(0).lower().endswith("s") else "http", normalized, flags=re.IGNORECASE)
    normalized = normalized.replace("[://]", "://").replace("[.]", ".")
    if normalized.lower().startswith("www."):
        normalized = "http://" + normalized
    return normalized, was_obfuscated


def extract_urls(text: str | None) -> list[str]:
    """Extract unique URLs from email content in order of appearance."""
    if not isinstance(text, str) or not text.strip():
        return []
    matches = _RAW_URL_REGEX.findall(text)
    seen: set[str] = set()
    urls: list[str] = []
    for match in matches:
        cleaned = match.strip().rstrip(".,;!?)\"'<>")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def _get_registrable_domain(hostname: str) -> str:
    parts = [p for p in hostname.lower().strip(".").split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    last_two = ".".join(parts[-2:])
    if last_two in SECOND_LEVEL_PUBLIC_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def _is_ip_hostname(hostname: str) -> tuple[bool, str]:
    if not hostname:
        return False, ""
    host_clean = hostname.strip("[]")
    # Standard IPv4 / IPv6
    try:
        ip_obj = ipaddress.ip_address(host_clean)
        return True, f"IPv{ip_obj.version}"
    except ValueError:
        pass
    # Obfuscated integer / hex / octal IPv4 (e.g. http://3232235777 or 0x7f.0.0.1)
    if re.fullmatch(r"(?:0x[0-9a-f]+|\d+)", host_clean, re.IGNORECASE):
        return True, "integer/hex-encoded IP"
    if re.fullmatch(r"(?:0x[0-9a-f]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-f]+|0[0-7]+|\d+)){3}", host_clean, re.IGNORECASE):
        return True, "hex/octal-encoded IPv4"
    return False, ""


def analyze_single_url(raw_url: str) -> URLFinding:
    """Inspect a single URL statically for phishing and deception indicators."""
    normalized, was_obfuscated = _deobfuscate_url(raw_url)
    parsed = urlparse(normalized)

    hostname = (parsed.hostname or "").lower()
    netloc = parsed.netloc.lower()
    path_and_query = unquote((parsed.path or "") + ("?" + parsed.query if parsed.query else "")).lower()

    reasons: list[str] = []
    risk_points = 0
    is_shortened = False
    is_ip_based = False
    has_punycode = False

    if was_obfuscated:
        reasons.append("URL uses defanged/obfuscated notation (e.g., hxxp or [.]).")
        risk_points += 12

    if not hostname:
        reasons.append("Malformed URL structure with missing or unparseable hostname.")
        risk_points += 15
        return URLFinding(
            raw_url=raw_url,
            normalized_url=normalized,
            domain="",
            is_suspicious=True,
            severity="High",
            risk_points=risk_points,
            reasons=reasons,
        )

    # 1. Userinfo / '@' trick in netloc (e.g. https://paypal.com@evil.com)
    if "@" in netloc:
        reasons.append("Contains '@' in URL authority, which can mask the true destination host.")
        risk_points += 25

    # 2. IP-address-based host check
    ip_flag, ip_kind = _is_ip_hostname(hostname)
    if ip_flag:
        is_ip_based = True
        reasons.append(f"Uses a direct {ip_kind} address ({hostname}) instead of a registered domain name.")
        risk_points += 25

    # 3. Punycode / IDN homoglyph check
    if "xn--" in hostname:
        has_punycode = True
        reasons.append("Contains Punycode ('xn--') internationalized domain label, often used for homograph spoofing.")
        risk_points += 22
    if any(ord(ch) > 127 for ch in hostname):
        has_punycode = True
        reasons.append("Contains non-ASCII Unicode characters in hostname (potential IDN homoglyph attack).")
        risk_points += 22

    registrable = _get_registrable_domain(hostname) if not is_ip_based else hostname

    # 4. Shortened URL check
    if hostname in URL_SHORTENERS or registrable in URL_SHORTENERS:
        is_shortened = True
        reasons.append(f"Uses a URL shortening service ({registrable}), obscuring the final destination.")
        risk_points += 15

    # 5. Subdomain depth and brand-in-subdomain spoofing
    if not is_ip_based:
        labels = [lbl for lbl in hostname.split(".") if lbl]
        reg_labels = registrable.split(".")
        subdomain_labels = labels[: max(0, len(labels) - len(reg_labels))]

        if len(subdomain_labels) >= 3:
            reasons.append(f"Excessive subdomain nesting ({len(subdomain_labels)} levels) in '{hostname}'.")
            risk_points += 14

        subdomain_str = ".".join(subdomain_labels)
        for brand in PROTECTED_BRAND_KEYWORDS:
            if brand in subdomain_str:
                official_domains = OFFICIAL_BRAND_DOMAINS.get(brand, ())
                if registrable not in official_domains:
                    reasons.append(
                        f"Brand keyword '{brand}' appears in subdomain while registrable domain is '{registrable}'."
                    )
                    risk_points += 25
                    break

        # Also check hyphenated brand spoofing in registrable domain itself (e.g. paypal-verify.com)
        for brand in PROTECTED_BRAND_KEYWORDS:
            official_domains = OFFICIAL_BRAND_DOMAINS.get(brand, ())
            if brand in registrable and registrable not in official_domains:
                reasons.append(
                    f"Domain '{registrable}' embeds protected brand name '{brand}' on an unofficial domain."
                )
                risk_points += 22
                break

        # 6. Suspicious TLD
        tld = labels[-1] if labels else ""
        if tld in SUSPICIOUS_TLDS:
            reasons.append(f"Uses high-risk top-level domain '.{tld}' frequently seen in phishing campaigns.")
            risk_points += 14

        # 7. Excessive hyphens in domain
        if registrable.count("-") >= 2 or hostname.count("-") >= 3:
            reasons.append("Domain contains multiple hyphens, a common pattern in lookalike domains.")
            risk_points += 10

    # 8. Non-standard port
    if parsed.port is not None and parsed.port not in (80, 443):
        reasons.append(f"Uses non-standard network port (:{parsed.port}).")
        risk_points += 12

    # 9. Suspicious keywords in path/query + insecure HTTP check
    matched_keywords = sorted({kw for kw in SUSPICIOUS_URL_KEYWORDS if kw in path_and_query})
    if matched_keywords:
        reasons.append(f"Contains sensitive/credential-related URL keywords: {', '.join(matched_keywords[:5])}.")
        risk_points += min(16, 6 + 3 * len(matched_keywords))

    if parsed.scheme == "http" and (matched_keywords or is_ip_based or "@" in netloc):
        reasons.append("Uses unencrypted HTTP alongside sensitive keywords or high-risk indicators.")
        risk_points += 10

    # 10. Structural anomalies: length, percent-encoding abuse, executable extensions
    if len(normalized) > 110:
        reasons.append(f"Unusually long URL ({len(normalized)} characters), which may conceal redirect targets.")
        risk_points += 8

    pct_count = normalized.count("%")
    if pct_count >= 5:
        reasons.append(f"Heavy percent-encoding ({pct_count} encoded sequences) detected in URL.")
        risk_points += 10

    if any(path_and_query.endswith(ext) or (ext + "?") in path_and_query for ext in DANGEROUS_EXTENSIONS):
        reasons.append("Points directly to an executable or archive file extension.")
        risk_points += 20

    if re.search(r"\.(?:pdf|docx?|xlsx?|txt)\.(?:exe|scr|html?|js|zip)\b", path_and_query):
        reasons.append("Uses misleading double file extension in URL path.")
        risk_points += 22

    is_suspicious = len(reasons) > 0
    if risk_points >= 25:
        severity = "High"
    elif risk_points >= 12:
        severity = "Medium"
    elif risk_points > 0:
        severity = "Low"
    else:
        severity = "Safe"

    return URLFinding(
        raw_url=raw_url,
        normalized_url=normalized,
        domain=hostname,
        is_suspicious=is_suspicious,
        is_shortened=is_shortened,
        is_ip_based=is_ip_based,
        has_punycode=has_punycode,
        severity=severity,
        risk_points=min(100, risk_points),
        reasons=reasons,
    )


def analyze_urls_in_text(text: str | None) -> URLAnalysisReport:
    """Extract and statically analyze all URLs within an email text."""
    urls = extract_urls(text)
    findings = [analyze_single_url(u) for u in urls]
    suspicious = [f for f in findings if f.is_suspicious]

    shortened_count = sum(1 for f in findings if f.is_shortened)
    ip_count = sum(1 for f in findings if f.is_ip_based)
    punycode_count = sum(1 for f in findings if f.has_punycode)

    if not findings:
        summary = "No URLs were detected in the email content."
        total_risk = 0
    elif not suspicious:
        summary = f"Detected {len(findings)} URL(s); no suspicious structural patterns flagged."
        total_risk = 0
    else:
        total_risk = min(100, max(f.risk_points for f in suspicious) + 5 * max(0, len(suspicious) - 1))
        summary = (
            f"Detected {len(findings)} URL(s), of which {len(suspicious)} exhibited suspicious "
            f"characteristics (shortened: {shortened_count}, IP-based: {ip_count}, punycode/IDN: {punycode_count})."
        )

    return URLAnalysisReport(
        urls_found=urls,
        total_urls=len(urls),
        suspicious_urls=suspicious,
        all_findings=findings,
        shortened_url_count=shortened_count,
        ip_url_count=ip_count,
        punycode_url_count=punycode_count,
        total_url_risk=total_risk,
        summary=summary,
    )

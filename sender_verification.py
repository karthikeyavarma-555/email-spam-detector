"""Sender verification module separating heuristic domain/identity checks
from actual email authentication (SPF, DKIM, DMARC) inspection.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from url_analyzer import OFFICIAL_BRAND_DOMAINS, SUSPICIOUS_TLDS, _get_registrable_domain

try:
    import dns.resolver  # type: ignore

    DNSPYTHON_AVAILABLE = True
except ImportError:
    DNSPYTHON_AVAILABLE = False

_EMAIL_ADDRESS_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)
_EMBEDDED_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")

# Well-known trusted consumer/enterprise/institutional domains
TRUSTED_DOMAINS: frozenset[str] = frozenset(
    {
        "google.com",
        "gmail.com",
        "microsoft.com",
        "microsoftonline.com",
        "outlook.com",
        "live.com",
        "apple.com",
        "icloud.com",
        "amazon.com",
        "paypal.com",
        "github.com",
        "linkedin.com",
        "netflix.com",
        "chase.com",
        "bankofamerica.com",
        "wellsfargo.com",
        "citibank.com",
        "citi.com",
        "dhl.com",
        "fedex.com",
        "ups.com",
        "usps.com",
        "irs.gov",
        "dropbox.com",
        "docusign.com",
        "adobe.com",
        "stripe.com",
        "yahoo.com",
        "proton.me",
        "protonmail.com",
    }
)

FREE_WEBMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "live.com",
        "aol.com",
        "icloud.com",
        "mail.com",
        "gmx.com",
        "yandex.com",
        "protonmail.com",
        "proton.me",
        "zoho.com",
    }
)

DISPOSABLE_MAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "mailinator.com",
        "guerrillamail.com",
        "10minutemail.com",
        "tempmail.com",
        "yopmail.com",
        "sharklasers.com",
        "trashmail.com",
    }
)

BRAND_DISPLAY_ALIASES: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal",),
    "microsoft": ("microsoft", "office 365", "office365", "onedrive", "teams"),
    "apple": ("apple", "apple id", "icloud", "app store"),
    "amazon": ("amazon", "prime video", "aws"),
    "google": ("google", "gmail", "google workspace"),
    "netflix": ("netflix",),
    "chase": ("chase", "jpmorgan"),
    "bankofamerica": ("bank of america",),
    "wellsfargo": ("wells fargo",),
    "citibank": ("citibank", "citi"),
    "dhl": ("dhl",),
    "fedex": ("fedex",),
    "usps": ("usps", "postal service"),
    "irs": ("irs", "internal revenue"),
    "linkedin": ("linkedin",),
    "docusign": ("docusign",),
    "dropbox": ("dropbox",),
    "coinbase": ("coinbase",),
}


@dataclass
class HeuristicSenderResult:
    """Heuristic (non-cryptographic) sender identity & domain risk findings."""

    sender_email: str
    display_name: str
    is_valid_format: bool
    sender_domain: str
    registrable_domain: str
    is_trusted_domain: bool
    is_free_webmail: bool
    display_name_mismatch: bool
    lookalike_targets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    heuristic_risk_points: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EmailAuthenticationResult:
    """Actual email authentication (SPF, DKIM, DMARC) verification result."""

    verified: bool
    spf_status: str
    dkim_status: str
    dmarc_status: str
    dns_spf_record: str | None = None
    dns_dmarc_record: str | None = None
    header_evidence: list[str] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SenderVerificationReport:
    """Combined report strictly separating heuristics from authentication checks."""

    heuristics: HeuristicSenderResult
    authentication: EmailAuthenticationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "heuristics": self.heuristics.to_dict(),
            "authentication": self.authentication.to_dict(),
        }


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _normalize_homoglyphs(label: str) -> str:
    """Convert common leetspeak/homoglyph substitutions back to ASCII letters."""
    text = label.lower()
    text = text.replace("rn", "m").replace("vv", "w").replace("cl", "d")
    trans = str.maketrans(
        {
            "0": "o",
            "1": "l",
            "3": "e",
            "4": "a",
            "5": "s",
            "7": "t",
            "8": "b",
            "@": "a",
            "$": "s",
        }
    )
    return text.translate(trans)


def _find_lookalike_domains(registrable_domain: str) -> list[str]:
    """Detect domain typosquatting or homoglyph similarity against official brand domains."""
    if not registrable_domain or "." not in registrable_domain:
        return []

    sender_sld = registrable_domain.split(".")[0]
    normalized_sld = _normalize_homoglyphs(sender_sld)
    sld_segments = [seg for seg in sender_sld.split("-") if len(seg) >= 4]
    norm_segments = [_normalize_homoglyphs(seg) for seg in sld_segments]
    all_official: list[str] = sorted({dom for doms in OFFICIAL_BRAND_DOMAINS.values() for dom in doms})

    if registrable_domain in all_official:
        return []

    matches: list[str] = []
    for official_dom in all_official:
        official_sld = official_dom.split(".")[0]
        if len(official_sld) < 4:
            continue

        # Direct normalized homoglyph match (e.g., paypa1.com -> paypal, paypa1-alerts.xyz -> paypal)
        if (normalized_sld == official_sld or official_sld in norm_segments) and registrable_domain != official_dom:
            matches.append(f"'{registrable_domain}' visually mimics '{official_dom}' via character substitution.")
            continue

        # Small edit distance on full domain or SLD
        dom_dist = _levenshtein_distance(registrable_domain, official_dom)
        sld_dist = _levenshtein_distance(sender_sld, official_sld)
        norm_dist = _levenshtein_distance(normalized_sld, official_sld)

        if dom_dist <= 2 or (len(official_sld) >= 5 and min(sld_dist, norm_dist) == 1):
            matches.append(
                f"'{registrable_domain}' is suspiciously similar to trusted domain '{official_dom}' (possible typosquatting)."
            )
    return matches


def validate_sender_email(sender_email: str | None) -> tuple[bool, str, str]:
    """Validate email syntax and return (is_valid, normalized_email, domain)."""
    if not isinstance(sender_email, str) or not sender_email.strip():
        return False, "", ""
    cleaned = sender_email.strip().lower()
    # Handle "Name <email@domain>" if passed directly
    if "<" in cleaned and ">" in cleaned:
        match = re.search(r"<([^>]+)>", cleaned)
        if match:
            cleaned = match.group(1).strip()

    if not _EMAIL_ADDRESS_RE.fullmatch(cleaned):
        return False, cleaned, ""

    domain = cleaned.split("@", 1)[1]
    if ".." in cleaned or domain.startswith("-") or domain.endswith("-"):
        return False, cleaned, domain
    return True, cleaned, domain


def analyze_sender_heuristics(
    sender_email: str | None,
    display_name: str | None = "",
) -> HeuristicSenderResult:
    """Perform heuristic sender validation, domain reputation, and mismatch checks."""
    disp = (display_name or "").strip()
    is_valid, normalized_email, domain = validate_sender_email(sender_email)

    warnings: list[str] = []
    notes: list[str] = []
    risk_points = 0

    if not normalized_email:
        warnings.append("Sender email address was not provided.")
        return HeuristicSenderResult(
            sender_email="",
            display_name=disp,
            is_valid_format=False,
            sender_domain="",
            registrable_domain="",
            is_trusted_domain=False,
            is_free_webmail=False,
            display_name_mismatch=False,
            warnings=warnings,
            heuristic_risk_points=10,
        )

    if not is_valid:
        warnings.append(f"Invalid sender email address format: '{normalized_email}'.")
        return HeuristicSenderResult(
            sender_email=normalized_email,
            display_name=disp,
            is_valid_format=False,
            sender_domain=domain,
            registrable_domain=_get_registrable_domain(domain) if domain else "",
            is_trusted_domain=False,
            is_free_webmail=False,
            display_name_mismatch=False,
            warnings=warnings,
            heuristic_risk_points=25,
        )

    registrable = _get_registrable_domain(domain)
    is_trusted = domain in TRUSTED_DOMAINS or registrable in TRUSTED_DOMAINS
    is_free_webmail = registrable in FREE_WEBMAIL_DOMAINS

    if is_trusted and not is_free_webmail:
        notes.append(f"Sender domain '{registrable}' matches a recognized official domain (note: domain string alone can be spoofed without SPF/DKIM/DMARC verification).")
    elif is_free_webmail:
        notes.append(f"Sender uses a free public webmail provider ('{registrable}').")

    # 1. Disposable email provider check
    if registrable in DISPOSABLE_MAIL_DOMAINS:
        warnings.append(f"Sender domain '{registrable}' is a disposable/temporary email service.")
        risk_points += 25

    # 2. Suspicious TLD or Punycode in sender domain
    tld = domain.rsplit(".", 1)[-1]
    if tld in SUSPICIOUS_TLDS:
        warnings.append(f"Sender domain uses high-risk TLD '.{tld}'.")
        risk_points += 18

    if "xn--" in domain or any(ord(ch) > 127 for ch in domain):
        warnings.append("Sender domain contains Punycode or non-ASCII characters (potential IDN spoofing).")
        risk_points += 25

    # 3. Structural anomalies in sender domain / local-part
    if registrable.count("-") >= 2 or domain.count("-") >= 3:
        warnings.append(f"Sender domain '{domain}' contains multiple hyphens, typical of synthetic phishing domains.")
        risk_points += 12

    local_part = normalized_email.split("@", 1)[0]
    if len(re.findall(r"\d", local_part)) >= 5 and any(kw in local_part for kw in ("verify", "security", "support", "alert", "noreply")):
        warnings.append("Sender local-part combines service keywords with a long numeric string.")
        risk_points += 10

    # 4. Display-name vs sender-domain mismatch checks
    display_mismatch = False
    if disp:
        disp_lower = disp.lower()

        # Case A: Display name literally contains a different email address
        embedded_domains = _EMBEDDED_EMAIL_RE.findall(disp_lower)
        for emb_dom in embedded_domains:
            emb_reg = _get_registrable_domain(emb_dom)
            if emb_reg != registrable:
                display_mismatch = True
                warnings.append(
                    f"Display name embeds email domain '{emb_dom}', which mismatches actual sender domain '{domain}'."
                )
                risk_points += 30

        # Case B: Display name claims a protected brand while sender domain is not official
        for brand_key, aliases in BRAND_DISPLAY_ALIASES.items():
            if any(alias in disp_lower for alias in aliases):
                official = OFFICIAL_BRAND_DOMAINS.get(brand_key, ())
                if registrable not in official:
                    display_mismatch = True
                    warnings.append(
                        f"Display name '{disp}' references '{brand_key.title()}', but sender domain '{registrable}' is not an official {brand_key.title()} domain."
                    )
                    risk_points += 30
                    break

    # 5. Domain similarity / lookalike check
    lookalike_warnings = _find_lookalike_domains(registrable)
    if lookalike_warnings:
        warnings.extend(lookalike_warnings)
        risk_points += 28

    # 6. Protected brand embedded inside non-official sender domain (even without display name)
    for brand_key, official in OFFICIAL_BRAND_DOMAINS.items():
        if brand_key in registrable and registrable not in official:
            msg = f"Sender domain '{registrable}' contains brand name '{brand_key}' on an unofficial domain."
            if msg not in warnings:
                warnings.append(msg)
                risk_points += 22
            break

    return HeuristicSenderResult(
        sender_email=normalized_email,
        display_name=disp,
        is_valid_format=True,
        sender_domain=domain,
        registrable_domain=registrable,
        is_trusted_domain=is_trusted,
        is_free_webmail=is_free_webmail,
        display_name_mismatch=display_mismatch,
        lookalike_targets=lookalike_warnings,
        warnings=warnings,
        notes=notes,
        heuristic_risk_points=min(100, risk_points),
    )


def _lookup_dns_txt(domain: str, timeout: float = 3.0) -> list[str]:
    if not DNSPYTHON_AVAILABLE or not domain:
        return []
    resolver = dns.resolver.Resolver()
    resolver.lifetime = timeout
    resolver.timeout = timeout
    answers = resolver.resolve(domain, "TXT")
    records: list[str] = []
    for rdata in answers:
        txt = "".join(
            part.decode("utf-8", errors="replace") if isinstance(part, bytes) else str(part)
            for part in rdata.strings
        )
        records.append(txt)
    return records


def verify_email_authentication(
    sender_domain: str,
    raw_headers: str | None = None,
    perform_dns_lookup: bool = False,
) -> EmailAuthenticationResult:
    """Inspect optional raw email headers and DNS TXT records for SPF/DKIM/DMARC.

    Cryptographic authentication cannot be proven from email body & address alone;
    this function clearly distinguishes what was observed vs what remains unverifiable.
    """
    spf_status = "Unverified"
    dkim_status = "Unverified"
    dmarc_status = "Unverified"
    header_evidence: list[str] = []
    dns_spf_record: str | None = None
    dns_dmarc_record: str | None = None

    has_headers = bool(raw_headers and raw_headers.strip())
    if has_headers and raw_headers is not None:
        headers_text = raw_headers.strip()

        # Parse Authentication-Results / Received-SPF / DKIM-Signature lines
        spf_match = re.search(r"\bspf=(pass|fail|softfail|neutral|none|temperror|permerror)\b", headers_text, re.IGNORECASE)
        if spf_match:
            spf_status = f"Header reported: {spf_match.group(1).lower()}"
            header_evidence.append(f"Authentication-Results / Received-SPF -> spf={spf_match.group(1).lower()}")
        elif re.search(r"^Received-SPF:\s*(\w+)", headers_text, re.IGNORECASE | re.MULTILINE):
            rec_spf = re.search(r"^Received-SPF:\s*(\w+)", headers_text, re.IGNORECASE | re.MULTILINE)
            if rec_spf:
                spf_status = f"Header reported: {rec_spf.group(1).lower()}"
                header_evidence.append(f"Received-SPF header -> {rec_spf.group(1).lower()}")

        dkim_match = re.search(r"\bdkim=(pass|fail|neutral|none|temperror|permerror)\b", headers_text, re.IGNORECASE)
        if dkim_match:
            dkim_status = f"Header reported: {dkim_match.group(1).lower()}"
            header_evidence.append(f"Authentication-Results -> dkim={dkim_match.group(1).lower()}")
        elif re.search(r"^DKIM-Signature:", headers_text, re.IGNORECASE | re.MULTILINE):
            dkim_status = "Signature present (cryptographic check requires raw MIME body & selector DNS key)"
            header_evidence.append("DKIM-Signature header found (not cryptographically validated locally).")

        dmarc_match = re.search(r"\bdmarc=(pass|fail|bestguesspass|none)\b", headers_text, re.IGNORECASE)
        if dmarc_match:
            dmarc_status = f"Header reported: {dmarc_match.group(1).lower()}"
            header_evidence.append(f"Authentication-Results -> dmarc={dmarc_match.group(1).lower()}")

    if perform_dns_lookup and sender_domain:
        if not DNSPYTHON_AVAILABLE:
            header_evidence.append("DNS check skipped: 'dnspython' library is not installed.")
        else:
            try:
                txt_records = _lookup_dns_txt(sender_domain)
                spf_recs = [r for r in txt_records if r.lower().startswith("v=spf1")]
                if spf_recs:
                    dns_spf_record = spf_recs[0]
                    if spf_status == "Unverified":
                        spf_status = "DNS SPF policy published (envelope IP required to evaluate pass/fail)"
                else:
                    if spf_status == "Unverified":
                        spf_status = "No SPF TXT record found in DNS"
            except Exception as exc:
                header_evidence.append(f"SPF DNS lookup unavailable for '{sender_domain}': {exc}")

            try:
                dmarc_records = _lookup_dns_txt(f"_dmarc.{sender_domain}")
                dmarc_recs = [r for r in dmarc_records if r.lower().startswith("v=dmarc1")]
                if dmarc_recs:
                    dns_dmarc_record = dmarc_recs[0]
                    if dmarc_status == "Unverified":
                        dmarc_status = "DNS DMARC policy published (header alignment required for pass/fail)"
                else:
                    if dmarc_status == "Unverified":
                        dmarc_status = "No DMARC TXT record found in DNS"
            except Exception as exc:
                header_evidence.append(f"DMARC DNS lookup unavailable for '_dmarc.{sender_domain}': {exc}")

    if not has_headers and not perform_dns_lookup:
        explanation = (
            "SPF, DKIM, and DMARC cannot be verified because raw SMTP headers (such as "
            "Authentication-Results, Received-SPF, and DKIM-Signature) and DNS checks were not provided. "
            "Without the original mail server headers and SMTP envelope IP, cryptographic sender authenticity "
            "cannot be confirmed from an email address and message body alone."
        )
        verified = False
    elif has_headers and header_evidence:
        explanation = (
            "Authentication results were parsed from the supplied raw email headers. Note that "
            "Authentication-Results headers are trustworthy only when stamped by your own receiving mail server."
        )
        verified = True
    else:
        explanation = (
            "DNS policy records only show whether a domain publishes SPF/DMARC rules; verifying whether a "
            "specific message actually passed requires raw email headers and cryptographic DKIM body-hash validation."
        )
        verified = False

    return EmailAuthenticationResult(
        verified=verified,
        spf_status=spf_status,
        dkim_status=dkim_status,
        dmarc_status=dmarc_status,
        dns_spf_record=dns_spf_record,
        dns_dmarc_record=dns_dmarc_record,
        header_evidence=header_evidence,
        explanation=explanation,
    )


def verify_sender(
    sender_email: str | None,
    display_name: str | None = "",
    raw_headers: str | None = None,
    perform_dns_lookup: bool = False,
) -> SenderVerificationReport:
    """Run both heuristic sender analysis and separate SPF/DKIM/DMARC inspection."""
    heuristics = analyze_sender_heuristics(sender_email=sender_email, display_name=display_name)
    auth = verify_email_authentication(
        sender_domain=heuristics.sender_domain,
        raw_headers=raw_headers,
        perform_dns_lookup=perform_dns_lookup,
    )
    return SenderVerificationReport(heuristics=heuristics, authentication=auth)

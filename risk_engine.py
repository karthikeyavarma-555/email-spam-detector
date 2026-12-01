"""Composite cybersecurity risk scoring engine (0-100) and explainability module.

Important distinction:
The 0-100 Risk Score computed here is a heuristic threat index combining
machine learning confidence with static URL, sender, and social-engineering
indicators. It is NOT a calibrated statistical probability of fraud.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from sender_verification import SenderVerificationReport
from url_analyzer import URLAnalysisReport

URGENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Urgency / account suspension threat", re.compile(r"\b(?:urgent|immediately|within\s+\d+\s+hours?|account\s+(?:suspended|locked|limited|disabled|closed)|final\s+warning|act\s+now)\b", re.IGNORECASE)),
    ("Credential / identity verification request", re.compile(r"\b(?:verify\s+your\s+(?:account|identity|password|login)|confirm\s+your\s+(?:password|pin|ssn|details)|re-?activate|update\s+your\s+(?:billing|payment|credentials))\b", re.IGNORECASE)),
    ("Financial / wire / payment lure", re.compile(r"\b(?:wire\s+transfer|gift\s+card|bitcoin|crypto\s*wallet|unclaimed\s+(?:refund|funds)|tax\s+refund|customs\s+fee|direct\s+deposit|routing\s+number)\b", re.IGNORECASE)),
    ("Generic impersonal greeting", re.compile(r"\b(?:dear\s+(?:customer|user|valued\s+member|account\s+holder|client))\b", re.IGNORECASE)),
    ("Suspicious attachment or invoice lure", re.compile(r"\b(?:attached\s+(?:invoice|document|form|receipt)|open\s+the\s+attachment|enable\s+macros|remittance\s+advice)\b", re.IGNORECASE)),
)

CALIBRATION_DISCLAIMER = (
    "Note: The 0–100 Risk Score is a composite heuristic threat index combining ML "
    "class probabilities with static URL, sender, and social-engineering rules. "
    "It is designed for analyst triage and is NOT a calibrated probability of fraud."
)


@dataclass
class RiskAssessment:
    """Full explainable risk scoring output."""

    risk_score: int
    risk_level: str
    score_breakdown: dict[str, int]
    matched_content_patterns: list[str]
    reasons: list[str]
    recommended_actions: list[str]
    calibration_disclaimer: str = CALIBRATION_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_risk_tier(score: int) -> str:
    """Map numeric 0-100 risk score into Low / Medium / High Risk."""
    if score <= 30:
        return "Low Risk"
    if score <= 60:
        return "Medium Risk"
    return "High Risk"


def detect_social_engineering_patterns(subject: str, body: str) -> tuple[list[str], int]:
    """Detect suspicious social-engineering keywords and patterns in email text."""
    combined = f"{subject or ''}\n{body or ''}".strip()
    if not combined:
        return [], 0

    matched: list[str] = []
    for label, pattern in URGENCY_PATTERNS:
        if pattern.search(combined):
            matched.append(label)

    # Cap content pattern contribution at 15 points
    points = min(15, len(matched) * 5)
    return matched, points


def compute_risk_assessment(
    predicted_label: str,
    confidence_scores: dict[str, float],
    url_report: URLAnalysisReport,
    sender_report: SenderVerificationReport,
    subject: str = "",
    body: str = "",
    top_ml_terms: list[str] | None = None,
) -> RiskAssessment:
    """Calculate a transparent 0-100 risk score, classification rationale, and guidance."""
    reasons: list[str] = []
    p_genuine = float(confidence_scores.get("genuine", 0.0))
    p_spam = float(confidence_scores.get("spam", 0.0))
    p_phish = float(confidence_scores.get("phishing", 0.0))

    body_clean = (body or "").strip()
    subject_clean = (subject or "").strip()
    is_empty_content = not body_clean and not subject_clean

    # 1. Machine Learning Component (0 - 45 points)
    if is_empty_content:
        ml_points = 0
        reasons.append("Email subject and body are empty; ML text classification could not rely on message content.")
    elif predicted_label == "phishing":
        ml_points = int(round(20 + 25 * p_phish))
        reasons.append(f"ML classifier predicted Phishing with {p_phish * 100:.1f}% model confidence.")
    elif predicted_label == "spam":
        ml_points = int(round(12 + 16 * p_spam + 15 * p_phish))
        reasons.append(f"ML classifier predicted Spam with {p_spam * 100:.1f}% model confidence.")
    else:
        # Even when predicted genuine, elevated phishing/spam probability raises base caution
        ml_points = int(round(25 * p_phish + 10 * p_spam))
        reasons.append(f"ML classifier predicted Genuine with {p_genuine * 100:.1f}% model confidence.")

    if top_ml_terms and not is_empty_content:
        reasons.append(f"Top ML lexical signals: {', '.join(top_ml_terms[:6])}.")

    # 2. Suspicious URL Component (0 - 25 points)
    url_points = int(round(min(25, url_report.total_url_risk * 0.45)))
    if url_report.suspicious_urls:
        reasons.append(url_report.summary)
        for finding in url_report.suspicious_urls[:3]:
            for r in finding.reasons[:2]:
                reasons.append(f"URL ({finding.domain or finding.raw_url}): {r}")
    elif url_report.total_urls == 0:
        reasons.append("No embedded URLs were found in the email body.")

    # 3. Sender Verification Heuristics Component (0 - 20 points)
    heur = sender_report.heuristics
    sender_points = int(round(min(20, heur.heuristic_risk_points * 0.45)))
    if heur.warnings:
        for warn in heur.warnings[:4]:
            reasons.append(f"Sender check: {warn}")
    elif heur.is_valid_format and heur.is_trusted_domain and not heur.is_free_webmail:
        reasons.append(f"Sender domain '{heur.registrable_domain}' matches a known legitimate domain list (unauthenticated without SPF/DKIM/DMARC).")

    # Authentication context
    if not sender_report.authentication.verified:
        reasons.append("Email authentication (SPF/DKIM/DMARC) is unverified because raw SMTP headers were not supplied or checked.")

    # 4. Content / Social Engineering Pattern Component (0 - 15 points)
    matched_patterns, pattern_points = detect_social_engineering_patterns(subject_clean, body_clean)
    for pat in matched_patterns:
        reasons.append(f"Content pattern detected: {pat}.")

    raw_total = ml_points + url_points + sender_points + pattern_points
    risk_score = max(0, min(100, raw_total))
    risk_level = classify_risk_tier(risk_score)

    # Tailored actionable security guidance
    recommended_actions = _build_recommendations(
        predicted_label=predicted_label,
        risk_level=risk_level,
        url_report=url_report,
        sender_report=sender_report,
        is_empty_content=is_empty_content,
    )

    return RiskAssessment(
        risk_score=risk_score,
        risk_level=risk_level,
        score_breakdown={
            "ML Model Signal (max 45)": ml_points,
            "Suspicious URLs (max 25)": url_points,
            "Sender Heuristics (max 20)": sender_points,
            "Content Patterns (max 15)": pattern_points,
        },
        matched_content_patterns=matched_patterns,
        reasons=reasons,
        recommended_actions=recommended_actions,
    )


def _build_recommendations(
    predicted_label: str,
    risk_level: str,
    url_report: URLAnalysisReport,
    sender_report: SenderVerificationReport,
    is_empty_content: bool,
) -> list[str]:
    if is_empty_content:
        return [
            "Paste the full email subject and body text to obtain a reliable content classification.",
            "Include raw email headers if you want to inspect SPF, DKIM, and DMARC authentication signals.",
        ]

    actions: list[str] = []
    if risk_level == "High Risk" or predicted_label == "phishing":
        actions.extend(
            [
                "Do NOT click any links, download attachments, or reply with credentials or financial data.",
                "Verify any claimed account alert by opening your browser manually and navigating to the official website.",
                "Report the message to your IT/Security Operations team and block or quarantine the sender.",
            ]
        )
        if url_report.shortened_url_count > 0:
            actions.append("Treat shortened URLs in security/account alerts as high-risk destination masking.")
    elif risk_level == "Medium Risk" or predicted_label == "spam":
        actions.extend(
            [
                "Exercise caution before clicking embedded links or sharing personal information.",
                "Inspect the sender's actual email domain rather than relying on the display name.",
                "Mark as spam/junk if unsolicited, and avoid unsubscribing through unfamiliar external links.",
            ]
        )
    else:
        actions.extend(
            [
                "Message appears low risk based on text and heuristic checks, though standard vigilance still applies.",
                "If the email requests sensitive actions (payments, password resets), confirm via an independent channel.",
            ]
        )

    if not sender_report.heuristics.is_valid_format:
        actions.append("Verify the sender address; an invalid or missing sender address reduces sender trustworthiness.")
    if not sender_report.authentication.verified:
        actions.append("Inspect raw email headers (SPF/DKIM/DMARC) in your mail client before trusting high-stakes requests.")

    return actions

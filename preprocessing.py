"""Text cleaning, normalization, and dataset preprocessing utilities."""

from __future__ import annotations

import html
import re
from email.utils import parseaddr
from html.parser import HTMLParser
from typing import Iterable

import pandas as pd

VALID_LABELS = ("genuine", "spam", "phishing")

# Canonical label mapping for heterogeneous public datasets
LABEL_ALIASES: dict[str, str] = {
    "genuine": "genuine",
    "ham": "genuine",
    "legitimate": "genuine",
    "legit": "genuine",
    "normal": "genuine",
    "safe": "genuine",
    "0": "genuine",
    "spam": "spam",
    "junk": "spam",
    "bulk": "spam",
    "1": "spam",
    "phishing": "phishing",
    "phish": "phishing",
    "fraud": "phishing",
    "scam": "phishing",
    "2": "phishing",
}

_URL_RE = re.compile(
    r"(?:https?|hxxps?|ftp)://[^\s<>'\"()]+|\bwww\.[^\s<>'\"()]+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9_\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_CURRENCY_RE = re.compile(r"[$€£¥]\s?\d+(?:[.,]\d+)?")
_NUMBER_RE = re.compile(r"\b\d+\b")

# Common English stopwords kept minimal to avoid stripping phishing cues like
# "you", "your", "not", "no", "verify", "now", "here", "this".
BASIC_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "was",
        "were",
        "which",
        "while",
        "who",
        "whom",
        "with",
        "would",
    }
)


class _VisibleTextExtractor(HTMLParser):
    """Extract visible text from HTML while ignoring script and style blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in {"script", "style", "head", "noscript"}:
            self._skip_depth += 1
        elif tag_lower == "a" and self._skip_depth == 0:
            for attr_name, attr_val in attrs:
                if attr_name.lower() == "href" and attr_val:
                    href = attr_val.strip()
                    if href.lower().startswith(("http://", "https://", "hxxp://", "hxxps://")):
                        self._chunks.append(f" {href} ")
        elif tag_lower in {"br", "p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4"}:
            self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in {"script", "style", "head", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_lower in {"p", "div", "li", "tr", "h1", "h2", "h3", "h4"}:
            self._chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        return " ".join(self._chunks)


def strip_html(text: str) -> str:
    """Safely strip HTML tags and unescape HTML entities."""
    if not isinstance(text, str) or not text:
        return ""
    if "<" not in text and "&" not in text:
        return text
    parser = _VisibleTextExtractor()
    try:
        parser.feed(text)
        parser.close()
        extracted = parser.get_text()
    except Exception:
        extracted = _HTML_TAG_RE.sub(" ", text)
    extracted = html.unescape(extracted)
    return _MULTI_SPACE_RE.sub(" ", extracted).strip()


def extract_sender_parts(raw_sender: str | None) -> tuple[str, str]:
    """Parse a raw sender header into (display_name, email_address)."""
    if not isinstance(raw_sender, str) or not raw_sender.strip():
        return "", ""
    display_name, address = parseaddr(raw_sender.strip())
    return display_name.strip(), address.strip().lower()


def clean_email_text(
    text: str | None,
    remove_stopwords: bool = True,
    normalize_urls: bool = True,
) -> str:
    """Clean and normalize email text for TF-IDF feature extraction.

    Steps:
    1. Decode HTML entities and strip HTML tags/scripts.
    2. Normalize URLs and email addresses to semantic tokens while preserving
       informative domain/path tokens when helpful.
    3. Normalize currency values and numbers.
    4. Lowercase, strip punctuation/symbols, and collapse whitespace.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = strip_html(text)

    if normalize_urls:
        def _url_replacer(match: re.Match[str]) -> str:
            raw_url = match.group(0)
            # Keep structural hint token + readable words from host/path
            token_words = re.findall(r"[a-zA-Z]{3,}", raw_url)
            filtered = [w.lower() for w in token_words[:6] if w.lower() not in {"http", "https", "hxxp", "www", "html", "htm"}]
            return " url_token " + " ".join(filtered) + " "

        cleaned = _URL_RE.sub(_url_replacer, cleaned)

    cleaned = _EMAIL_RE.sub(" email_token ", cleaned)
    cleaned = _CURRENCY_RE.sub(" money_token ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _NUMBER_RE.sub(" num_token ", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)

    tokens = cleaned.split()
    if remove_stopwords:
        tokens = [
            tok for tok in tokens
            if tok not in BASIC_STOPWORDS and (len(tok) > 1 or tok.endswith("_token"))
        ]
    else:
        tokens = [tok for tok in tokens if len(tok) > 1 or tok.endswith("_token")]

    return _MULTI_SPACE_RE.sub(" ", " ".join(tokens)).strip()


def combine_email_fields(
    subject: str | None = "",
    body: str | None = "",
    sender_email: str | None = "",
    display_name: str | None = "",
) -> str:
    """Combine subject, body, and sender domain context into a unified text string."""
    parts: list[str] = []
    if subject and subject.strip():
        parts.append(f"Subject: {subject.strip()}")
    if display_name and display_name.strip():
        parts.append(f"SenderName: {display_name.strip()}")
    if sender_email and "@" in sender_email:
        domain = sender_email.split("@", 1)[1].strip().lower()
        if domain:
            parts.append(f"SenderDomain: {domain.replace('.', ' ')}")
    if body and body.strip():
        parts.append(body.strip())
    return "\n".join(parts)


def normalize_label(label: object) -> str | None:
    """Map heterogeneous dataset labels into ('genuine', 'spam', 'phishing')."""
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None
    key = str(label).strip().lower()
    return LABEL_ALIASES.get(key)


def preprocess_dataframe(df: pd.DataFrame, min_clean_length: int = 10) -> pd.DataFrame:
    """Validate, clean, deduplicate, and normalize a labelled email DataFrame.

    Expects columns at least ['email', 'label'] and optionally ['sender'].
    Returns a clean DataFrame with columns:
        ['email', 'sender', 'label', 'cleaned_text', 'char_length', 'word_count']
    """
    required = {"email", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {sorted(missing)}")

    work = df.copy()
    if "sender" not in work.columns:
        work["sender"] = ""

    work["email"] = work["email"].fillna("").astype(str).str.strip()
    work["sender"] = work["sender"].fillna("").astype(str).str.strip()
    work["label"] = work["label"].map(normalize_label)

    # Drop invalid labels or empty emails
    work = work[work["label"].isin(VALID_LABELS) & (work["email"].str.len() > 0)].copy()

    # Clean text for TF-IDF
    def _build_cleaned_row(row: pd.Series) -> str:
        _, sender_addr = extract_sender_parts(row["sender"])
        sender_domain_hint = ""
        if "@" in sender_addr:
            sender_domain_hint = " " + sender_addr.split("@", 1)[1].replace(".", " ")
        return clean_email_text(row["email"] + sender_domain_hint)

    work["cleaned_text"] = work.apply(_build_cleaned_row, axis=1)
    work = work[work["cleaned_text"].str.len() >= min_clean_length].copy()

    # Deduplicate on normalized cleaned text + label to avoid train/test overlap leakage
    work = work.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)

    work["char_length"] = work["cleaned_text"].str.len()
    work["word_count"] = work["cleaned_text"].str.split().str.len()

    ordered_cols: list[str] = ["email", "sender", "label", "cleaned_text", "char_length", "word_count"]
    extra_cols: Iterable[str] = [c for c in work.columns if c not in ordered_cols]
    return work[ordered_cols + list(extra_cols)]

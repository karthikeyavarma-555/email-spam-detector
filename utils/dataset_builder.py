"""Public email corpus downloader, parser, and unified CSV dataset builder.

Sources used (legally usable public research corpora):
- Apache SpamAssassin Public Corpus (easy_ham, hard_ham -> genuine; spam, spam_2 -> spam)
- Jose Nazario Phishing Corpus (CC-BY 4.0) (phishing2.mbox, phishing3.mbox -> phishing)

Falls back to a clearly marked synthetic illustrative dataset ONLY if public
downloads are unreachable.
"""

from __future__ import annotations

import email
import json
import random
import tarfile
from email import policy
from email.header import decode_header, make_header
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from utils.preprocessing import strip_html

PUBLIC_CORPUS_SOURCES = {
    "spamassassin_easy_ham": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
        "filename": "20030228_easy_ham.tar.bz2",
        "label": "genuine",
        "format": "tar_bz2",
    },
    "spamassassin_hard_ham": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
        "filename": "20030228_hard_ham.tar.bz2",
        "label": "genuine",
        "format": "tar_bz2",
    },
    "spamassassin_spam": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
        "filename": "20030228_spam.tar.bz2",
        "label": "spam",
        "format": "tar_bz2",
    },
    "spamassassin_spam_2": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2",
        "filename": "20050311_spam_2.tar.bz2",
        "label": "spam",
        "format": "tar_bz2",
    },
    "nazario_phishing0": {
        "url": "https://monkey.org/~jose/phishing/phishing0.mbox",
        "filename": "phishing0.mbox",
        "label": "phishing",
        "format": "mbox",
    },
    "nazario_phishing1": {
        "url": "https://monkey.org/~jose/phishing/phishing1.mbox",
        "filename": "phishing1.mbox",
        "label": "phishing",
        "format": "mbox",
    },
    "nazario_phishing2": {
        "url": "https://monkey.org/~jose/phishing/phishing2.mbox",
        "filename": "phishing2.mbox",
        "label": "phishing",
        "format": "mbox",
    },
}


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value))).strip()
    except Exception:
        return str(value).strip()


def _decode_payload_bytes(part: email.message.Message) -> str:
    payload = part.get_payload(decode=True)
    if payload is None:
        raw = part.get_payload()
        return raw if isinstance(raw, str) else ""
    charset = part.get_content_charset() or "utf-8"
    for enc in (charset, "utf-8", "latin-1", "cp1252"):
        try:
            return payload.decode(enc, errors="replace")
        except (LookupError, UnicodeDecodeError):
            continue
    return payload.decode("utf-8", errors="replace")


def _extract_body_from_message(msg: email.message.Message) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            disposition = (part.get("Content-Disposition") or "").lower()
            if "attachment" in disposition:
                continue
            ctype = part.get_content_type()
            if ctype == "text/plain":
                plain_parts.append(_decode_payload_bytes(part))
            elif ctype == "text/html":
                html_parts.append(_decode_payload_bytes(part))
    else:
        ctype = msg.get_content_type()
        text = _decode_payload_bytes(msg)
        if ctype == "text/html":
            html_parts.append(text)
        else:
            plain_parts.append(text)

    if plain_parts:
        body = "\n".join(p.strip() for p in plain_parts if p and p.strip())
        if body:
            return body
    if html_parts:
        raw_html = "\n".join(p.strip() for p in html_parts if p and p.strip())
        return strip_html(raw_html)
    return ""


def _parse_raw_email_bytes(raw_bytes: bytes, label: str) -> dict[str, str] | None:
    try:
        msg = email.message_from_bytes(raw_bytes, policy=policy.compat32)
    except Exception:
        return None

    subject = _decode_mime_header(msg.get("Subject"))
    if "DON'T DELETE THIS MESSAGE -- FOLDER INTERNAL DATA" in subject:
        return None

    sender = _decode_mime_header(msg.get("From"))
    body = _extract_body_from_message(msg)
    body = body.replace("\r\n", "\n").strip()

    if len(body) < 25:
        return None

    # Keep bounded size per email to avoid massive base64 leftovers or huge logs
    body = body[:6000]
    combined_email = f"Subject: {subject}\n\n{body}" if subject else body

    return {
        "email": combined_email,
        "sender": sender,
        "label": label,
    }


def _download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with tmp_path.open("wb") as fh:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                fh.write(chunk)
    tmp_path.replace(dest)
    return dest


def _parse_tar_bz2_corpus(archive_path: Path, label: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with tarfile.open(archive_path, "r:bz2") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name == "cmds" or name.startswith("."):
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            parsed = _parse_raw_email_bytes(extracted.read(), label)
            if parsed is not None:
                records.append(parsed)
    return records


def _parse_mbox_corpus(mbox_path: Path, label: str) -> list[dict[str, str]]:
    """Stream an mbox file in binary mode, splitting on RFC 4155 'From ' separators."""
    records: list[dict[str, str]] = []
    chunks: list[bytes] = []

    with mbox_path.open("rb") as fh:
        for line in fh:
            if line.startswith(b"From ") and chunks:
                parsed = _parse_raw_email_bytes(b"".join(chunks), label)
                if parsed is not None:
                    records.append(parsed)
                chunks = []
            else:
                if not chunks and line.startswith(b"From "):
                    continue
                chunks.append(line)

    if chunks:
        parsed = _parse_raw_email_bytes(b"".join(chunks), label)
        if parsed is not None:
            records.append(parsed)
    return records


def _build_synthetic_fallback_dataset() -> pd.DataFrame:
    """Create a small synthetic illustrative dataset ONLY if real corpora cannot be fetched."""
    samples: list[dict[str, str]] = [
        # Genuine samples
        {
            "email": "Subject: Q3 Sprint Planning Agenda\n\nHi team, please review the agenda for Thursday's 10:00 AM sprint planning call. We will finalize the backend API milestones and assign code review pairs.",
            "sender": "Engineering Lead <lead@company-workspace.com>",
            "label": "genuine",
        },
        {
            "email": "Subject: Your GitHub pull request #142 was merged\n\nAlex merged commit 8a3f19d into main. View the deployment checks and release notes in your repository dashboard.",
            "sender": "GitHub <notifications@github.com>",
            "label": "genuine",
        },
        {
            "email": "Subject: Monthly Cloud Billing Statement - October\n\nYour monthly usage statement is now ready. Total charges for October are $42.18. No action is required if autopay is enabled.",
            "sender": "Cloud Billing <billing@cloudprovider.com>",
            "label": "genuine",
        },
        {
            "email": "Subject: Lunch meeting tomorrow?\n\nHey Sam, are you still free at 12:30 PM tomorrow near the library cafe? Let me know if we should reschedule for Friday.",
            "sender": "Priya Nair <priya.nair@university.edu>",
            "label": "genuine",
        },
        {
            "email": "Subject: Weekly Project Status Report\n\nAttached are the QA coverage numbers and integration test timings from this week's build. All core unit tests passed.",
            "sender": "QA Team <qa-reports@company-workspace.com>",
            "label": "genuine",
        },
        {
            "email": "Subject: Dentist Appointment Reminder\n\nThis is a courtesy reminder for your dental checkup scheduled for Tuesday at 3:00 PM at Downtown Dental Clinic.",
            "sender": "Downtown Dental <appointments@downtowndental.org>",
            "label": "genuine",
        },
        # Spam samples
        {
            "email": "Subject: FLASH SALE 75% OFF Luxury Watches Today Only!\n\nUnbelievable clearance deals on designer watches and sunglasses! Shop now for free express shipping and bonus coupons. Unsubscribe anytime.",
            "sender": "Mega Deals <promo@discount-outlet-hub.com>",
            "label": "spam",
        },
        {
            "email": "Subject: Earn $5,000 a week working from home!\n\nJoin thousands of people making passive income online with zero experience required. Click now to claim your free starter kit and bonus offer!",
            "sender": "Remote Wealth <offers@fast-income-biz.info>",
            "label": "spam",
        },
        {
            "email": "Subject: Congratulations! You've been selected for a FREE vacation voucher\n\nAct fast! Claim your complimentary 5-day resort getaway package before midnight. Limited promotional spots available!",
            "sender": "Travel Rewards <deals@sunny-getaway-promos.biz>",
            "label": "spam",
        },
        {
            "email": "Subject: Lowest mortgage refinance rates in 10 years!\n\nCompare top lenders instantly and slash your monthly payments by up to 40%. No obligation quote in 60 seconds!",
            "sender": "Rate Watch <marketing@home-refi-offers.com>",
            "label": "spam",
        },
        {
            "email": "Subject: Exclusive B2B SEO Leads - Grow Traffic 300%\n\nWe guarantee first-page search rankings in 30 days. Reply YES for our promotional pricing packages and bulk email marketing credits.",
            "sender": "Growth Agency <sales@rankboost-marketing.net>",
            "label": "spam",
        },
        {
            "email": "Subject: Weight Loss Breakthrough - Try Risk Free Today\n\nDoctors are amazed by this natural supplement formula. Order your promotional bottle today and get 2 free!",
            "sender": "Wellness Direct <newsletter@vita-promo-store.com>",
            "label": "spam",
        },
        # Phishing samples
        {
            "email": "Subject: URGENT: Your PayPal account has been limited\n\nWe detected unauthorized login activity on your PayPal account. Verify your identity and confirm your password and card details within 24 hours at http://paypal.com.verify-account-login.xyz/webscr or your account will be permanently suspended.",
            "sender": "PayPal Security <security@paypa1-support.xyz>",
            "label": "phishing",
        },
        {
            "email": "Subject: Action Required: Microsoft 365 Password Expiring Today\n\nYour corporate Microsoft 365 password expires in 2 hours. Keep your existing password by signing in immediately at https://bit.ly/3xFakeAuth to avoid mailbox lockout.",
            "sender": "Microsoft IT Admin <it-helpdesk@micros0ft-auth.top>",
            "label": "phishing",
        },
        {
            "email": "Subject: Chase Bank Fraud Alert: Confirm Recent Wire Transfer\n\nA $2,450 wire transfer was initiated from your checking account. If you did not authorize this transaction, sign in now with your online banking PIN at http://192.168.45.12/chase/verify to cancel immediately.",
            "sender": "Chase Security <alerts@chase-verify-center.tk>",
            "label": "phishing",
        },
        {
            "email": "Subject: Apple ID Locked - Billing Information Required\n\nYour Apple ID was disabled for security reasons. Update your billing address, SSN, and payment card at https://appleid.apple.com.recover-billing.click/signin within 12 hours.",
            "sender": "Apple Support <noreply@app1e-security-alert.com>",
            "label": "phishing",
        },
        {
            "email": "Subject: DHL Parcel Delivery Suspended - Customs Fee Pending\n\nYour package #DHL-88291 cannot be delivered until a $2.99 customs fee is paid. Enter your debit card details at http://dhl-express-redelivery.ml/pay now.",
            "sender": "DHL Express <delivery@dhl-parcel-notice.ml>",
            "label": "phishing",
        },
        {
            "email": "Subject: HR Payroll Update: Re-verify Direct Deposit Credentials\n\nAll employees must re-validate their bank routing number and login credentials before Friday payroll runs. Complete verification via http://xn--pypal-4ve.com/payroll.",
            "sender": "Payroll Department <payroll@company-hr-portal.xyz>",
            "label": "phishing",
        },
    ]
    return pd.DataFrame(samples, columns=["email", "sender", "label"])


def build_unified_dataset(
    dataset_dir: Path,
    max_per_class: int = 1600,
    random_seed: int = 42,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Download/parse public corpora into dataset/emails.csv and return (df, metadata)."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = dataset_dir / "raw"
    emails_csv = dataset_dir / "emails.csv"
    metadata_path = dataset_dir / "dataset_metadata.json"

    if emails_csv.exists() and metadata_path.exists() and not force_rebuild:
        df_existing = pd.read_csv(emails_csv)
        with metadata_path.open("r", encoding="utf-8") as fh:
            meta_existing = json.load(fh)
        return df_existing, meta_existing

    rng = random.Random(random_seed)
    all_records: dict[str, list[dict[str, str]]] = {
        "genuine": [],
        "spam": [],
        "phishing": [],
    }
    source_stats: dict[str, int] = {}
    download_errors: list[str] = []

    for source_name, cfg in PUBLIC_CORPUS_SOURCES.items():
        archive_path = raw_dir / cfg["filename"]
        try:
            _download_file(cfg["url"], archive_path)
            if cfg["format"] == "tar_bz2":
                parsed = _parse_tar_bz2_corpus(archive_path, cfg["label"])
            elif cfg["format"] == "mbox":
                parsed = _parse_mbox_corpus(archive_path, cfg["label"])
            else:
                parsed = []
            source_stats[source_name] = len(parsed)
            all_records[cfg["label"]].extend(parsed)
        except Exception as exc:
            download_errors.append(f"{source_name}: {exc}")

    has_all_classes = all(len(all_records[lbl]) >= 100 for lbl in ("genuine", "spam", "phishing"))

    if has_all_classes:
        balanced_rows: list[dict[str, str]] = []
        for lbl in ("genuine", "spam", "phishing"):
            bucket = all_records[lbl]
            # Deduplicate roughly by email text before sampling
            seen: set[str] = set()
            unique_bucket: list[dict[str, str]] = []
            for item in bucket:
                key = item["email"][:400]
                if key not in seen:
                    seen.add(key)
                    unique_bucket.append(item)
            rng.shuffle(unique_bucket)
            selected = unique_bucket[:max_per_class]
            balanced_rows.extend(selected)

        rng.shuffle(balanced_rows)
        df = pd.DataFrame(balanced_rows, columns=["email", "sender", "label"])
        is_synthetic = False
        description = (
            "Unified public 3-class email corpus compiled from Apache SpamAssassin Public Corpus "
            "(easy_ham, hard_ham -> genuine; spam, spam_2 -> spam) and Jose Nazario Phishing Corpus "
            "(phishing0.mbox, phishing1.mbox, phishing2.mbox -> phishing). Only From, Subject, and message body were "
            "extracted; SpamAssassin diagnostic X-Spam headers were excluded to prevent data leakage."
        )
    else:
        df = _build_synthetic_fallback_dataset()
        is_synthetic = True
        description = (
            "SYNTHETIC ILLUSTRATIVE SAMPLE DATASET (fallback because public corpora were unreachable). "
            "Suitable only for functional testing and NOT for real-world performance claims."
        )

    df.to_csv(emails_csv, index=False, encoding="utf-8")

    metadata = {
        "is_synthetic": is_synthetic,
        "description": description,
        "total_rows": int(len(df)),
        "label_counts": {k: int(v) for k, v in df["label"].value_counts().to_dict().items()},
        "source_raw_counts": source_stats,
        "download_errors": download_errors,
        "sources": [
            "Apache SpamAssassin Public Corpus (https://spamassassin.apache.org/old/publiccorpus/)",
            "Jose Nazario Phishing Corpus CC-BY 4.0 (https://monkey.org/~jose/phishing/)",
        ],
    }
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return df, metadata


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    df_out, meta_out = build_unified_dataset(project_root / "dataset")
    print(json.dumps(meta_out, indent=2))
    print(df_out.head(3))

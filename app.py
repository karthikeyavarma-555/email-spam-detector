"""PhishGuard AI — Advanced Fake Email & Phishing Detection Dashboard.

Interactive Streamlit cybersecurity application integrating:
- 3-Class ML Text Classification (Genuine / Spam / Phishing)
- Static Phishing URL Analysis
- Sender Identity Heuristics & Optional SPF/DKIM/DMARC Inspection
- Composite 0-100 Risk Scoring Engine with Explainable Rationale
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from detector import EmailDetector, analyze_email

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
EVALUATION_JSON_PATH = REPORTS_DIR / "model_evaluation.json"
HISTORY_JSON_PATH = REPORTS_DIR / "analysis_history.json"

PAGES = [
    "Home Dashboard",
    "Email Analysis",
    "Analysis Results",
    "Model Performance",
    "About Project",
]

SAMPLE_EMAILS: dict[str, dict[str, str]] = {
    "Genuine Work Email": {
        "subject": "Re: [dev-team] Weekly build benchmarks & release checklist",
        "sender_name": "Alex Chen",
        "sender_email": "alex.chen@company-engineering.org",
        "body": (
            "Hi team,\n\n"
            "Thanks for reviewing the pull request yesterday. All integration tests passed "
            "and the staging build benchmarks look solid. Let's review the release checklist "
            "during tomorrow's 10:00 AM sync.\n\n"
            "Best regards,\nAlex"
        ),
    },
    "Promotional Spam": {
        "subject": "FLASH SALE: 80% OFF Designer Watches + FREE Bonus Gift Today!",
        "sender_name": "Mega Clearance Deals",
        "sender_email": "offers@mega-clearance-hub.com",
        "body": (
            "UNBELIEVABLE ONE-DAY CLEARANCE!\n\n"
            "Save up to 80% on luxury watches, sunglasses, and health supplements. "
            "Order within the next 3 hours to get free express shipping and a complimentary gift! "
            "Shop now at https://www.mega-clearance-hub.com/deals?promo=save80\n\n"
            "Click unsubscribe at the bottom if you no longer wish to receive promotional offers."
        ),
    },
    "Credential Phishing": {
        "subject": "URGENT: Your PayPal account has been limited - Action Required",
        "sender_name": "PayPal Security Center",
        "sender_email": "security-alerts@paypa1-verify.xyz",
        "body": (
            "Dear Customer,\n\n"
            "We detected unauthorized sign-in attempts on your PayPal account. Your access has been "
            "temporarily suspended for your protection.\n\n"
            "You must verify your password, card number, and billing details within 24 hours at:\n"
            "http://paypal.com.account-verify-login.xyz/webscr/signin\n"
            "or via our backup link https://bit.ly/3xVerifyNow\n\n"
            "Failure to confirm your identity will result in permanent account closure."
        ),
    },
}

SHIELD_LOGO_SVG = """
<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
  <svg width="42" height="42" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M32 4L8 14V30C8 45.4 18.2 58.6 32 62C45.8 58.6 56 45.4 56 30V14L32 4Z"
          fill="#0EA5E9" fill-opacity="0.16" stroke="#38BDF8" stroke-width="3"/>
    <path d="M23 32L29.5 38.5L42 25" stroke="#10B981" stroke-width="4"
          stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <div>
    <div style="font-size:1.35rem;font-weight:700;letter-spacing:0.3px;color:#F8FAFC;">PhishGuard AI</div>
    <div style="font-size:0.78rem;color:#94A3B8;">Email Threat Intelligence Suite</div>
  </div>
</div>
"""


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .kpi-card {
            background: linear-gradient(145deg, #111827, #0F172A);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        }
        .kpi-title {
            font-size: 0.82rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.1;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.35rem;
        }
        .section-card {
            background: #111827;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .badge {
            display: inline-block;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
            letter-spacing: 0.03em;
        }
        .badge-genuine {
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .badge-spam {
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .badge-phishing {
            background: rgba(239, 68, 68, 0.18);
            color: #F87171;
            border: 1px solid rgba(239, 68, 68, 0.5);
        }
        .badge-low {
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .badge-medium {
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .badge-high {
            background: rgba(239, 68, 68, 0.18);
            color: #F87171;
            border: 1px solid rgba(239, 68, 68, 0.5);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_detector() -> EmailDetector:
    return EmailDetector(MODELS_DIR)


def load_evaluation_report() -> dict[str, Any] | None:
    if not EVALUATION_JSON_PATH.exists():
        return None
    with EVALUATION_JSON_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_persisted_history() -> list[dict[str, Any]]:
    if not HISTORY_JSON_PATH.exists():
        return []
    try:
        with HISTORY_JSON_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_persisted_history(history: list[dict[str, Any]]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_JSON_PATH.open("w", encoding="utf-8") as fh:
        json.dump(history[:100], fh, indent=2)


def _init_session_state() -> None:
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home Dashboard"
    if "analysis_history" not in st.session_state:
        st.session_state["analysis_history"] = _load_persisted_history()
    if "latest_result" not in st.session_state:
        hist = st.session_state["analysis_history"]
        st.session_state["latest_result"] = hist[0] if hist else None
    for field, default in (
        ("input_subject", ""),
        ("input_body", ""),
        ("input_sender_email", ""),
        ("input_sender_name", ""),
        ("input_raw_headers", ""),
        ("input_dns_lookup", False),
    ):
        if field not in st.session_state:
            st.session_state[field] = default


def _category_badge_html(label: str) -> str:
    cls_map = {
        "genuine": ("Genuine", "badge-genuine"),
        "spam": ("Spam", "badge-spam"),
        "phishing": ("Phishing", "badge-phishing"),
    }
    text, css_cls = cls_map.get(label.lower(), (label.title(), "badge-medium"))
    return f'<span class="badge {css_cls}">{text}</span>'


def _risk_badge_html(risk_level: str) -> str:
    if risk_level == "Low Risk":
        css_cls = "badge-low"
    elif risk_level == "Medium Risk":
        css_cls = "badge-medium"
    else:
        css_cls = "badge-high"
    return f'<span class="badge {css_cls}">{risk_level}</span>'


def _build_risk_gauge(score: int, risk_level: str) -> go.Figure:
    if score <= 30:
        bar_color = "#10B981"
    elif score <= 60:
        bar_color = "#F59E0B"
    else:
        bar_color = "#EF4444"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 34, "color": "#F8FAFC"}},
            title={"text": f"Composite Risk Index ({risk_level})", "font": {"size": 15, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#0F172A",
                "borderwidth": 1,
                "bordercolor": "#1E293B",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.15)"},
                    {"range": [30, 60], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [60, 100], "color": "rgba(239, 68, 68, 0.15)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F8FAFC"},
    )
    return fig


def _render_home_page() -> None:
    st.markdown(SHIELD_LOGO_SVG, unsafe_allow_html=True)
    st.title("Cybersecurity Email Threat Operations Dashboard")
    st.markdown(
        "PhishGuard AI analyzes email text, sender identity signals, and embedded URLs using "
        "TF-IDF + Supervised Machine Learning alongside static cybersecurity heuristics to classify "
        "messages into **Genuine**, **Spam**, or **Phishing**."
    )

    history: list[dict[str, Any]] = st.session_state["analysis_history"]
    total_count = len(history)
    genuine_count = sum(1 for item in history if item["ml_prediction"]["predicted_label"] == "genuine")
    spam_count = sum(1 for item in history if item["ml_prediction"]["predicted_label"] == "spam")
    phishing_count = sum(1 for item in history if item["ml_prediction"]["predicted_label"] == "phishing")

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Emails Analyzed", total_count, "Session & persisted scans", "#38BDF8"),
        (c2, "Genuine Emails", genuine_count, "Legitimate communications", "#34D399"),
        (c3, "Spam Detected", spam_count, "Promotional / bulk mail", "#FBBF24"),
        (c4, "Phishing Detected", phishing_count, "Credential & fraud threats", "#F87171"),
    ]
    for col, title, val, sub, color in cards:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">{title}</div>
                  <div class="kpi-value" style="color:{color};">{val}</div>
                  <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Quick Actions")
    qa1, qa2, qa3 = st.columns([1.2, 1.2, 2.6])
    with qa1:
        if st.button("Analyze New Email", type="primary", width="stretch"):
            st.session_state["nav_page"] = "Email Analysis"
            st.rerun()
    with qa2:
        if st.button("View Model Performance", width="stretch"):
            st.session_state["nav_page"] = "Model Performance"
            st.rerun()

    st.markdown("### Recent Analysis History")
    if not history:
        st.info("No emails have been analyzed yet. Navigate to **Email Analysis** to scan your first message.")
        return

    rows = []
    for idx, item in enumerate(history[:25]):
        ts = item.get("analyzed_at_utc", "")[:19].replace("T", " ")
        pred = item["ml_prediction"]["predicted_label"].title()
        risk = item["risk_assessment"]["risk_score"]
        tier = item["risk_assessment"]["risk_level"]
        rows.append(
            {
                "#": idx + 1,
                "Timestamp (UTC)": ts,
                "Subject": (item.get("subject") or "(No Subject)")[:55],
                "Sender": item.get("sender_email") or "(Not Provided)",
                "Category": pred,
                "Risk Score": f"{risk}/100 ({tier})",
                "URLs Flagged": len(item["url_analysis"]["suspicious_urls"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    col_sel, col_btn1, col_btn2 = st.columns([2.2, 1.1, 1.0])
    with col_sel:
        selected_idx = st.selectbox(
            "Inspect a previous analysis",
            options=list(range(min(25, len(history)))),
            format_func=lambda i: f"#{i + 1}: {(history[i].get('subject') or '(No Subject)')[:45]} — {history[i]['ml_prediction']['predicted_label'].title()}",
        )
    with col_btn1:
        st.write("")
        st.write("")
        if st.button("Open Selected Result", width="stretch"):
            st.session_state["latest_result"] = history[selected_idx]
            st.session_state["nav_page"] = "Analysis Results"
            st.rerun()
    with col_btn2:
        st.write("")
        st.write("")
        if st.button("Clear History", width="stretch"):
            st.session_state["analysis_history"] = []
            st.session_state["latest_result"] = None
            _save_persisted_history([])
            st.rerun()


def _apply_sample(sample_key: str) -> None:
    sample = SAMPLE_EMAILS[sample_key]
    st.session_state["input_subject"] = sample["subject"]
    st.session_state["input_body"] = sample["body"]
    st.session_state["input_sender_email"] = sample["sender_email"]
    st.session_state["input_sender_name"] = sample["sender_name"]


def _clear_inputs() -> None:
    st.session_state["input_subject"] = ""
    st.session_state["input_body"] = ""
    st.session_state["input_sender_email"] = ""
    st.session_state["input_sender_name"] = ""
    st.session_state["input_raw_headers"] = ""
    st.session_state["input_dns_lookup"] = False


def _render_analysis_page() -> None:
    st.title("Email Threat Analysis")
    st.caption(
        "Submit an email's metadata and body below. All URLs are inspected statically via regular "
        "expressions and URL parsing and are never visited or opened."
    )

    st.markdown("**Load Sample Email Preset (populates form inputs only — inference runs live):**")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("Load Genuine Sample", width="stretch"):
            _apply_sample("Genuine Work Email")
            st.rerun()
    with p2:
        if st.button("Load Spam Sample", width="stretch"):
            _apply_sample("Promotional Spam")
            st.rerun()
    with p3:
        if st.button("Load Phishing Sample", width="stretch"):
            _apply_sample("Credential Phishing")
            st.rerun()

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.text_input(
            "Sender Display Name",
            key="input_sender_name",
            placeholder="e.g. PayPal Security Center",
        )
    with col_right:
        st.text_input(
            "Sender Email Address",
            key="input_sender_email",
            placeholder="e.g. security@example.com",
        )

    st.text_input(
        "Email Subject",
        key="input_subject",
        placeholder="Enter the email subject line...",
    )
    st.text_area(
        "Email Body Content",
        key="input_body",
        height=240,
        placeholder="Paste the email body text (including any URLs) here...",
    )

    with st.expander("Optional: Raw Email Headers & DNS Check (SPF / DKIM / DMARC)"):
        st.text_area(
            "Raw Email Headers (optional)",
            key="input_raw_headers",
            height=130,
            placeholder="Paste Authentication-Results, Received-SPF, or DKIM-Signature headers if available...",
        )
        st.checkbox(
            "Run read-only DNS TXT lookup for sender domain SPF & DMARC policies",
            key="input_dns_lookup",
        )

    btn_analyze, btn_clear, _ = st.columns([1.3, 1.0, 2.7])
    with btn_analyze:
        run_clicked = st.button("Analyze Email", type="primary", width="stretch")
    with btn_clear:
        if st.button("Clear / Reset", width="stretch"):
            _clear_inputs()
            st.rerun()

    if run_clicked:
        try:
            detector = load_detector()
            result = analyze_email(
                subject=st.session_state["input_subject"],
                body=st.session_state["input_body"],
                sender_email=st.session_state["input_sender_email"],
                display_name=st.session_state["input_sender_name"],
                raw_headers=st.session_state["input_raw_headers"],
                perform_dns_lookup=bool(st.session_state["input_dns_lookup"]),
                detector=detector,
            )
            payload = result.to_dict()
            st.session_state["latest_result"] = payload
            history = st.session_state["analysis_history"]
            history.insert(0, payload)
            st.session_state["analysis_history"] = history[:100]
            _save_persisted_history(st.session_state["analysis_history"])
            st.session_state["nav_page"] = "Analysis Results"
            st.rerun()
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Analysis failed due to an unexpected error: {exc}")


def _render_results_page() -> None:
    st.title("Email Threat Analysis Results")
    result: dict[str, Any] | None = st.session_state.get("latest_result")

    if not result:
        st.info("No analysis result selected yet. Analyze an email on the **Email Analysis** page first.")
        if st.button("Go to Email Analysis", type="primary"):
            st.session_state["nav_page"] = "Email Analysis"
            st.rerun()
        return

    for warn in result.get("input_warnings", []):
        st.warning(warn)

    ml = result["ml_prediction"]
    risk = result["risk_assessment"]
    url_rep = result["url_analysis"]
    sender_rep = result["sender_verification"]
    heur = sender_rep["heuristics"]
    auth = sender_rep["authentication"]

    # Top verdict row
    top_left, top_right = st.columns([1.15, 1.0])
    with top_left:
        st.markdown(
            f"""
            <div class="section-card">
              <div class="kpi-title">Predicted Category</div>
              <div style="margin:0.4rem 0 0.7rem 0;">{_category_badge_html(ml['predicted_label'])} &nbsp; {_risk_badge_html(risk['risk_level'])}</div>
              <div style="color:#CBD5E1;font-size:0.93rem;">
                <b>Subject:</b> {result.get('subject') or '<i>(Empty)</i>'}<br/>
                <b>Sender:</b> {result.get('display_name') or ''} &lt;{result.get('sender_email') or 'Not Provided'}&gt;<br/>
                <b>Active Classifier:</b> {ml['model_name']}<br/>
                <b>Analyzed (UTC):</b> {result.get('analyzed_at_utc', '')[:19].replace('T', ' ')}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Model confidence bar chart
        conf_df = pd.DataFrame(
            [
                {"Category": "Genuine", "Confidence": ml["confidence_scores"].get("genuine", 0.0) * 100},
                {"Category": "Spam", "Confidence": ml["confidence_scores"].get("spam", 0.0) * 100},
                {"Category": "Phishing", "Confidence": ml["confidence_scores"].get("phishing", 0.0) * 100},
            ]
        )
        fig_conf = px.bar(
            conf_df,
            x="Confidence",
            y="Category",
            orientation="h",
            text=conf_df["Confidence"].map(lambda v: f"{v:.1f}%"),
            color="Category",
            color_discrete_map={"Genuine": "#10B981", "Spam": "#F59E0B", "Phishing": "#EF4444"},
            title="Model Class Confidence Scores (%)",
        )
        fig_conf.update_layout(
            xaxis=dict(range=[0, 108], title="Confidence (%)"),
            yaxis=dict(title=""),
            showlegend=False,
            height=220,
            margin=dict(l=10, r=15, t=40, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        fig_conf.update_traces(textposition="outside")
        st.plotly_chart(fig_conf, width="stretch")

    with top_right:
        st.plotly_chart(_build_risk_gauge(risk["risk_score"], risk["risk_level"]), width="stretch")
        st.info(risk["calibration_disclaimer"])

        # Score breakdown table
        bd_rows = [{"Component": k, "Points": v} for k, v in risk["score_breakdown"].items()]
        st.markdown("**Risk Score Component Breakdown**")
        st.dataframe(pd.DataFrame(bd_rows), width="stretch", hide_index=True)

    # Reasons & Recommendations
    r_col, a_col = st.columns(2)
    with r_col:
        st.markdown("### Reasons for Classification & Risk Score")
        for reason in risk["reasons"]:
            st.markdown(f"- {reason}")
        if ml.get("top_contributing_terms"):
            st.caption("Key ML lexical tokens: `" + "`, `".join(ml["top_contributing_terms"]) + "`")

    with a_col:
        st.markdown("### Recommended Security Actions")
        for action in risk["recommended_actions"]:
            st.markdown(f"- {action}")

    st.divider()

    # URL Inspection Section
    st.markdown("### Suspicious URL Detection Results")
    st.caption(url_rep["summary"] + " (Links are analyzed statically and never opened.)")
    if url_rep["all_findings"]:
        for finding in url_rep["all_findings"]:
            status_tag = f"FLAGGED ({finding['severity']} Risk)" if finding["is_suspicious"] else "No Heuristic Flags"
            with st.expander(f"{status_tag} — `{finding['raw_url']}`", expanded=finding["is_suspicious"]):
                st.markdown(f"- **Extracted Domain:** `{finding['domain'] or 'Unparseable'}`")
                st.markdown(f"- **URL Risk Contribution:** `{finding['risk_points']} / 100`")
                if finding["reasons"]:
                    st.markdown("**Flagging Reasons:**")
                    for r in finding["reasons"]:
                        st.markdown(f"  - {r}")
                else:
                    st.markdown("No suspicious structural indicators were detected in this URL.")
    else:
        st.success("No URLs were found in the email content.")

    st.divider()

    # Sender Verification Section (strictly separating heuristics vs authentication)
    st.markdown("### Sender Verification Results")
    s_left, s_right = st.columns(2)
    with s_left:
        st.markdown("#### 1. Heuristic Identity & Domain Checks")
        st.markdown(f"- **Valid Email Syntax:** `{heur['is_valid_format']}`")
        st.markdown(f"- **Extracted Domain:** `{heur['sender_domain'] or 'N/A'}`")
        st.markdown(f"- **Registrable Domain:** `{heur['registrable_domain'] or 'N/A'}`")
        st.markdown(f"- **Trusted Domain List Match:** `{heur['is_trusted_domain']}`")
        st.markdown(f"- **Display Name Mismatch:** `{heur['display_name_mismatch']}`")
        st.markdown(f"- **Sender Heuristic Risk Score:** `{heur['heuristic_risk_points']} / 100`")
        if heur["warnings"]:
            st.warning("**Heuristic Warnings:**\n" + "\n".join(f"- {w}" for w in heur["warnings"]))
        if heur["notes"]:
            for note in heur["notes"]:
                st.caption(note)

    with s_right:
        st.markdown("#### 2. Email Authentication (SPF / DKIM / DMARC)")
        st.markdown(f"- **SPF Status:** {auth['spf_status']}")
        st.markdown(f"- **DKIM Status:** {auth['dkim_status']}")
        st.markdown(f"- **DMARC Status:** {auth['dmarc_status']}")
        if auth.get("dns_spf_record"):
            st.code(f"DNS SPF: {auth['dns_spf_record']}", language="text")
        if auth.get("dns_dmarc_record"):
            st.code(f"DNS DMARC: {auth['dns_dmarc_record']}", language="text")
        if auth.get("header_evidence"):
            for ev in auth["header_evidence"]:
                st.markdown(f"- {ev}")
        st.info(auth["explanation"])


def _render_model_performance_page() -> None:
    st.title("Model Performance & Evaluation Metrics")
    report = load_evaluation_report()
    if not report:
        st.error("Evaluation report (`reports/model_evaluation.json`) not found. Run `python train.py` first.")
        return

    ds = report["dataset"]
    selected = report["selected_model"]
    models = report["models"]

    if ds["is_synthetic"]:
        st.warning(
            "Model was trained on the **synthetic fallback dataset** (demo only). "
            "Metrics below must not be cited as real-world detection accuracy."
        )
    else:
        st.success(
            f"**Selected Production Model:** `{selected}` | "
            f"**Dataset:** Real Public Corpora (SpamAssassin + Nazario) — "
            f"{ds['processed_rows']} deduplicated emails ({ds['train_rows']} train / {ds['test_rows']} held-out test)."
        )

    sel_test = models[selected]["test_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    for col, title, val in (
        (m1, "Test Accuracy", f"{sel_test['accuracy'] * 100:.2f}%"),
        (m2, "Macro Precision", f"{sel_test['precision_macro'] * 100:.2f}%"),
        (m3, "Macro Recall", f"{sel_test['recall_macro'] * 100:.2f}%"),
        (m4, "Macro F1-Score", f"{sel_test['f1_macro'] * 100:.2f}%"),
    ):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">{title}</div>
                  <div class="kpi-value" style="color:#38BDF8;">{val}</div>
                  <div class="kpi-sub">{selected} (Held-out Test)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Logistic Regression vs Multinomial Naive Bayes Comparison")
    comp_rows = []
    chart_rows = []
    for name, info in models.items():
        cv = info["validation_cv"]
        te = info["test_metrics"]
        comp_rows.append(
            {
                "Model": name + (" (Selected)" if name == selected else ""),
                "CV Accuracy": round(cv["accuracy"], 4),
                "CV Macro F1": round(cv["f1_macro"], 4),
                "Test Accuracy": round(te["accuracy"], 4),
                "Test Precision (Macro)": round(te["precision_macro"], 4),
                "Test Recall (Macro)": round(te["recall_macro"], 4),
                "Test F1 (Macro)": round(te["f1_macro"], 4),
            }
        )
        for metric_lbl, metric_val in (
            ("Accuracy", te["accuracy"]),
            ("Precision (Macro)", te["precision_macro"]),
            ("Recall (Macro)", te["recall_macro"]),
            ("F1-Score (Macro)", te["f1_macro"]),
        ):
            chart_rows.append({"Model": name, "Metric": metric_lbl, "Score": metric_val * 100})

    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    fig_cmp = px.bar(
        pd.DataFrame(chart_rows),
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2f",
        title="Held-Out Test Set Model Comparison (%)",
        color_discrete_map={"Logistic Regression": "#0EA5E9", "Multinomial Naive Bayes": "#10B981"},
    )
    fig_cmp.update_layout(
        yaxis=dict(range=[0, 105], title="Score (%)"),
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
    )
    st.plotly_chart(fig_cmp, width="stretch")

    cm_col, pc_col = st.columns([1.05, 1.0])
    with cm_col:
        inspect_model = st.selectbox(
            "Confusion Matrix Model",
            options=list(models.keys()),
            index=list(models.keys()).index(selected),
        )
        m_test = models[inspect_model]["test_metrics"]
        cm_z = m_test["confusion_matrix"]
        labels = [lbl.title() for lbl in m_test["labels"]]
        fig_cm = px.imshow(
            cm_z,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            title=f"Confusion Matrix — {inspect_model}",
        )
        fig_cm.update_layout(
            height=360,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with pc_col:
        st.markdown(f"### Per-Class Metrics ({inspect_model})")
        pc_rows = []
        for lbl, vals in m_test["per_class"].items():
            pc_rows.append(
                {
                    "Class": lbl.title(),
                    "Precision": f"{vals['precision']:.4f}",
                    "Recall": f"{vals['recall']:.4f}",
                    "F1-Score": f"{vals['f1_score']:.4f}",
                    "Test Support": vals["support"],
                }
            )
        st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)

        st.markdown("### Dataset Class Balance (Processed)")
        dist_df = pd.DataFrame(
            [{"Class": k.title(), "Count": v} for k, v in ds["processed_label_counts"].items()]
        )
        fig_dist = px.pie(
            dist_df,
            names="Class",
            values="Count",
            hole=0.45,
            color="Class",
            color_discrete_map={"Genuine": "#10B981", "Spam": "#F59E0B", "Phishing": "#EF4444"},
        )
        fig_dist.update_layout(
            height=250,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_dist, width="stretch")


def _render_about_page() -> None:
    st.title("About the Project")
    st.markdown(
        """
        ### 1. Project Objective
        The **Fake Email and Phishing Detection System (PhishGuard AI)** is an end-to-end academic
        machine learning and cybersecurity application designed to triage emails into three categories:
        **Genuine**, **Spam**, and **Phishing**, while providing transparent URL, sender, and composite
        risk explanations.

        ### 2. Technologies Used
        - **Python 3.12**, **Pandas**, **NumPy** — Corpus ingestion, text normalization, and feature prep
        - **Scikit-learn** — `TfidfVectorizer` (unigrams + bigrams), `LogisticRegression`, `MultinomialNB`, Stratified K-Fold CV
        - **Joblib** — Model & vectorizer persistence (`models/email_model.pkl`, `models/vectorizer.pkl`)
        - **Regex & `urllib.parse`** — Safe static URL extraction and structural phishing detection
        - **Optional `dnspython`** — Read-only DNS TXT inspection for SPF and DMARC policy records
        - **Streamlit & Plotly** — Interactive SOC-inspired web dashboard

        ### 3. System Architecture
        ```
        Email Input (Subject, Body, Sender, Optional Headers)
           ├──▶ utils/preprocessing.py  ──▶ TF-IDF + Selected ML Classifier (detector.py)
           ├──▶ url_analyzer.py         ──▶ Static URL Threat Checks (Shorteners, IP, Punycode, Spoofing)
           ├──▶ sender_verification.py  ──▶ Sender Heuristics  |  Separate SPF/DKIM/DMARC Check
           └──▶ risk_engine.py          ──▶ Composite 0–100 Risk Index + Explainable Reasons & Actions
        ```

        ### 4. Machine Learning Workflow (Leakage-Free)
        1. **Public Dataset Unification:** Combines Apache SpamAssassin Public Corpus (`genuine`, `spam`) and Jose Nazario Phishing Corpus (`phishing`), extracting only `From`, `Subject`, and message body (excluding `X-Spam-*` diagnostic headers).
        2. **Preprocessing & Deduplication:** Strips HTML safely, surfaces hidden `<a href>` links, normalizes URLs/numbers/currencies, and removes normalized duplicates before splitting.
        3. **Train / Test Split:** Stratified 80/20 split performed prior to any TF-IDF fitting.
        4. **Model Selection:** Compares `LogisticRegression` and `MultinomialNB` via 5-fold Stratified CV pipelines on the training split and selects the winner by validation macro F1-score.

        ### 5. Key Limitations
        - **Historical Corpus Drift:** Public benchmark corpora (SpamAssassin and Nazario) contain older email styles; modern spear-phishing or LLM-crafted BEC attacks can differ in phrasing.
        - **Authentication Constraints:** Without raw SMTP headers and the receiving mail server's `Authentication-Results`, cryptographic SPF/DKIM/DMARC pass/fail cannot be verified from pasted text alone.
        - **Composite Risk Score:** The 0–100 Risk Score is an interpretable heuristic index for analyst prioritization, not a calibrated statistical probability of fraud.
        - **Static URL Inspection:** Links are never clicked or fetched, so multi-hop redirects behind URL shorteners cannot be dereferenced offline.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="PhishGuard AI | Fake Email & Phishing Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()

    with st.sidebar:
        st.markdown(SHIELD_LOGO_SVG, unsafe_allow_html=True)
        st.divider()
        current_index = PAGES.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in PAGES else 0
        chosen_page = st.radio(
            "Navigation",
            options=PAGES,
            index=current_index,
            label_visibility="collapsed",
        )
        if chosen_page != st.session_state["nav_page"]:
            st.session_state["nav_page"] = chosen_page
            st.rerun()

        st.divider()
        eval_report = load_evaluation_report()
        if eval_report:
            sel = eval_report["selected_model"]
            acc = eval_report["models"][sel]["test_metrics"]["accuracy"] * 100
            st.caption(f"**Active Model:** {sel}\n\n**Held-Out Accuracy:** {acc:.2f}%")
        st.caption("Static URL inspection only — suspicious links are never opened.")

    page = st.session_state["nav_page"]
    if page == "Home Dashboard":
        _render_home_page()
    elif page == "Email Analysis":
        _render_analysis_page()
    elif page == "Analysis Results":
        _render_results_page()
    elif page == "Model Performance":
        _render_model_performance_page()
    elif page == "About Project":
        _render_about_page()


if __name__ == "__main__":
    main()

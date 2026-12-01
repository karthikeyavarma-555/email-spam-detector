"""Unified email classification and threat analysis orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from risk_engine import RiskAssessment, compute_risk_assessment
from sender_verification import SenderVerificationReport, verify_sender
from url_analyzer import URLAnalysisReport, analyze_urls_in_text
from utils.preprocessing import VALID_LABELS, clean_email_text, combine_email_fields

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


@dataclass
class MLPrediction:
    """Machine learning classification result for a single email."""

    predicted_label: str
    confidence_scores: dict[str, float]
    model_name: str
    top_contributing_terms: list[str]
    cleaned_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompleteEmailAnalysis:
    """Complete end-to-end threat analysis payload."""

    analyzed_at_utc: str
    subject: str
    sender_email: str
    display_name: str
    ml_prediction: MLPrediction
    url_analysis: URLAnalysisReport
    sender_verification: SenderVerificationReport
    risk_assessment: RiskAssessment
    input_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyzed_at_utc": self.analyzed_at_utc,
            "subject": self.subject,
            "sender_email": self.sender_email,
            "display_name": self.display_name,
            "ml_prediction": self.ml_prediction.to_dict(),
            "url_analysis": self.url_analysis.to_dict(),
            "sender_verification": self.sender_verification.to_dict(),
            "risk_assessment": self.risk_assessment.to_dict(),
            "input_warnings": self.input_warnings,
        }


class EmailDetector:
    """Loads serialized TF-IDF vectorizer and classifier for inference."""

    def __init__(self, models_dir: Path | str = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        model_path = self.models_dir / "email_model.pkl"
        vectorizer_path = self.models_dir / "vectorizer.pkl"
        meta_path = self.models_dir / "model_metadata.json"

        if not model_path.exists() or not vectorizer_path.exists():
            raise FileNotFoundError(
                f"Trained model artifacts not found in '{self.models_dir}'. "
                "Please run 'python train.py' first."
            )

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.model_name = type(self.model).__name__
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
                self.model_name = meta.get("selected_model", self.model_name)

        self.classes: list[str] = [str(c) for c in getattr(self.model, "classes_", VALID_LABELS)]
        self._feature_names: np.ndarray | None = None

    def _get_feature_names(self) -> np.ndarray:
        if self._feature_names is None:
            self._feature_names = self.vectorizer.get_feature_names_out()
        return self._feature_names

    def _extract_top_terms(self, x_vec: Any, predicted_label: str, top_k: int = 8) -> list[str]:
        """Identify the highest-impact TF-IDF terms supporting the predicted class."""
        if x_vec.nnz == 0:
            return []
        try:
            class_idx = self.classes.index(predicted_label)
            feature_names = self._get_feature_names()
            row = x_vec.toarray().ravel()
            nonzero_idx = np.where(row > 0)[0]
            if len(nonzero_idx) == 0:
                return []

            if hasattr(self.model, "coef_"):
                weights = self.model.coef_[class_idx]
                contributions = row[nonzero_idx] * weights[nonzero_idx]
            elif hasattr(self.model, "feature_log_prob_"):
                class_lp = self.model.feature_log_prob_[class_idx]
                other_mask = [i for i in range(len(self.classes)) if i != class_idx]
                other_lp = np.mean(self.model.feature_log_prob_[other_mask], axis=0)
                contributions = row[nonzero_idx] * (class_lp[nonzero_idx] - other_lp[nonzero_idx])
            else:
                contributions = row[nonzero_idx]

            ranked_order = np.argsort(contributions)[::-1]
            top_terms: list[str] = []
            for pos in ranked_order:
                if contributions[pos] <= 0 and top_terms:
                    break
                term = str(feature_names[nonzero_idx[pos]])
                if not term.endswith("_token"):
                    top_terms.append(term)
                if len(top_terms) >= top_k:
                    break
            return top_terms
        except Exception:
            return []

    def predict(
        self,
        subject: str = "",
        body: str = "",
        sender_email: str = "",
        display_name: str = "",
    ) -> MLPrediction:
        """Classify an email into genuine, spam, or phishing with class probabilities."""
        combined = combine_email_fields(
            subject=subject,
            body=body,
            sender_email=sender_email,
            display_name=display_name,
        )
        cleaned = clean_email_text(combined)

        if not cleaned:
            uniform = round(1.0 / len(VALID_LABELS), 4)
            return MLPrediction(
                predicted_label="genuine",
                confidence_scores={lbl: uniform for lbl in VALID_LABELS},
                model_name=self.model_name,
                top_contributing_terms=[],
                cleaned_text="",
            )

        x_vec = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(x_vec)[0]
        confidence = {lbl: float(prob) for lbl, prob in zip(self.classes, probs)}
        # Ensure all 3 canonical keys exist
        for lbl in VALID_LABELS:
            confidence.setdefault(lbl, 0.0)

        predicted_label = max(confidence.keys(), key=lambda lbl: confidence[lbl])
        top_terms = self._extract_top_terms(x_vec, predicted_label)

        return MLPrediction(
            predicted_label=predicted_label,
            confidence_scores=confidence,
            model_name=self.model_name,
            top_contributing_terms=top_terms,
            cleaned_text=cleaned,
        )


def analyze_email(
    subject: str = "",
    body: str = "",
    sender_email: str = "",
    display_name: str = "",
    raw_headers: str = "",
    perform_dns_lookup: bool = False,
    detector: EmailDetector | None = None,
) -> CompleteEmailAnalysis:
    """Run full ML, URL, sender, and composite risk analysis on an email."""
    subj = (subject or "").strip()
    content = (body or "").strip()
    sender = (sender_email or "").strip()
    disp = (display_name or "").strip()

    input_warnings: list[str] = []
    if not subj and not content:
        input_warnings.append("No email subject or body text was supplied.")
    if not sender:
        input_warnings.append("No sender email address was supplied.")

    active_detector = detector or EmailDetector()
    ml_pred = active_detector.predict(
        subject=subj,
        body=content,
        sender_email=sender,
        display_name=disp,
    )

    url_report = analyze_urls_in_text(f"{subj}\n{content}")
    sender_report = verify_sender(
        sender_email=sender,
        display_name=disp,
        raw_headers=raw_headers,
        perform_dns_lookup=perform_dns_lookup,
    )
    if sender and not sender_report.heuristics.is_valid_format:
        input_warnings.append(f"Sender email '{sender}' failed syntax validation.")

    risk_assessment = compute_risk_assessment(
        predicted_label=ml_pred.predicted_label,
        confidence_scores=ml_pred.confidence_scores,
        url_report=url_report,
        sender_report=sender_report,
        subject=subj,
        body=content,
        top_ml_terms=ml_pred.top_contributing_terms,
    )

    return CompleteEmailAnalysis(
        analyzed_at_utc=datetime.now(timezone.utc).isoformat(),
        subject=subj,
        sender_email=sender,
        display_name=disp,
        ml_prediction=ml_pred,
        url_analysis=url_report,
        sender_verification=sender_report,
        risk_assessment=risk_assessment,
        input_warnings=input_warnings,
    )

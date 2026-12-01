"""Training, model comparison, validation selection, and evaluation pipeline.

Workflow (leakage-free):
1. Load unified dataset (dataset/emails.csv), building from public corpora if missing.
2. Clean, normalize, and deduplicate email text via utils.preprocessing -> dataset/processed_emails.csv.
3. Perform stratified 80/20 train/test split BEFORE any TF-IDF fitting.
4. Evaluate Logistic Regression and Multinomial Naive Bayes via 5-fold Stratified CV
   on the training split using sklearn Pipelines (TF-IDF fit inside each fold).
5. Select the winning model strictly from validation (CV) macro F1-score.
6. Fit both models on the full 80% training split and evaluate on the untouched 20% test set.
7. Serialize the selected classifier (models/email_model.pkl) and fitted TF-IDF vectorizer
   (models/vectorizer.pkl) with Joblib, and write real evaluation reports to reports/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from utils.dataset_builder import build_unified_dataset
from utils.preprocessing import VALID_LABELS, preprocess_dataframe

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=25000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


def _build_candidate_pipelines() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", _build_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1500,
                        C=2.0,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", _build_vectorizer()),
                ("clf", MultinomialNB(alpha=0.25)),
            ]
        ),
    }


def _evaluate_cv(pipeline: Pipeline, x_train: pd.Series, y_train: pd.Series, n_splits: int = 5) -> dict[str, float]:
    min_class_count = int(y_train.value_counts().min())
    effective_splits = max(2, min(n_splits, min_class_count))
    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
    }
    scores = cross_validate(pipeline, x_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    return {
        "cv_folds": int(effective_splits),
        "accuracy": float(np.mean(scores["test_accuracy"])),
        "accuracy_std": float(np.std(scores["test_accuracy"])),
        "precision_macro": float(np.mean(scores["test_precision_macro"])),
        "recall_macro": float(np.mean(scores["test_recall_macro"])),
        "f1_macro": float(np.mean(scores["test_f1_macro"])),
        "f1_macro_std": float(np.std(scores["test_f1_macro"])),
        "f1_weighted": float(np.mean(scores["test_f1_weighted"])),
    }


def _evaluate_test(
    pipeline: Pipeline,
    x_test: pd.Series,
    y_test: pd.Series,
    labels: list[str],
) -> dict[str, Any]:
    y_pred = pipeline.predict(x_test)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "per_class": {
            lbl: {
                "precision": float(report[lbl]["precision"]),
                "recall": float(report[lbl]["recall"]),
                "f1_score": float(report[lbl]["f1-score"]),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
            if lbl in report
        },
    }


def _write_markdown_report(eval_summary: dict[str, Any], output_path: Path) -> None:
    ds = eval_summary["dataset"]
    sel = eval_summary["selected_model"]
    models = eval_summary["models"]

    lines = [
        "# Model Evaluation Report — Fake Email & Phishing Detection System",
        "",
        f"- **Generated (UTC):** {eval_summary['trained_at_utc']}",
        f"- **Selected Production Model:** `{sel}` (chosen via highest 5-fold Stratified CV macro F1-score)",
        f"- **Dataset Type:** {'Synthetic fallback (demo only)' if ds['is_synthetic'] else 'Real Public Corpora (SpamAssassin + Nazario)'}",
        f"- **Processed Dataset Rows:** {ds['processed_rows']} (Train: {ds['train_rows']}, Held-out Test: {ds['test_rows']})",
        f"- **Class Distribution (Processed):** {ds['processed_label_counts']}",
        "",
        "## 1. Validation Comparison (Stratified K-Fold CV on Training Split Only)",
        "",
        "| Model | CV Accuracy | CV Precision (Macro) | CV Recall (Macro) | CV F1 (Macro) | CV F1 (Weighted) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, info in models.items():
        cv = info["validation_cv"]
        lines.append(
            f"| {name} | {cv['accuracy']:.4f} ± {cv['accuracy_std']:.4f} | "
            f"{cv['precision_macro']:.4f} | {cv['recall_macro']:.4f} | "
            f"{cv['f1_macro']:.4f} ± {cv['f1_macro_std']:.4f} | {cv['f1_weighted']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Held-Out Test Set Performance (Unseen 20% Split)",
            "",
            "| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, info in models.items():
        te = info["test_metrics"]
        lines.append(
            f"| {name} | {te['accuracy']:.4f} | {te['precision_macro']:.4f} | "
            f"{te['recall_macro']:.4f} | {te['f1_macro']:.4f} | {te['f1_weighted']:.4f} |"
        )

    sel_test = models[sel]["test_metrics"]
    lines.extend(
        [
            "",
            f"## 3. Per-Class Test Metrics for Selected Model (`{sel}`)",
            "",
            "| Class | Precision | Recall | F1-Score | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for lbl, metrics in sel_test["per_class"].items():
        lines.append(
            f"| {lbl} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['f1_score']:.4f} | {metrics['support']} |"
        )

    cm = sel_test["confusion_matrix"]
    labels = sel_test["labels"]
    lines.extend(
        [
            "",
            f"## 4. Confusion Matrix (`{sel}`, Rows=True, Cols=Predicted)",
            "",
            "| True \\ Pred | " + " | ".join(labels) + " |",
            "| --- | " + " | ".join("---:" for _ in labels) + " |",
        ]
    )
    for idx, lbl in enumerate(labels):
        row_vals = " | ".join(str(v) for v in cm[idx])
        lines.append(f"| **{lbl}** | {row_vals} |")

    lines.extend(
        [
            "",
            "## 5. Leakage Prevention & Methodology Notes",
            "",
            "- Exact normalized duplicates were removed prior to splitting.",
            "- Stratified train/test split (80/20) was performed before fitting `TfidfVectorizer`.",
            "- Cross-validation used scikit-learn `Pipeline` so TF-IDF vocabulary and IDF weights were recomputed inside every fold.",
            "- Corpus diagnostic headers (`X-Spam-Status`, etc.) were excluded during dataset extraction.",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(force_rebuild_dataset: bool = False) -> dict[str, Any]:
    """Run the full training, model comparison, serialization, and reporting workflow."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df, ds_meta = build_unified_dataset(DATASET_DIR, force_rebuild=force_rebuild_dataset)
    processed_df = preprocess_dataframe(raw_df)
    processed_path = DATASET_DIR / "processed_emails.csv"
    processed_df.to_csv(processed_path, index=False, encoding="utf-8")

    labels = list(VALID_LABELS)
    x = processed_df["cleaned_text"]
    y = processed_df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    candidates = _build_candidate_pipelines()
    model_results: dict[str, Any] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, pipeline in candidates.items():
        cv_metrics = _evaluate_cv(pipeline, x_train, y_train, n_splits=5)
        pipeline.fit(x_train, y_train)
        test_metrics = _evaluate_test(pipeline, x_test, y_test, labels=labels)
        fitted_pipelines[model_name] = pipeline
        model_results[model_name] = {
            "validation_cv": cv_metrics,
            "test_metrics": test_metrics,
        }

    # Select winning model strictly by validation CV macro F1-score (then CV accuracy)
    selected_name = max(
        model_results.keys(),
        key=lambda name: (
            model_results[name]["validation_cv"]["f1_macro"],
            model_results[name]["validation_cv"]["accuracy"],
        ),
    )

    winning_pipeline = fitted_pipelines[selected_name]
    winning_vectorizer: TfidfVectorizer = winning_pipeline.named_steps["tfidf"]
    winning_clf = winning_pipeline.named_steps["clf"]

    joblib.dump(winning_clf, MODELS_DIR / "email_model.pkl")
    joblib.dump(winning_vectorizer, MODELS_DIR / "vectorizer.pkl")

    model_metadata = {
        "selected_model": selected_name,
        "classes": list(winning_clf.classes_),
        "vocabulary_size": int(len(winning_vectorizer.vocabulary_)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (MODELS_DIR / "model_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(model_metadata, fh, indent=2)

    evaluation_summary = {
        "trained_at_utc": model_metadata["trained_at_utc"],
        "selected_model": selected_name,
        "selection_criterion": "5-fold Stratified Cross-Validation Macro F1-Score on training split",
        "vocabulary_size": model_metadata["vocabulary_size"],
        "dataset": {
            "is_synthetic": bool(ds_meta.get("is_synthetic", False)),
            "description": ds_meta.get("description", ""),
            "sources": ds_meta.get("sources", []),
            "raw_rows": int(len(raw_df)),
            "processed_rows": int(len(processed_df)),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "processed_label_counts": {k: int(v) for k, v in processed_df["label"].value_counts().to_dict().items()},
        },
        "models": model_results,
    }

    with (REPORTS_DIR / "model_evaluation.json").open("w", encoding="utf-8") as fh:
        json.dump(evaluation_summary, fh, indent=2)

    _write_markdown_report(evaluation_summary, REPORTS_DIR / "model_evaluation_report.md")
    return evaluation_summary


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Selected Model: {summary['selected_model']}")
    for m_name, m_info in summary["models"].items():
        cv = m_info["validation_cv"]
        te = m_info["test_metrics"]
        print(
            f"  {m_name}: CV F1={cv['f1_macro']:.4f}, CV Acc={cv['accuracy']:.4f} | "
            f"Test F1={te['f1_macro']:.4f}, Test Acc={te['accuracy']:.4f}"
        )

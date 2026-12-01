# PhishGuard AI — Advanced Fake Email & Phishing Detection System

An academic machine learning and cybersecurity application that classifies emails into **Genuine**, **Spam**, or **Phishing**, performs static malicious URL inspection, evaluates sender identity heuristics (kept strictly separate from SPF/DKIM/DMARC authentication), and computes an explainable **0–100 Risk Score** inside a multi-page **Streamlit** security dashboard.

---

## 1. Key Capabilities

- **Three-Class ML Classification (`train.py`, `detector.py`):**
  - Trains and compares **Logistic Regression** and **Multinomial Naive Bayes** over TF-IDF unigram/bigram features.
  - Prevents data leakage by deduplicating normalized text first, performing an 80/20 stratified train/test split before fitting TF-IDF, and running 5-fold Stratified Cross-Validation via `Pipeline`.
  - Selects the winning model strictly from validation macro F1-score and serializes `models/email_model.pkl` and `models/vectorizer.pkl` with `joblib`.
- **Static Phishing URL Analyzer (`url_analyzer.py`):**
  - Extracts URLs (including defanged `hxxp://` and `[.]` links) without ever opening or fetching them.
  - Flags URL shorteners (`bit.ly`, `tinyurl.com`, etc.), IPv4/IPv6/encoded-IP URLs, Punycode (`xn--`) and IDN homoglyphs, deep/brand-impersonating subdomains, `@` authority tricks, high-risk TLDs, credential-harvesting path keywords, and executable extensions.
- **Sender Verification Module (`sender_verification.py`):**
  - **Heuristic checks:** Email syntax validation, registrable domain extraction, trusted-domain comparison, free webmail checks, display-name vs. sender-domain mismatch detection, and Levenshtein/homoglyph lookalike warnings (e.g., `paypa1-alerts.xyz`, `micros0ft.com`).
  - **Optional Authentication Inspection (Separate):** Parses optional raw email headers (`Authentication-Results`, `Received-SPF`, `DKIM-Signature`) and supports optional read-only DNS TXT lookups (`dnspython`) for SPF/DMARC policies—while explicitly explaining when cryptographic authentication cannot be verified.
- **Composite Risk Scoring Engine (`risk_engine.py`):**
  - Produces a `0–100` threat triage score (`0–30 Low Risk`, `31–60 Medium Risk`, `61–100 High Risk`) combining ML confidence, URL findings, sender heuristics, and social-engineering content patterns.
  - Explicitly distinguishes the composite heuristic Risk Score from a calibrated probability of fraud.
- **Interactive Cybersecurity Dashboard (`app.py`):**
  - 5 views: **Home Dashboard**, **Email Analysis**, **Analysis Results**, **Model Performance**, and **About Project**.

---

## 2. Project Structure

```text
Fake_Email_Detection/
│
├── app.py                        # Multi-page Streamlit cybersecurity dashboard
├── train.py                      # Leakage-free training, CV comparison & evaluation pipeline
├── detector.py                   # ML inference wrapper & end-to-end analysis orchestrator
├── url_analyzer.py               # Static regex + urllib.parse suspicious URL analyzer
├── sender_verification.py        # Sender heuristics & separate SPF/DKIM/DMARC inspection
├── risk_engine.py                # Composite 0-100 risk engine & explainability generator
│
├── dataset/
│   ├── emails.csv                # Unified 3-class corpus (email, sender, label)
│   ├── processed_emails.csv      # Cleaned, normalized, deduplicated dataset
│   └── dataset_metadata.json     # Provenance & class distribution metadata
│
├── models/
│   ├── email_model.pkl           # Selected trained classifier (Joblib)
│   ├── vectorizer.pkl            # Fitted TF-IDF vectorizer (Joblib)
│   └── model_metadata.json       # Model name, vocabulary size, classes, timestamp
│
├── reports/
│   ├── model_evaluation.json     # Machine-readable CV & test evaluation metrics
│   └── model_evaluation_report.md# Human-readable evaluation summary
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py          # HTML stripping, normalization & label mapping
│   └── dataset_builder.py        # SpamAssassin + Nazario corpus downloader & parser
│
├── tests/
│   └── test_system.py            # Automated pytest suite (13 tests covering all 10 scenarios)
│
├── .streamlit/config.toml        # Dark SOC-themed Streamlit configuration
├── requirements.txt
└── README.md
```

---

## 3. Dataset & Measured Model Performance

### Dataset Sources
- **Apache SpamAssassin Public Corpus** (`easy_ham`, `hard_ham` → `genuine`; `spam`, `spam_2` → `spam`)
- **Jose Nazario Phishing Corpus (CC-BY 4.0)** (`phishing0.mbox`, `phishing1.mbox`, `phishing2.mbox` → `phishing`)
- **Unified Raw Count:** 4,654 emails (`genuine`: 1,600, `spam`: 1,600, `phishing`: 1,454)
- **Processed & Deduplicated Count:** 4,592 emails (`genuine`: 1,595, `spam`: 1,588, `phishing`: 1,409), split 80/20 into 3,673 training and 919 held-out test emails.
- Only `From`, `Subject`, and message body were extracted (`X-Spam-*` headers were excluded to avoid data leakage).

### Model Comparison (Measured Results)

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro F1 | Held-Out Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test F1 (Macro) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Selected)* | 0.9700 ± 0.0095 | 0.9700 ± 0.0095 | **0.9739** | **0.9746** | **0.9733** | **0.9738** |
| **Multinomial Naive Bayes** | 0.9567 ± 0.0086 | 0.9563 ± 0.0088 | 0.9652 | 0.9669 | 0.9639 | 0.9650 |

See [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md) for the full per-class breakdown and confusion matrix.

---

## 4. Installation & Execution (Windows + VS Code)

1. **Open the `Fake_Email_Detection` folder in VS Code** (`File -> Open Folder...`).
2. **Create & activate a virtual environment** in the VS Code PowerShell terminal:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If a `.venv` already exists in the folder, simply activate it with `.\.venv\Scripts\Activate.ps1`.)*
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Train / retrain the machine learning models (optional — pre-trained artifacts are included):**
   ```powershell
   python train.py
   ```
5. **Run the automated test suite:**
   ```powershell
   pytest tests/test_system.py -v
   ```
6. **Launch the Streamlit web application:**
   ```powershell
   streamlit run app.py
   ```
   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## 5. Demonstration Walkthrough

1. **Home Dashboard:** Review KPI counters (`Total`, `Genuine`, `Spam`, `Phishing`) and recent analysis history.
2. **Email Analysis:**
   - Click **Load Genuine Sample** → **Analyze Email** to observe a `Low Risk` (`Genuine`) verdict.
   - Click **Load Spam Sample** → **Analyze Email** to observe promotional `Spam` classification.
   - Click **Load Phishing Sample** → **Analyze Email** to observe a `High Risk` (`Phishing`) verdict with flagged subdomain spoofing, URL shortener detection (`bit.ly`), display-name mismatch (`PayPal Security Center` vs `paypa1-verify.xyz`), and social-engineering rationale.
   - Expand **Optional: Raw Email Headers & DNS Check** to test `Authentication-Results` parsing or read-only SPF/DMARC DNS policy lookup.
3. **Model Performance:** Compare Logistic Regression vs. Multinomial Naive Bayes across accuracy, precision, recall, F1-score, and interactive confusion matrices.
4. **About Project:** Review architecture, leakage-prevention methodology, and system limitations.

# FinClarity

An explainable loan-eligibility classifier built on a real, non-synthetic dataset, trained with
supervised learning, and deployed as an interactive Streamlit web application.

**CA–INT395 (Supervised Learning), August–December 2026**
Submitted by **Bryn Charuma (12302639)** and **Tanaka Owen Takaindisa (12402464)**
Under the guidance of **Dr Abhishek (32884)**
School of Computing & Artificial Intelligence, Lovely Professional University

## What it does

Given an applicant's financial profile, FinClarity predicts whether they would be classified as
eligible under a prime-only lending policy, and explains *why* in plain language using SHAP —
live for any profile you enter, and pre-computed for six sample cases.

## Dataset

`loans_full_schema` — 10,000 real LendingClub loans (2018 vintage), distributed via the
`openintro` R package and mirrored as CSV by the [Rdatasets project](https://github.com/vincentarelbundock/Rdatasets).

**Target.** LendingClub's own risk grade A/B/C ("prime") = *Eligible*; D–G ("sub-prime") =
*Declined* under a stricter, prime-only policy. This is a policy choice stated explicitly — it
is **not** "did this loan default," which this snapshot cannot answer reliably (most loans are
still "Current").

**Leakage removed.** 14 columns were identified and dropped because they either define the
target directly (`grade`, `sub_grade`) or are only knowable after LendingClub's own underwriting
decision or the loan's performance (`interest_rate`, `installment`, `loan_status`, `balance`,
`paid_total`, `paid_principal`, `paid_interest`, `paid_late_fees`, `initial_listing_status`,
`disbursement_method`, `rownames`, `emp_title`, `issue_month`, `earliest_credit_line`). Three
further columns were dropped for 85–86% missingness (joint-application fields). The final
feature set has 106 engineered columns (106 after one-hot encoding + a derived
`credit_utilization` ratio + sentinel/has-history flags for "months since X" fields).

## Models compared

Three supervised classifiers, one from each major model family, all imbalance-aware
(`class_weight="balanced"`):

| Model | Family | CV macro-F1 |
|---|---|---|
| Logistic Regression | Linear baseline | 0.647 |
| SVM (RBF kernel) | Margin-based / kernelized | 0.650 |
| **Random Forest** | Tree ensemble | **0.696 (selected)** |

Selection used 5-fold cross-validated **macro-F1**, not accuracy — with 81.5% of applicants
labelled eligible, a model that always predicts "eligible" would score 81.5% accuracy while
catching zero declined applicants.

**Held-out test set** (2,000 loans, Random Forest): 80.75% accuracy, macro-F1 0.687, ROC-AUC
0.798. Per-class: 88.6%/87.6% precision/recall (eligible), 48.1%/50.5% (declined).

## Explainability

Every prediction — live or pre-computed — is explained with SHAP:
`TreeExplainer` for the Random Forest, `LinearExplainer` for Logistic Regression, and
model-agnostic `KernelExplainer` for the SVM (whichever ends up selected by cross-validation).

## Project structure

```
finclarity-loan-eligibility/
├── app.py                  # Streamlit app (4 tabs)
├── requirements.txt
├── Dockerfile
├── .streamlit/config.toml
├── data/loans_full_schema.csv
├── src/
│   ├── prepare_data.py     # leakage removal, feature engineering
│   └── train.py            # trains + compares 3 models, saves artifacts
├── models/                 # fitted model, scaler, feature columns, model kind
└── reports/                # metrics.json, confusion matrix, ROC curve, SHAP plots
```

## Running locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py      # or: streamlit run app.py, if Scripts/ is on PATH
```

To retrain from scratch (regenerates everything under `models/` and `reports/`):

```bash
cd src
python prepare_data.py   # sanity-check the cleaned dataset
python train.py          # trains, evaluates, saves model + SHAP artifacts
```

## Deployment

The app reads only committed artifacts (`models/*.pkl`, `reports/*`) — it never retrains at
runtime, so it deploys as-is to:

- **Streamlit Community Cloud** — point it at this repo's `app.py`.
- **Hugging Face Spaces (Docker)** — push this repo to a Space with the Docker SDK; the
  included `Dockerfile` runs as-is.
- **Any generic Docker host** — `docker build -t finclarity . && docker run -p 8501:8501 finclarity`.

## Disclaimer

This is an academic project. The "eligibility" label is a policy-defined simplification of
LendingClub's own risk grade, not a real underwriting outcome, and the model has not been
audited for fairness. It should not be used to make an actual credit decision about a real
person.

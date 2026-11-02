# 💳 FinClarity — Explainable Loan Eligibility Classifier

A supervised learning web app that gives a loan eligibility decision **and** a plain-language explanation of exactly which factors drove it. Built for **INT395: Supervised Learning**.

[Live demo](#) — add your deployed URL here once published.

## What it does

Enter an applicant's financial profile (income, debt-to-income, credit history, loan terms) and the app returns an eligibility decision — **Eligible** or **Declined** — with a confidence score and a SHAP-based chart of the top factors that pushed the decision each way. A second tab shows the same breakdown for six pre-computed sample cases (3 approved, 3 declined); a third tab shows full model-evaluation metrics.

## Dataset

**`loans_full_schema`** — 10,000 real LendingClub loans (2018 vintage), distributed via the `openintro` R package and mirrored as CSV by the [Rdatasets project](https://github.com/vincentarelbundock/Rdatasets). Real, non-synthetic applicant financial data: income, debt-to-income, credit history, delinquency record, mortgage accounts, loan terms, and more — 56 original columns.

`data/loans_full_schema.csv` is the raw dataset, committed as-is.

## What "eligible" means here (and why)

LendingClub assigns every originated loan a risk grade (A best .. G worst) from the applicant's financial profile at origination. This project defines:

- **Eligible** = grade A, B, or C ("prime")
- **Declined** = grade D, E, F, or G (declined under a *stricter, prime-only* policy)

This is a deliberate, stated policy choice — **not** a claim that this predicts whether a loan will actually default. We checked: 99%+ of the loans in this snapshot are still `"Current"`, with only 7 marked `"Charged Off"` — the dataset is too time-censored for default prediction to mean anything yet. Grade, by contrast, is assigned once, at origination, directly from the applicant's financial profile, which is exactly the kind of label a supervised eligibility classifier needs.

### Leakage columns removed

Every column that either **defines** this target or is only knowable **after** the eligibility decision was made:

| Column(s) | Why it's leakage |
|---|---|
| `grade`, `sub_grade` | These literally *are* the target |
| `interest_rate`, `installment` | Priced directly from grade |
| `loan_status` | Post-origination repayment outcome |
| `balance`, `paid_total`, `paid_principal`, `paid_interest`, `paid_late_fees` | Only exist after the loan has been live for a while |
| `initial_listing_status`, `disbursement_method` | Operational fields set after the decision |
| `rownames`, `emp_title` | Identifier / free text, not modeled |

Also dropped: `annual_income_joint`, `verification_income_joint`, `debt_to_income_joint` (85%+ missing — too sparse to impute meaningfully; `application_type` already captures individual vs. joint).

All of this logic lives in one place: `src/prepare_data.py`.

## Methodology

1. **Target** — built from `grade` as described above (81.5% eligible / 18.5% declined — imbalanced, not catastrophically so).
2. **Feature engineering** — `credit_utilization` derived from utilized/limit; "months since X" columns (`months_since_last_delinq`, `months_since_90d_late`) get a sentinel value **plus** a `has_*` binary flag, since `NaN` here means "never happened," not "unknown"; categoricals one-hot encoded → 106 final features.
3. **Split** — stratified 80/20 train/test.
4. **Model selection** — three supervised classifiers, each imbalance-aware, compared by 5-fold cross-validated **macro-F1** (deliberately not accuracy — see below): Logistic Regression (`class_weight="balanced"`), Random Forest (`class_weight="balanced"`), XGBoost (`scale_pos_weight` tuned to the minority class).
5. **Final fit + evaluation** — winner refit on the full training set, scored once on the held-out test set.
6. **Explainability** — SHAP (`TreeExplainer` for tree models, `LinearExplainer` for logistic regression) computes per-prediction factor attributions, both live in the app and pre-computed for six sample cases.

Re-run the whole pipeline any time with:

```bash
cd src && python train.py
```

### Why macro-F1, not accuracy

81.5% of applicants are "eligible" in this data. A model that predicts "eligible" for *everyone* would score 81.5% accuracy while catching zero declined applicants — useless for an eligibility tool. Macro-F1 weighs both classes equally, so it actually penalizes that failure mode. The **Model performance** tab in the app surfaces this directly: recall on "Declined" is meaningfully lower than on "Eligible," which is the honest, visible cost of the class imbalance, not a bug to hide.

### Results (held-out test set, this run)

| Metric | Score |
|---|---|
| Best model | Random Forest |
| Accuracy | 79.0% |
| Macro-F1 | 0.67 |
| ROC-AUC | 0.80 |
| Precision / Recall (Eligible) | 88.4% / 85.4% |
| Precision / Recall (Declined) | 44.0% / 50.5% |

Numbers will shift slightly if you change the random seed or retrain — `reports/metrics.json` (regenerated by `train.py`) is always the source of truth, not this table.

## Project structure

```
finclarity-loan-eligibility/
├── app.py                       # Streamlit UI
├── src/
│   ├── prepare_data.py          # leakage removal, feature engineering, target
│   └── train.py                 # trains, compares, evaluates, explains, saves
├── data/loans_full_schema.csv   # raw dataset (real, openintro/Rdatasets)
├── models/                      # model.pkl, feature_columns.pkl, model_kind.pkl, scaler.pkl
├── reports/                     # metrics.json, confusion_matrix.png, roc_curve.png,
│                                 # feature_importance.png, sample_explanations.json
├── requirements.txt
├── Dockerfile
├── .streamlit/config.toml
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
cd src && python train.py   # trains + saves model artifacts (only needed once, or after changes)
cd ..
streamlit run app.py
```

Open the URL Streamlit prints (defaults to `http://localhost:8501`).

## Deploy

### Option A — Streamlit Community Cloud (free, simplest)

1. Push this repo to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click **New app**, pick this repo/branch, set the main file path to `app.py`.
4. Deploy. The committed `models/` and `reports/` artifacts mean no training step is needed at deploy time.

### Option B — Hugging Face Spaces (Docker)

1. Create a new Space, SDK = **Docker**.
2. Push this repo's contents to the Space's git remote (the included `Dockerfile` just works).
3. If the Space requires port 7860 instead of 8501, adjust the `EXPOSE`/`ENTRYPOINT` port in `Dockerfile` (or add `--server.port=7860`).

### Option C — Any Docker host (Render, Fly.io, Railway, etc.)

```bash
docker build -t finclarity .
docker run -p 8501:8501 finclarity
```

Point the host at this repo with the Dockerfile as the build method.

## Why this project fits a Supervised Learning course

- Real, labeled, non-synthetic financial data with a genuine, non-trivial leakage problem — `interest_rate`, `installment`, and `loan_status` are tempting, high-signal-looking columns that have to be reasoned about and removed, not just an "obviously drop the ID column" exercise.
- A meaningfully imbalanced binary classification task that forces metrics beyond accuracy and surfaces a real precision/recall trade-off.
- Explainability (SHAP) as a first-class deliverable matching the brief's explicit requirement, not a bolted-on afterthought.
- Ships as a deployed, usable app — no external API keys or GPU required.

## Citation

`loans_full_schema` dataset, distributed via the `openintro` R package (Çetinkaya-Rundel, M. et al.), mirrored by the Rdatasets project: https://github.com/vincentarelbundock/Rdatasets
# FinClarity

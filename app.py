"""
FinClarity — Explainable Loan Eligibility Classifier
Streamlit UI for a supervised learning model trained on 10,000 real
LendingClub loans (the `loans_full_schema` dataset, openintro/Rdatasets).

The model predicts whether an applicant's financial profile would place
them in LendingClub's prime risk tier (grade A/B/C = "eligible") versus
sub-prime (grade D-G = "declined under a stricter prime-only policy"), and
explains every prediction with SHAP: the plain-language top factors that
pushed the decision one way or the other.

Run locally:   streamlit run app.py
Deploy:        see README.md
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from prepare_data import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    HIGH_MISSING_COLUMNS,
    LEAKAGE_COLUMNS,
    build_target,
    engineer_features,
    load_clean_data,
    load_raw,
)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42

st.set_page_config(page_title="FinClarity — Loan Eligibility", page_icon="💳", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "model.pkl")
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")
    model_kind = joblib.load(MODELS_DIR / "model_kind.pkl")
    with open(REPORTS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    with open(REPORTS_DIR / "sample_explanations.json") as f:
        sample_explanations = json.load(f)
    explainer = shap.TreeExplainer(model) if model_kind == "tree" else None
    return model, feature_columns, model_kind, metrics, sample_explanations, explainer


@st.cache_data
def load_everything():
    raw = load_raw()
    X, y, feature_columns, _ = load_clean_data()
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X.values, y.values, raw.index.values, test_size=0.2, stratify=y.values,
        random_state=RANDOM_STATE,
    )
    form_columns = [c for c in raw.columns if c not in LEAKAGE_COLUMNS + HIGH_MISSING_COLUMNS]
    defaults = {}
    for col in form_columns:
        if raw[col].dtype.kind in "biufc":
            defaults[col] = float(raw[col].median())
        else:
            defaults[col] = raw[col].mode(dropna=True).iloc[0] if raw[col].notna().any() else ""
    return raw, X, y, idx_test, y_test, defaults


def positive_class_shap(sv):
    if isinstance(sv, list):
        return sv[1]
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def build_row(user_values: dict, defaults: dict, feature_columns: list) -> pd.DataFrame:
    row = dict(defaults)
    row.update(user_values)
    df_row = pd.DataFrame([row])
    engineered = engineer_features(df_row)
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in engineered.columns]
    encoded = pd.get_dummies(engineered, columns=cat_cols, drop_first=False)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    return encoded


def decision_card(pred: int, prob_eligible: float):
    if pred == 1:
        st.markdown(
            f"<h2 style='color:#16a34a;margin-bottom:0'>✅ Eligible — prime tier</h2>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<h2 style='color:#dc2626;margin-bottom:0'>❌ Declined under prime-only policy</h2>",
            unsafe_allow_html=True,
        )
    st.progress(prob_eligible, text=f"P(eligible) = {prob_eligible:.2f}")


def factors_chart(factors: list, title="Top factors behind this decision"):
    factors = sorted(factors, key=lambda f: f["shap"])
    fig = go.Figure(
        go.Bar(
            x=[f["shap"] for f in factors],
            y=[f["feature"] for f in factors],
            orientation="h",
            marker_color=["#dc2626" if f["shap"] < 0 else "#16a34a" for f in factors],
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP value (→ pushes toward Eligible, ← pushes toward Declined)",
        height=320,
        margin=dict(l=10, r=10, t=40, b=40),
        template="plotly_white",
    )
    return fig


def main():
    model, feature_columns, model_kind, metrics, sample_explanations, explainer = load_artifacts()
    raw, X, y, idx_test, y_test, defaults = load_everything()

    st.title("💳 FinClarity")
    st.caption(
        "An explainable loan eligibility classifier — every decision comes with the "
        "plain-language factors that drove it."
    )

    tab_check, tab_samples, tab_perf, tab_about = st.tabs(
        ["🔎 Check eligibility", "📋 Sample decisions", "📊 Model performance", "ℹ️ About"]
    )

    # ---------------- Check eligibility ----------------
    with tab_check:
        left, right = st.columns([1, 1.2], gap="large")

        with left:
            st.subheader("Applicant profile")
            annual_income = st.number_input("Annual income ($)", 0, 2_000_000, 65_000, step=1000)
            debt_to_income = st.slider("Debt-to-income ratio (%)", 0.0, 60.0, 18.0, 0.5)
            loan_amount = st.number_input("Loan amount requested ($)", 1000, 100_000, 15_000, step=500)
            term = st.selectbox("Term", ["36", "60"], index=0)
            loan_purpose = st.selectbox(
                "Loan purpose",
                sorted(raw["loan_purpose"].dropna().unique().tolist()),
                index=0,
            )
            homeownership = st.selectbox(
                "Homeownership", sorted(raw["homeownership"].dropna().unique().tolist())
            )
            verified_income = st.selectbox(
                "Income verification", sorted(raw["verified_income"].dropna().unique().tolist())
            )
            emp_length = st.slider("Employment length (years)", 0, 40, 5)
            application_type = st.selectbox(
                "Application type", sorted(raw["application_type"].dropna().unique().tolist())
            )

            st.markdown("**Credit history**")
            total_credit_limit = st.number_input("Total credit limit ($)", 0, 1_000_000, 40_000, step=1000)
            total_credit_utilized = st.number_input("Total credit utilized ($)", 0, 1_000_000, 12_000, step=500)
            open_credit_lines = st.slider("Open credit lines", 0, 40, 8)
            delinq_2y = st.slider("Delinquencies in last 2 years", 0, 10, 0)
            inquiries_last_12m = st.slider("Credit inquiries, last 12 months", 0, 20, 1)
            num_mort_accounts = st.slider("Mortgage accounts", 0, 10, 0)
            public_record_bankrupt = st.selectbox("Public bankruptcy record?", [0, 1], index=0)

            run = st.button("Check eligibility", type="primary")

        with right:
            if run:
                user_values = {
                    "annual_income": annual_income,
                    "debt_to_income": debt_to_income,
                    "loan_amount": loan_amount,
                    "term": term,
                    "loan_purpose": loan_purpose,
                    "homeownership": homeownership,
                    "verified_income": verified_income,
                    "emp_length": emp_length,
                    "application_type": application_type,
                    "total_credit_limit": total_credit_limit,
                    "total_credit_utilized": total_credit_utilized,
                    "open_credit_lines": open_credit_lines,
                    "delinq_2y": delinq_2y,
                    "inquiries_last_12m": inquiries_last_12m,
                    "num_mort_accounts": num_mort_accounts,
                    "public_record_bankrupt": public_record_bankrupt,
                }
                row_df = build_row(user_values, defaults, feature_columns)
                pred = int(model.predict(row_df.values)[0])
                prob_eligible = float(model.predict_proba(row_df.values)[0, 1])

                decision_card(pred, prob_eligible)

                raw_sv = explainer.shap_values(row_df.values)
                sv = positive_class_shap(raw_sv)[0]
                order = np.argsort(-np.abs(sv))[:6]
                factors = [
                    {
                        "feature": feature_columns[i],
                        "shap": float(sv[i]),
                    }
                    for i in order
                ]
                st.plotly_chart(factors_chart(factors), use_container_width=True)
                st.caption(
                    "Bars pointing right (green) pushed the decision toward **eligible**; "
                    "bars pointing left (red) pushed it toward **declined**."
                )
            else:
                st.info("Fill in the applicant profile and click **Check eligibility**.")

    # ---------------- Sample decisions ----------------
    with tab_samples:
        st.subheader("Pre-computed decisions from the held-out test set")
        st.caption(
            "Three correctly-predicted eligible cases and three correctly-predicted "
            "declined cases, each with the model's top reasoning factors."
        )
        cols = st.columns(3)
        for i, case in enumerate(sample_explanations):
            with cols[i % 3]:
                icon = "✅" if case["predicted_label"] == "Eligible" else "❌"
                st.markdown(f"**{icon} {case['predicted_label']}** (P={case['probability_eligible']:.2f})")
                for f in case["top_factors"][:3]:
                    arrow = "↑" if f["shap"] > 0 else "↓"
                    st.caption(f"{arrow} {f['feature']} = {f['value']:.3g}")
                st.divider()

    # ---------------- Performance ----------------
    with tab_perf:
        st.subheader(f"Best model: `{metrics['best_model']}`")
        m = metrics["test_metrics"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{m['accuracy']:.1%}")
        c2.metric("F1 (macro)", f"{m['f1_macro']:.2f}")
        c3.metric("ROC-AUC", f"{m['roc_auc']:.2f}")

        c4, c5, c6, c7 = st.columns(4)
        c4.metric("Precision (Eligible)", f"{m['precision_eligible']:.1%}")
        c5.metric("Recall (Eligible)", f"{m['recall_eligible']:.1%}")
        c6.metric("Precision (Declined)", f"{m['precision_declined']:.1%}")
        c7.metric("Recall (Declined)", f"{m['recall_declined']:.1%}")

        st.warning(
            "Notice recall on **Declined** is far lower than on **Eligible** — the model "
            "is much better at confirming prime applicants than catching sub-prime ones. "
            "This is the direct, visible cost of the 81.5%/18.5% class imbalance, and exactly "
            "why macro-F1 (not accuracy) drove model selection here.",
            icon="⚠️",
        )

        col_cm, col_roc = st.columns(2)
        if (REPORTS_DIR / "confusion_matrix.png").exists():
            col_cm.image(str(REPORTS_DIR / "confusion_matrix.png"), caption="Confusion matrix (test set)")
        if (REPORTS_DIR / "roc_curve.png").exists():
            col_roc.image(str(REPORTS_DIR / "roc_curve.png"), caption="ROC curve (test set)")

        if (REPORTS_DIR / "feature_importance.png").exists():
            st.image(str(REPORTS_DIR / "feature_importance.png"), caption="Global SHAP feature importance")

        with st.expander("Cross-validation results for all candidate models"):
            cv_df = pd.DataFrame(metrics["cv_results"]).T
            cv_df.columns = ["Mean CV macro-F1", "Std CV macro-F1"]
            st.dataframe(cv_df.style.format("{:.3f}"))

    # ---------------- About ----------------
    with tab_about:
        st.markdown(
            f"""
### What this is
A supervised learning project for **INT395: Supervised Learning**, modeled on
the FinClarity brief: give a loan eligibility decision *and* a plain-language
explanation of exactly which factors drove it.

### Dataset
**`loans_full_schema`** — 10,000 real LendingClub loans (2018), distributed via
the `openintro` R package and mirrored as CSV by the Rdatasets project. Real
applicant financial data: income, debt-to-income, credit history, delinquency
record, loan terms, and more.

### What "eligible" means here — and the leakage we removed
LendingClub assigns every loan a risk grade (A best .. G worst) from the
applicant's financial profile at origination. We define **eligible = grade
A/B/C** (prime) and **declined = grade D-G** — a stricter "prime-only" policy,
stated here explicitly rather than claimed as "will this loan default" (this
dataset is too time-censored for that: {metrics['class_balance']['eligible'] + metrics['class_balance']['declined']}
loans, but 99%+ were still "Current" at the snapshot date).

We dropped every column that either **defines** this target or is only known
**after** it: `grade`, `sub_grade`, `interest_rate`, `installment` (priced
directly off grade), `loan_status`, `balance`, `paid_total`, `paid_principal`,
`paid_interest`, `paid_late_fees` (all post-origination outcomes), plus
operational fields (`initial_listing_status`, `disbursement_method`) and
identifiers/free text (`rownames`, `emp_title`).

### Methodology
1. Stratified 80/20 train/test split.
2. Three supervised classifiers compared by 5-fold cross-validated **macro-F1**
   (not accuracy — see the warning in the Model performance tab for why):
   Logistic Regression (`class_weight="balanced"`), Random Forest
   (`class_weight="balanced"`), XGBoost (`scale_pos_weight` tuned for the
   minority class).
3. Winner refit on the full training set, scored once on the held-out test set.
4. **SHAP** (`TreeExplainer`/`LinearExplainer`) explains every individual
   prediction — both the live form above and the pre-computed samples tab.

### Why this fits a Supervised Learning course
- Real, labeled, non-synthetic data with a genuine leakage problem to solve —
  not a toy dataset where "drop the obvious column" is the whole exercise.
- A meaningfully imbalanced binary classification task that forces metrics
  beyond accuracy.
- Explainability (SHAP) as a first-class deliverable, not an afterthought.
- Ships as a deployed, usable app with no external API keys or GPU required.
            """
        )


if __name__ == "__main__":
    main()

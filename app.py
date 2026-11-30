"""
FinClarity -- Streamlit app.

A loan-eligibility classifier that explains every decision with SHAP.
Loads the artifacts produced by `src/train.py` (model, scaler, feature
column order, model kind) and never retrains at runtime.
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from train import SCALED_KINDS, make_explainer, explainer_shap_values, positive_class_shap  # noqa: E402
from prepare_data import load_clean_data  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

STATES = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
    "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH",
    "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VA",
    "VT", "WA", "WI", "WV", "WY",
]
LOAN_PURPOSES = [
    "debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
    "medical", "small_business", "car", "moving", "vacation", "house", "renewable_energy",
]

st.set_page_config(page_title="FinClarity", page_icon="\U0001F4B3", layout="wide")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")
    model_kind = joblib.load(MODELS_DIR / "model_kind.pkl")
    return model, scaler, feature_columns, model_kind


@st.cache_resource
def load_background(_feature_columns):
    """A small sample of real, engineered training rows used as the SHAP
    background distribution (and to compute sane default values)."""
    X, y, feature_columns, raw = load_clean_data()
    X = X[list(_feature_columns)]
    sample = X.sample(n=min(200, len(X)), random_state=42)
    medians = X.median(numeric_only=True)
    return sample, medians


@st.cache_resource
def build_explainer(_model, _model_kind, _background_values):
    return make_explainer(_model, _model_kind, _background_values)


@st.cache_data
def load_metrics():
    with open(REPORTS_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_sample_explanations():
    with open(REPORTS_DIR / "sample_explanations.json") as f:
        return json.load(f)


model, scaler, feature_columns, model_kind = load_artifacts()
background_sample, medians = load_background(tuple(feature_columns))
explainer = build_explainer(model, model_kind, background_sample.values)

st.title("FinClarity")
st.caption("An explainable loan-eligibility classifier — supervised learning, trained on real LendingClub data.")

tab_check, tab_samples, tab_perf, tab_about = st.tabs(
    ["Check Eligibility", "Sample Decisions", "Model Performance", "About"]
)


# ---------------------------------------------------------------------------
# Tab 1 -- Check Eligibility
# ---------------------------------------------------------------------------
with tab_check:
    st.subheader("Enter an applicant profile")
    st.caption("Fields not shown below are filled with the training set's median value.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Loan details**")
        loan_amount = st.number_input("Loan amount ($)", min_value=1000, max_value=40000, value=14500, step=500)
        term = st.radio("Term", ["36 months", "60 months"], horizontal=True)
        loan_purpose = st.selectbox("Loan purpose", LOAN_PURPOSES, index=0)
        application_type = st.radio("Application type", ["Individual", "Joint"], horizontal=True)

    with c2:
        st.markdown("**Applicant profile**")
        annual_income = st.number_input("Annual income ($)", min_value=0, max_value=1_000_000, value=65000, step=1000)
        emp_length = st.slider("Years employed", 0, 10, 6)
        homeownership = st.selectbox("Homeownership", ["RENT", "MORTGAGE", "OWN"], index=0)
        verified_income = st.selectbox("Income verification", ["Not Verified", "Source Verified", "Verified"], index=0)
        state = st.selectbox("State", STATES, index=STATES.index("CA"))

    with c3:
        st.markdown("**Credit history**")
        debt_to_income = st.number_input("Debt-to-income ratio (%)", min_value=0.0, max_value=100.0, value=17.6, step=0.1)
        total_credit_limit = st.number_input("Total credit limit ($)", min_value=0, max_value=2_000_000, value=114667, step=1000)
        total_credit_utilized = st.number_input("Total credit utilized ($)", min_value=0, max_value=2_000_000, value=36927, step=1000)
        total_debit_limit = st.number_input("Total debit (revolving) limit ($)", min_value=0, max_value=500_000, value=19500, step=500)
        num_mort_accounts = st.number_input("Mortgage accounts", min_value=0, max_value=20, value=1)
        inquiries_last_12m = st.number_input("Credit inquiries (last 12 months)", min_value=0, max_value=20, value=1)
        has_delinq = st.checkbox("Has a past delinquency on record", value=False)
        months_since_last_delinq = (
            st.number_input("Months since last delinquency", min_value=0, max_value=600, value=24)
            if has_delinq else None
        )

    submitted = st.button("Check eligibility", type="primary")

    if submitted:
        row = medians.copy()
        row["loan_amount"] = loan_amount
        row["annual_income"] = annual_income
        row["emp_length"] = emp_length
        row["debt_to_income"] = debt_to_income
        row["total_credit_limit"] = total_credit_limit
        row["total_credit_utilized"] = total_credit_utilized
        row["credit_utilization"] = (total_credit_utilized / total_credit_limit) if total_credit_limit > 0 else 0.0
        row["total_debit_limit"] = total_debit_limit
        row["num_mort_accounts"] = num_mort_accounts
        row["inquiries_last_12m"] = inquiries_last_12m

        # Requested-loan affordability feature (mirrors src/prepare_data.py's
        # engineer_features exactly): estimated monthly payment for THIS requested
        # loan divided by monthly income. payment_to_income_raw (unclipped) drives
        # the hard guardrail below; the model only ever sees the clipped version,
        # matching how it was trained.
        term_months = 36 if term == "36 months" else 60
        monthly_payment_est = loan_amount / term_months
        monthly_income = annual_income / 12
        payment_to_income_raw = (
            monthly_payment_est / monthly_income if monthly_income > 0 else float("inf")
        )
        row["payment_to_income"] = min(payment_to_income_raw, 2.0) if monthly_income > 0 else 2.0

        row["has_months_since_last_delinq"] = 1 if has_delinq else 0
        row["months_since_last_delinq"] = months_since_last_delinq if has_delinq else 999

        for c in feature_columns:
            if c.startswith("homeownership_"):
                row[c] = 1 if c == f"homeownership_{homeownership}" else 0
            elif c.startswith("verified_income_"):
                row[c] = 1 if c == f"verified_income_{verified_income}" else 0
            elif c.startswith("loan_purpose_"):
                row[c] = 1 if c == f"loan_purpose_{loan_purpose}" else 0
            elif c.startswith("application_type_"):
                row[c] = 1 if c == f"application_type_{application_type.lower()}" else 0
            elif c.startswith("state_"):
                row[c] = 1 if c == f"state_{state}" else 0
            elif c == "term_36":
                row[c] = 1 if term == "36 months" else 0
            elif c == "term_60":
                row[c] = 1 if term == "60 months" else 0

        x_row = row[feature_columns].values.astype(float)
        x_for_model = scaler.transform(x_row.reshape(1, -1)) if model_kind in SCALED_KINDS else x_row.reshape(1, -1)

        proba_eligible = float(model.predict_proba(x_for_model)[0, 1])
        model_decision = "Eligible" if proba_eligible >= 0.5 else "Declined"

        # Hard affordability guardrail -- NOT part of the trained model. The
        # training data is originated loans: human underwriters already filtered
        # out extreme income-vs-loan mismatches before these records ever existed,
        # so the model has little to no training signal for "this specific
        # applicant plainly cannot afford this specific loan" and cannot be
        # trusted to extrapolate correctly to that region. This deterministic,
        # auditable rule overrides the model whenever the requested loan's
        # estimated payment would exceed 50% of the applicant's monthly income --
        # looser than typical back-end DTI underwriting caps (36-43%, which also
        # include the applicant's existing debts), so it only fires on cases the
        # model's training data essentially never saw.
        AFFORDABILITY_CAP = 0.50
        guardrail_triggered = payment_to_income_raw > AFFORDABILITY_CAP
        decision = "Declined" if guardrail_triggered else model_decision

        raw_sv = explainer_shap_values(explainer, model_kind, x_for_model)
        sv = positive_class_shap(raw_sv)[0]
        order = np.argsort(-np.abs(sv))[:6]

        st.divider()

        if guardrail_triggered:
            pct = payment_to_income_raw * 100
            st.error(
                f"**Affordability guardrail triggered — overrides the model.** "
                f"This loan's estimated payment (${monthly_payment_est:,.0f}/month) would be "
                f"**{pct:.0f}% of the applicant's monthly income** (${monthly_income:,.0f}/month), "
                f"above the {AFFORDABILITY_CAP*100:.0f}% affordability cap. The model's own "
                f"prediction below is shown for transparency, but this application is "
                f"**Declined** regardless of what the model says — the training data has "
                f"almost no real examples this extreme, so the model's probability here "
                f"isn't a reliable judgment call."
            )

        left, right = st.columns([1, 2])
        with left:
            color = "#16A34A" if decision == "Eligible" else "#DC2626"
            st.markdown(f"### Decision: <span style='color:{color}'>{decision}</span>", unsafe_allow_html=True)
            if guardrail_triggered:
                st.caption(f"Model's own call (pre-guardrail): **{model_decision}**")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba_eligible * 100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#16A34A" if model_decision == "Eligible" else "#DC2626"},
                    "steps": [{"range": [0, 50], "color": "#FEE2E2"}, {"range": [50, 100], "color": "#DCFCE7"}],
                },
                title={"text": "Model's Probability of Eligibility"},
            ))
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.markdown("**Top factors behind the model's own prediction**" if guardrail_triggered else "**Top factors behind this decision**")
            labels = [feature_columns[i] for i in order][::-1]
            values = [float(sv[i]) for i in order][::-1]
            colors = ["#16A34A" if v > 0 else "#DC2626" for v in values]
            fig2 = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors))
            fig2.update_layout(
                height=320, margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="SHAP value (+ raises eligibility, − lowers it)",
            )
            st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "This is an academic project (CA–INT395) trained on a policy-defined label, "
            "not a real credit decision. See the About tab for details."
        )


# ---------------------------------------------------------------------------
# Tab 2 -- Sample Decisions
# ---------------------------------------------------------------------------
with tab_samples:
    st.subheader("Pre-computed sample decisions")
    st.caption("Six correctly-predicted held-out test cases, with their SHAP top factors.")
    samples = load_sample_explanations()
    for i, s in enumerate(samples, start=1):
        with st.expander(f"Case {i} — {s['predicted_label']} (P(eligible) = {s['probability_eligible']:.2f})"):
            st.write(f"True label: **{s['true_label']}**  |  Predicted: **{s['predicted_label']}**")
            df = pd.DataFrame(s["top_factors"])
            df["shap"] = df["shap"].round(4)
            st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 3 -- Model Performance
# ---------------------------------------------------------------------------
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random Forest",
}

with tab_perf:
    st.subheader("Model comparison and held-out performance")
    metrics = load_metrics()
    best_name = metrics["best_model"]

    st.markdown(
        "Three candidates were trained and compared — **all three**, not just the winner "
        "— so the choice of final model is a documented result, not an assumption. The "
        "comparison happens in two independent stages below."
    )

    st.markdown("##### Stage 1 — 5-fold cross-validation (training set only, selection happens here)")
    st.caption(
        "Each candidate is scored with 5-fold cross-validated **macro-F1** on the training "
        "set only — before any candidate ever sees the held-out test set. Macro-F1 (not "
        "accuracy) is the selection metric because 81.5% of loans are \"eligible\": a model "
        "that always predicts eligible scores 81.5% accuracy while catching zero declines."
    )
    cv_df = pd.DataFrame(metrics["cv_results"]).T
    cv_df.columns = ["Mean macro-F1", "Std. dev."]
    cv_df.index = [MODEL_DISPLAY_NAMES.get(i, i) for i in cv_df.index]
    cv_df = cv_df.sort_values("Mean macro-F1", ascending=False)

    def _highlight_winner(row):
        is_winner = row.name == MODEL_DISPLAY_NAMES.get(best_name, best_name)
        return ["background-color: #DCFCE7; font-weight: 600" if is_winner else "" for _ in row]

    st.dataframe(cv_df.style.format("{:.3f}").apply(_highlight_winner, axis=1), use_container_width=True)
    st.success(
        f"**Winner: {MODEL_DISPLAY_NAMES.get(best_name, best_name)}** — highest cross-validated "
        "macro-F1, with the lowest variance across folds of the three."
    )

    st.markdown("##### Stage 2 — held-out test set (confirms the ranking, doesn't decide it)")
    st.caption(
        "Each of the three candidates — not only the winner — was then refit on the full "
        "training set and scored **once** on the 2,000-loan held-out test set, to check the "
        "cross-validated ranking above holds outside cross-validation."
    )
    all_tm = metrics["all_candidates_test_metrics"]
    rows = []
    for name, m in all_tm.items():
        rows.append({
            "Model": MODEL_DISPLAY_NAMES.get(name, name),
            "Test accuracy": m["accuracy"],
            "Macro-F1": m["f1_macro"],
            "ROC-AUC": m["roc_auc"],
            "Declined recall": m["recall_declined"],
        })
    test_df = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False).set_index("Model")

    def _highlight_winner_test(row):
        is_winner = row.name == MODEL_DISPLAY_NAMES.get(best_name, best_name)
        return ["background-color: #DCFCE7; font-weight: 600" if is_winner else "" for _ in row]

    st.dataframe(
        test_df.style.format({
            "Test accuracy": "{:.2%}", "Macro-F1": "{:.3f}", "ROC-AUC": "{:.3f}", "Declined recall": "{:.1%}",
        }).apply(_highlight_winner_test, axis=1),
        use_container_width=True,
    )
    st.caption(
        "Notice SVM's test accuracy (72.25%) is *higher* than Logistic Regression's (71.35%), "
        "yet its macro-F1 is the **lowest** of the three — exactly the failure mode macro-F1 "
        "is meant to catch: accuracy alone would have made SVM look like the second-best model, "
        "when it was actually leaning on the majority class harder than either alternative."
    )

    st.markdown(f"##### Deep dive — the deployed model ({MODEL_DISPLAY_NAMES.get(best_name, best_name)})")
    tm = metrics["test_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{tm['accuracy']*100:.2f}%")
    m2.metric("Macro-F1", f"{tm['f1_macro']:.3f}")
    m3.metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
    m4.metric("Declined recall", f"{tm['recall_declined']*100:.1f}%")

    img1, img2 = st.columns(2)
    with img1:
        st.image(str(REPORTS_DIR / "confusion_matrix.png"), use_container_width=True)
    with img2:
        st.image(str(REPORTS_DIR / "roc_curve.png"), use_container_width=True)

    st.markdown("**Global SHAP feature importance**")
    st.image(str(REPORTS_DIR / "feature_importance.png"), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 4 -- About
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("About FinClarity")
    st.markdown(
        """
FinClarity predicts loan eligibility from a real, non-synthetic dataset of 10,000 LendingClub
loans (`loans_full_schema`, distributed via the `openintro` R package / Rdatasets) and explains
every prediction with SHAP.

**Target definition.** LendingClub's own risk grade A/B/C ("prime") is treated as *Eligible*;
D–G ("sub-prime") is treated as *Declined* under a stricter, prime-only policy. This is a
deliberate policy choice, not "did this loan default" — that outcome is heavily censored in
this snapshot.

**Leakage removed.** Fourteen columns that either define the target directly (`grade`,
`sub_grade`) or are only knowable after LendingClub's underwriting decision or the loan's
performance (`interest_rate`, `loan_status`, `balance`, `paid_*`, etc.) were identified and
dropped before training.

**Models compared.** Logistic Regression (linear baseline), an SVM with an RBF kernel
(margin-based / kernelized), and a Random Forest (tree ensemble) — one representative of
each major supervised-learning family, selected by 5-fold cross-validated macro-F1 rather
than accuracy, because 81.5% of the dataset is "eligible." All three were also independently
scored on the held-out test set to confirm the ranking — see the **Model Performance** tab
for the full side-by-side comparison, including the cases where the runner-up's raw accuracy
was actually higher.

**Why only one model is live.** Training and comparing all three is a one-time step done
offline (`src/train.py`); only the winning model is serialized and loaded by this app, which
is standard practice — a deployed system ships the one model it selected, not a live
ensemble of every candidate it considered. The comparison that justified the selection is
fully reproducible from the committed source and is not hidden: it is on the Model
Performance tab in full.

**Disclaimer.** This is an academic project for CA–INT395 (Supervised Learning). It is not a
real lending product, has not been audited for fairness, and should not be used to make an
actual credit decision about a real person.
        """
    )
    st.markdown("---")
    st.markdown("**Submitted by** Bryn Charuma (12302639) · Tanaka Owen Takaindisa (12402464)")
    st.markdown("**Under the guidance of** Dr Abhishek (32884)")
    st.caption("School of Computing & Artificial Intelligence, Lovely Professional University")

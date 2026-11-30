"""
Data preparation for FinClarity.

Dataset: `loans_full_schema` — 10,000 real LendingClub loans (2018 vintage),
distributed via the `openintro` R package and mirrored as CSV on the
Rdatasets project (github.com/vincentarelbundock/Rdatasets). Real,
non-synthetic loan records with full applicant financial profiles.

Target definition
------------------
LendingClub assigns every originated loan a risk grade (A best .. G worst)
based on the applicant's financial profile at the time of application. We
treat grades A/B/C ("prime") as *eligible* and D/E/F/G ("sub-prime") as
*declined under a stricter prime-only policy*. This is a deliberate policy
choice we state plainly in the README — it is NOT the same as "did this
loan actually default", which this dataset can't answer reliably (99%+ of
loans are still "Current" at the snapshot date, i.e. heavily censored).

Leakage columns dropped (all either define the target, are only known
*after* LendingClub's own underwriting decision, or are only known *after*
loan performance has played out):

    grade, sub_grade              -> these ARE the target
    interest_rate, installment    -> priced directly from grade
    loan_status                   -> post-origination repayment outcome
    balance, paid_total,
    paid_principal, paid_interest,
    paid_late_fees                -> post-origination outcomes
    initial_listing_status,
    disbursement_method            -> operational/post-decision fields
    rownames, emp_title            -> identifier / free text, not modeled
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "loans_full_schema.csv"

LEAKAGE_COLUMNS = [
    "grade", "sub_grade", "interest_rate", "installment", "loan_status",
    "balance", "paid_total", "paid_principal", "paid_interest", "paid_late_fees",
    "initial_listing_status", "disbursement_method", "rownames", "emp_title",
    "issue_month", "earliest_credit_line",
]

# Columns with >80% missing (joint-application fields) — too sparse to impute
# meaningfully; the `application_type` field already tells us individual vs joint.
HIGH_MISSING_COLUMNS = [
    "annual_income_joint", "verification_income_joint", "debt_to_income_joint",
]

NUMERIC_IMPUTE_MEDIAN = [
    "debt_to_income", "months_since_last_credit_inquiry", "emp_length",
]

# "months since X" columns where NaN means "never happened" -> large sentinel
# + a binary flag so the model can tell "no history of this" apart from "this
# happened a long time ago".
SENTINEL_COLUMNS = ["months_since_last_delinq", "months_since_90d_late"]
SENTINEL_VALUE = 999

CATEGORICAL_COLUMNS = [
    "homeownership", "verified_income", "loan_purpose", "application_type",
    "term", "state",
]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def build_target(df: pd.DataFrame) -> pd.Series:
    """1 = eligible (prime grade A/B/C), 0 = declined under stricter policy (D-G)."""
    return df["grade"].isin(["A", "B", "C"]).astype(int)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Credit utilization ratio (guard against div-by-zero)
    df["credit_utilization"] = np.where(
        df["total_credit_limit"] > 0,
        df["total_credit_utilized"] / df["total_credit_limit"],
        0.0,
    )

    # Requested-loan affordability signal: estimated monthly payment (principal-only
    # amortization proxy, since interest_rate is a dropped leakage column) divided by
    # monthly income. Without this, the model only ever sees general creditworthiness
    # (debt_to_income on EXISTING debt, utilization, etc.) and has no signal for
    # whether this specific applicant can plausibly afford THIS specific requested
    # loan. Clipped to [0, 2.0] (i.e. up to 200% of monthly income) so the rare
    # near-zero-income outliers don't distort StandardScaler's fit for the linear/
    # kernel candidates -- 99.9% of real applications fall under a ratio of 1.0, so
    # the clip only affects pathological cases, not normal variation. Random Forest
    # is insensitive to the clip either way.
    monthly_payment_est = df["loan_amount"] / df["term"]
    df["payment_to_income"] = np.where(
        df["annual_income"] > 0,
        np.clip(monthly_payment_est / (df["annual_income"] / 12), 0, 2.0),
        2.0,  # zero/invalid income -> treat as maximally unaffordable (clip ceiling)
    )

    # Sentinel-impute "months since X" columns + add has-history flags
    for col in SENTINEL_COLUMNS:
        flag_col = f"has_{col}"
        df[flag_col] = df[col].notna().astype(int)
        df[col] = df[col].fillna(SENTINEL_VALUE)

    # Median-impute a few mildly-missing numeric columns
    for col in NUMERIC_IMPUTE_MEDIAN:
        df[col] = df[col].fillna(df[col].median())

    # Drop high-missing joint-application columns and leakage columns
    drop_cols = [c for c in HIGH_MISSING_COLUMNS + LEAKAGE_COLUMNS if c in df.columns]
    df = df.drop(columns=drop_cols)

    return df


def load_clean_data():
    """Returns (X, y, feature_columns, raw_df_aligned) ready for modeling.

    X is one-hot encoded for categoricals; feature_columns records the final
    column order so the Streamlit app can build a matching row at inference
    time.
    """
    raw = load_raw()
    y = build_target(raw)
    engineered = engineer_features(raw)

    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in engineered.columns]
    X = pd.get_dummies(engineered, columns=cat_cols, drop_first=False)

    # Any remaining NaNs (shouldn't be many) -> 0, a safe default for count-like fields
    X = X.fillna(0)

    feature_columns = list(X.columns)
    return X, y, feature_columns, raw


if __name__ == "__main__":
    X, y, cols, raw = load_clean_data()
    print(f"Rows: {len(X)}, Features: {len(cols)}")
    print(f"Eligible (prime A/B/C): {y.sum()} ({y.mean():.1%})")
    print(f"Declined under stricter policy (D-G): {(1 - y).sum()} ({(1 - y.mean()):.1%})")

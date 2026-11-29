"""
Train and evaluate supervised learning models for FinClarity.

Compares a Logistic Regression baseline against XGBoost and Random Forest
(both class-imbalance-aware) on the "prime eligibility" target defined in
prepare_data.py, picks the best by cross-validated macro-F1, evaluates on a
held-out test set, and saves everything the Streamlit app needs:

    models/model.pkl              fitted best model
    models/scaler.pkl             StandardScaler (used for logistic regression;
                                   saved regardless so app.py always has one)
    models/feature_columns.pkl    exact column order the model expects
    models/model_kind.pkl         "linear" or "tree" (tells app.py which SHAP
                                   explainer to use)
    reports/metrics.json          CV + held-out metrics for all candidates
    reports/confusion_matrix.png
    reports/roc_curve.png
    reports/feature_importance.png
    reports/sample_explanations.json   SHAP top-factors for a handful of
                                        approved + declined test-set cases
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from prepare_data import load_clean_data

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def build_candidates(scale_pos_weight: float):
    return {
        "logistic_regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


MODEL_KIND = {
    "logistic_regression": "linear",
    "random_forest": "tree",
    "xgboost": "tree",
}


def positive_class_shap(sv):
    """Normalize SHAP output across shap versions/model types to a 2D
    (n_samples, n_features) array of SHAP values for the positive class (1)."""
    if isinstance(sv, list):
        return sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        # (n_samples, n_features, n_classes)
        return sv[:, :, 1]
    return sv  # already (n_samples, n_features) -- single-output model


def top_factors_for_row(explainer, model_kind, x_row, feature_names, n=5):
    """Return the top-n |SHAP value| features for one row, as plain-language deltas."""
    raw_sv = explainer.shap_values(x_row.reshape(1, -1))
    sv = positive_class_shap(raw_sv)[0]
    order = np.argsort(-np.abs(sv))[:n]
    factors = []
    for i in order:
        factors.append(
            {
                "feature": feature_names[i],
                "value": float(x_row[i]),
                "shap": float(sv[i]),
                "direction": "increases eligibility" if sv[i] > 0 else "decreases eligibility",
            }
        )
    return factors


def main():
    t0 = time.time()
    X, y, feature_columns, raw = load_clean_data()
    print(f"Loaded {X.shape[0]} loans x {X.shape[1]} features "
          f"({y.sum()} eligible / {(1 - y).sum()} declined)")

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y.values, test_size=0.2, stratify=y.values, random_state=RANDOM_STATE
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # XGBoost's scale_pos_weight follows count(negative=0)/count(positive=1).
    # Our minority class is 0 (declined); this ratio naturally down-weights
    # the already-majority positive (eligible) class relative to it.
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates(scale_pos_weight)

    cv_results = {}
    for name, model in candidates.items():
        print(f"Cross-validating {name}...", flush=True)
        Xtr = X_train_s if MODEL_KIND[name] == "linear" else X_train
        scores = cross_val_score(model, Xtr, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        cv_results[name] = {"mean_f1_macro": float(scores.mean()), "std_f1_macro": float(scores.std())}
        print(f"  {name:22s} CV macro-F1 = {scores.mean():.3f} +/- {scores.std():.3f}", flush=True)

    best_name = max(cv_results, key=lambda n: cv_results[n]["mean_f1_macro"])
    best_kind = MODEL_KIND[best_name]
    best_model = candidates[best_name]
    print(f"Best model by CV macro-F1: {best_name} ({best_kind})")

    Xtr_fit = X_train_s if best_kind == "linear" else X_train
    Xte_fit = X_test_s if best_kind == "linear" else X_test
    best_model.fit(Xtr_fit, y_train)
    y_pred = best_model.predict(Xte_fit)
    y_prob = best_model.predict_proba(Xte_fit)[:, 1]

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_eligible": float(precision_score(y_test, y_pred, pos_label=1)),
        "recall_eligible": float(recall_score(y_test, y_pred, pos_label=1)),
        "precision_declined": float(precision_score(y_test, y_pred, pos_label=0)),
        "recall_declined": float(recall_score(y_test, y_pred, pos_label=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    print("Held-out test metrics:", json.dumps(test_metrics, indent=2))
    print(classification_report(y_test, y_pred, target_names=["Declined", "Eligible"]))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Declined", "Eligible"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name=best_name)
    ax.set_title("ROC curve — held-out test set")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    # ---- SHAP: global feature importance (on a subsample, for speed) +
    # per-sample explanations ----
    print("Computing SHAP values...", flush=True)
    rng = np.random.RandomState(RANDOM_STATE)
    sample_n = min(80, X_test.shape[0])
    sample_idx = rng.choice(X_test.shape[0], size=sample_n, replace=False)

    if best_kind == "tree":
        explainer = shap.TreeExplainer(best_model)
        sv_sample = explainer.shap_values(X_test[sample_idx])
        sv_for_plot = positive_class_shap(sv_sample)
    else:
        bg = shap.utils.sample(Xtr_fit, 100, random_state=RANDOM_STATE)
        explainer = shap.LinearExplainer(best_model, bg)
        sv_for_plot = positive_class_shap(explainer.shap_values(Xte_fit[sample_idx]))
    print("SHAP values computed.", flush=True)

    mean_abs_shap = np.abs(sv_for_plot).mean(axis=0)
    order = np.argsort(-mean_abs_shap)[:15]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(
        [feature_columns[i] for i in order][::-1],
        mean_abs_shap[order][::-1],
        color="#2563eb",
    )
    ax.set_xlabel("Mean |SHAP value| (avg. impact on eligibility decision)")
    ax.set_title("Top 15 factors driving eligibility decisions")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Sample explanations: a few correctly-predicted eligible + declined cases
    eligible_idx = np.where((y_test == 1) & (y_pred == 1))[0][:3]
    declined_idx = np.where((y_test == 0) & (y_pred == 0))[0][:3]
    samples = []
    for idx in list(eligible_idx) + list(declined_idx):
        row = Xte_fit[idx]
        raw_row = X_test[idx]  # unscaled, for human-readable values
        factors = top_factors_for_row(explainer, best_kind, row, feature_columns)
        # overwrite the 'value' with the unscaled version for readability
        for f in factors:
            f["value"] = float(raw_row[feature_columns.index(f["feature"])])
        samples.append(
            {
                "true_label": "Eligible" if y_test[idx] == 1 else "Declined",
                "predicted_label": "Eligible" if y_pred[idx] == 1 else "Declined",
                "probability_eligible": float(y_prob[idx]),
                "top_factors": factors,
            }
        )

    with open(REPORTS_DIR / "sample_explanations.json", "w") as f:
        json.dump(samples, f, indent=2)

    joblib.dump(best_model, MODELS_DIR / "model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.pkl")
    joblib.dump(best_kind, MODELS_DIR / "model_kind.pkl")

    report = {
        "best_model": best_name,
        "model_kind": best_kind,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X.shape[1]),
        "class_balance": {"eligible": int(y.sum()), "declined": int((1 - y).sum())},
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Done in {time.time() - t0:.1f}s. Artifacts written to {MODELS_DIR} and {REPORTS_DIR}")


if __name__ == "__main__":
    main()

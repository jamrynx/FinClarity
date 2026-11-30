# Roadmap

## Done

- [x] Sourced a real, non-synthetic dataset (`loans_full_schema`, 10,000 LendingClub loans)
- [x] Identified and removed 14 leakage columns + 3 high-missing joint-application columns
- [x] Feature engineering: credit_utilization + payment_to_income ratios, sentinel + has-history flags, one-hot encoding (107 features)
- [x] Trained and compared 3 supervised classifiers spanning linear / kernel / tree-ensemble families:
      Logistic Regression, SVM (RBF), Random Forest
- [x] Selected by 5-fold cross-validated macro-F1 (imbalance-aware), confirmed on a held-out test set
- [x] Built a SHAP explanation layer (TreeExplainer / LinearExplainer / KernelExplainer depending on model kind)
- [x] Built a 4-tab Streamlit app: Check Eligibility, Sample Decisions, Model Performance, About
- [x] Added a deterministic affordability guardrail (declines outright if the requested loan's payment
      would exceed 50% of monthly income) on top of the model, after testing found the model alone cannot
      reliably judge applicants whose training data essentially never includes such extreme cases
- [x] Packaged for deployment (`requirements.txt`, `Dockerfile`, `.streamlit/config.toml`)
- [x] Project report (LPU format), presentation deck, and IEEE-format paper

## In progress

- [ ] Deploy to Streamlit Community Cloud and link the live URL in the report/README

## Future work

- [ ] Improve declined-class recall (currently 49.5%) — cost-sensitive thresholds or a
      human-in-the-loop review step for borderline probabilities
- [ ] Fairness audit of outcomes across protected applicant characteristics before any real deployment
- [ ] Empirically tune the affordability guardrail threshold as more extreme-case data becomes available
- [ ] Periodic retraining as lending standards and the credit environment shift
- [ ] Deployment hardening — authentication and request logging before accepting real applicant data

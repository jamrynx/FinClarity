# CA1 Roadmap — FinClarity & SeafloorSonar

Both projects share a CA1 deadline, so this lays them out side by side in relative weeks (**W1 = this week**). Tell me the actual due date and I'll convert these into calendar dates.

## Week-by-week

| Week | FinClarity (this repo) | SeafloorSonar (#1-adjacent) |
|---|---|---|
| **W1** | ✅ Done: real dataset sourced (`loans_full_schema`, 10k real LendingClub loans), leakage columns identified & removed, target defined (prime A/B/C vs. sub-prime D-G), 3 models trained & compared (Random Forest won, 79% acc / 0.80 ROC-AUC / macro-F1 0.67), SHAP explanations wired in, Streamlit UI built and smoke-tested, Dockerfile + README written | ✅ Done (see that repo's own ROADMAP.md) |
| **W2** | Push to GitHub, deploy to Streamlit Community Cloud, test the live link end-to-end | Push to GitHub, deploy |
| **W3** | Polish UI copy, add 2–3 screenshots to README, write the report section on *why macro-F1 not accuracy* and the leakage columns you removed (this is usually the highest-marks paragraph in the whole write-up) | Polish UI, screenshots, report |
| **W4 (buffer)** | Dry-run the demo exactly as you'll present it; have 2-3 sample profiles memorized (one clearly strong, one clearly weak, one borderline) to show live | Dry-run demo |
| **Due date** | Submit repo link (deployed + GitHub) | Submit repo link (deployed + GitHub) |

## Status snapshot — FinClarity (as of this session)

- [x] Real dataset sourced (`loans_full_schema`, openintro/Rdatasets, 10,000 real loans)
- [x] Leakage columns identified and documented (grade, sub_grade, interest_rate, installment, loan_status, balance, paid_*, operational fields)
- [x] Target defined and justified (prime A/B/C = eligible, D-G = declined under stricter policy) — explicitly NOT framed as default prediction
- [x] 3 supervised models trained & compared via cross-validated macro-F1 (Logistic Regression, Random Forest, XGBoost)
- [x] Class imbalance handled (class_weight="balanced" / scale_pos_weight) and the resulting precision/recall trade-off surfaced, not hidden
- [x] SHAP explanations: global importance plot + per-prediction top factors, both live (form) and pre-computed (6 sample cases)
- [x] Streamlit UI built: check-eligibility form, sample-decisions tab, model-performance tab, about tab
- [x] App boots cleanly (verified with a headless smoke test); prediction path verified on a strong and a weak synthetic applicant
- [x] Dockerfile + requirements.txt + README with 3 deployment paths
- [ ] Pushed to GitHub
- [ ] Deployed (Streamlit Community Cloud / HF Spaces / Docker host)
- [ ] Screenshots added to README
- [ ] Report/write-up finalized

## If your deadline is tight

Deploying is a 10-minute task once a repo is pushed (Streamlit Community Cloud just needs a GitHub login + a few clicks). Spend the saved time on the report's leakage/metric-choice sections — that's where the course is actually grading judgment, not code.

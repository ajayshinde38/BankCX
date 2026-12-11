# BankCX Implementation Tracker

**Baseline Commit:** `ecb625e6d6a2d12208fe61a412cf656fc390498c`  
**Current Snapshot Version:** `3091e179928fdce4`  
**Tracking Rule:** Updated after completion of each execution phase. No changes pushed to GitHub or redeployed to Vercel without explicit user approval.

| Phase | Name | Status | Key Deliverables & Verification |
|---|---|---|---|
| Phase 1 | Repository inspection and technical audit | Complete | Inspected all 44 baseline files, ran baseline verification checks, and created `PROJECT_AUDIT.md`. |
| Phase 2 | Verify submitted resume claims | Complete | Verified all 5 BankCX resume statements against baseline `ecb625e` with line numbers, test outputs, and caveats in `docs/interview-preparation/10_RESUME_VERIFICATION.md`. |
| Phase 3 | Generate baseline interview documentation | Complete | Created all 10 baseline interview documents (`01`–`10`) grounded in `ecb625e`. |
| Phase 4 | Fix identified bugs and validate models | Complete | Fixed `api.py` error masking, `export_snapshot.py` binary classifier/DecisionTree/temp cleanup, `warehouse.py` dtypes/logging, `publish_sql.py` SQL columns, JS whitespace & dynamic cluster palette, and ruff checks. |
| Phase 5 | Improve data engineering and ML functionality | Complete | Added demographics, tenure, credit score, credit card activity, correlated point-in-time transactions & complaints (`r = -0.59`), 4 churn models (LR, Decision Tree, RF, GB), ECE/calibration, K-Means `k=2..7` + RFM + PCA, incremental reconciliation & outliers, 10 SQL queries, and Matplotlib/Seaborn figures (`docs/figures/`). |
| Phase 6 | Implement optional advanced NLP and MLOps capabilities | Complete | Expanded complaint corpus with 653 held-out phrasing tests across 4 NLP models (`TF-IDF + LR` 90.5% category / 86.7% sentiment), SQL-grounded AI Assistant (`assistant.py`) with read-only SQL guardrails + optional LangChain hook, local `experiments.json` + MLflow, expanded FastAPI endpoints & monitoring. |
| Phase 7 | Improve UI/UX while maintaining deployment compatibility | Complete | Redesigned `public/` (Vercel) and `app.py` + `advanced_views.py` (Streamlit) to Deep Navy / White / Slate / Blue enterprise styling across all 11 functional screens. |
| Phase 8 | Execute tests and update technical documentation | Complete | Passed `ruff check .`, `pytest -v` (9/9), `node verify.cjs`, `docker compose config -q`, and updated `README.md` + `docs/*`. |
| Phase 9 | Verify Vercel build compatibility | Complete | Verified `vercel.json`, `.vercelignore`, static HTTP 200 serving across `public/` (`snapshot.js` 8.30 MB / ~935 KB gzipped), and `< 1e-10` browser JS inference parity. |
| Phase 10 | Update interview docs (retaining baseline record) | Complete | Updated `docs/interview-preparation/` (`01`–`10`, 170 Q&As, 3 mock interviews) to match the upgraded platform while explicitly preserving the baseline `ecb625e` record. |

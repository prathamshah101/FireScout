# FireScout final analysis

All prior training/evaluation is preserved; no new model fitting or downloads. Existing environment/data/checkpoints are reused in place. Reports are `FINAL_ANALYSIS_REPORT.md`, `MODEL_INPUTS_AND_ARCHITECTURE.md`, `DASHBOARD_VERIFICATION.md`, `PRESENTATION_FINDINGS.md`, `DEMO_GUIDE.md` and `PRESENTATION_QA.md`. Numerical outputs: `results/`; slide PNG/SVGs and historical examples: `figures/`; necessary per-scenario probabilities/selections and sensitivity arrays: `cache/`. Source dashboard backups: `backups/`.

Execute/resume all remaining stages from PowerShell:
```powershell
Set-Location '<PROJECT_ROOT>'
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final_analysis/scripts/run.py
```
The pipeline reuses completion markers. A new run has a40-minute bound; if genuinely interrupted at the limit, add `--resume-minutes 15`for an explicit extra window. Existing complete results are never rerun. Source stages are analyze/present/verify/appcheck/sensitivity/documents. A crashed stage resumes from per-map caches. No training script is called.

Launch the updated existing dashboard:
```powershell
& ./.venv/Scripts/python.exe -m streamlit run ./wildfire/firescout_final/dashboard/app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
```
URL: http://127.0.0.1:8503. If an older server with file watching disabled is still running, stop that server and restart with the command above; reloading a browser cannot replace Python modules already loaded by that server.

Use presentation presetAwith Final spatial model and its saved controls, as detailed in DEMO_GUIDE. All example selection is retrospective and not an unbiased performance estimate. No original fire counts are added to inference features. All probability maps share 0–1 scale. AppTest/numerical checks are reproducible by the pipeline; live browser inspection is recorded separately.

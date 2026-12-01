# FireScout final development status

## Completed
- Entire pilot preserved: 2,398 inventoried files and 66 critical hashes verified; critical snapshot in pilot_snapshot.
- Expanded NDWS cache: 9,365 physical original maps, 9,184 unique eligible; first existing chunk reused, four additional chunks downloaded with CRC verification.
- Protected splits: 6,000 forecast fitting, 3,000 disjoint acquisition supervision, 766/200/199 validation, 599 fresh test maps. Manifest and provenance saved.
- Stronger 77,745-parameter forecaster trained on CPU (36.0 minutes); best validation AP 0.235135, epoch 11.
- 370,359 candidate supervision examples from 9,000 states; label generation 60.7 minutes, with per-map resume caches.
- Spatial 78,465-parameter acquisition network trained (20.4 minutes); matched-data pooled and linear controls fitted.
- Validation protocol frozen before all 599 fresh-test maps / 1,797 scenarios; all strategies and budgets evaluated; primary and exploratory statistical intervals saved.
- Actual CPU efficiency benchmark finished; pipeline 152.7 minutes, peak process-tree RSS 2,311 MiB (shared pages may double-count).
- Dashboard foundation and final-model integration complete; both model bundles passed initial-forecast / three-strategy / equal-cost app tests.
- Scientific checks passed: split separation, fresh test, exact budgets, 0/50/100% visibility boundaries, teacher identity and preserved pilot.
- Final report, architecture/workflow diagrams, graphs, five representative held-out visualizations and demo walkthrough generated.

## Actual conclusion
At the validation-selected 20% recovery budget, spatial global AP 0.285063 versus proximity 0.280469: +0.459 absolute percentage points, 95% map-bootstrap interval +0.149 to +0.799 points. The 2-point target was not met. Against uncertainty the exploratory difference is +0.192 points, interval crosses zero; linear utility has a higher test point estimate. Macro AP does not demonstrate a primary improvement. All outcomes are retained.

## Current jobs and remaining work
No training or evaluation job remains active. The local dashboard is intentionally left running on http://127.0.0.1:8503. Final browser/screenshot QA passed and is recorded in results/browser_verification.json. Desktop and narrow-screen layouts were checked, and temporary viewport changes were reset. No further model tuning on this final test set is authorized by the methodology.

## Run / recover
See README.md for exact PowerShell commands, stage guards and prerequisites. From the exploration root:
```powershell
& ./.venv/Scripts/python.exe -m streamlit run ./wildfire/firescout_final/dashboard/app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
& ./.venv/Scripts/python.exe ./wildfire/firescout_final/scripts/verify_final.py
& ./.venv/Scripts/python.exe ./wildfire/firescout_final/scripts/verify_dashboard.py
& ./.venv/Scripts/python.exe ./wildfire/firescout_final/scripts/finalize.py
```
The completed orchestrator skips saved stages. To resume a genuinely interrupted stage inside the original budget, use train_all.py without arguments; explicitly use --resume-hours 2 only to allocate a new bounded window. No new downloads/installations or retraining are necessary for the presentation.

## Current machine-readable job

```json
{
  "stage": "completed",
  "detail": "Final models/evaluation complete",
  "updated_unix": 1795992078.4070818,
  "pid": 33660
}
```

Resume: `& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final/scripts/train_all.py --resume-hours 2`

# FireScout feasibility pilot

All new artifacts are isolated in this directory. Existing wildfire/audio experiments,
downloaded references, datasets and the Python environment are preserved.

## Run or resume (Windows PowerShell)

```powershell
Set-Location '<PROJECT_ROOT>'
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/run.py
```

The initial pilot has a persistent60-minute deadline. It does not automatically grant
another compute window. If it stopped and you explicitly choose to resume:

```powershell
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/run.py --resume-minutes 30 *> ./wildfire/active_sensing/resume.log
& ./.venv/Scripts/python.exe ./wildfire/active_sensing/verify.py
& ./.venv/Scripts/python.exe ./wildfire/active_sensing/report.py
```

Completed data caches, model epochs, label maps and evaluation maps are skipped/reused.
An interrupted epoch resumes from the last saved epoch. Completed training is not repeated.
Stages can also run independently:

```powershell
& ./.venv/Scripts/python.exe ./wildfire/active_sensing/audit.py
& ./.venv/Scripts/python.exe ./wildfire/active_sensing/verify.py
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/train_forecaster.py
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/acquisition.py diagnostic
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/acquisition.py labels
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/acquisition.py train
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/evaluate.py validation
& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/evaluate.py test
& ./.venv/Scripts/python.exe ./wildfire/active_sensing/report.py
```

Do not launch overlapping copies of a stage. Do not reset the deadline unless you want
additional local computation. The datasets are existing local Zarr/ZIP stores; no new
download or dependency installation is required.

## Key outputs

- audit.json / data/*sample_audit.json: physical chunk coverage, missingness, fire/growth,
  duplicates and coordinate metadata.
- splits.json: actual original-map assignments; normalization.json: forecaster-train-only fit.
- forecaster_best.pt / forecaster_latest.pt / forecaster_history.json / calibration.json.
- restoration_diagnostic.json: random/full restoration and independent candidate oracle checks.
- labels/train and labels/eval: compact per-original-map pooled features and marginal utilities;
  matching JSON contains exact mask seeds and any pre-restoration conditions.
- utility_best.pt / utility_latest.pt / utility_history.json; linear_utility.npz.
- *_label_summary.json: original maps, scenarios, correlated candidate examples and gain distribution.
- selection.json: frozen validation-selected budget, baseline and combination weight.
- evaluation/test: per-original-map metrics and compact score histograms; no duplicated full images.
- metrics.csv / test_summary.json / confidence_intervals.json: held-out results.
- figures/: representative real forecasts/acquisitions and aggregate plots.
- runtime.json: sampled memory and compute status; REPORT.md: measured feasibility verdict.

## Scientific scope

Daily satellite-derived active-fire observations, not continuous trajectories. Masks simulate
visibility loss; they are not historical cloud masks. Observation recovery is retrospective
access to originally known pixels, not real drone sensing. Natural unknowns are never revealed.
Geographical pixel coverage is a simplified cost, with no flight/battery/travel constraints.

The forecaster and utility network are original pilot implementations. NDWS, Zarr mirror,
existing reference code and standard libraries retain their original ownership/licenses.
See DATA_PROVENANCE.md, audit.json and the prior ../../provenance.json.

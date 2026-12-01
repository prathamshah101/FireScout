# FireScout final project

Learned observation acquisition for next-day wildfire forecasting under limited visibility and equal observation budgets. This directory is the final implementation; `../active_sensing` is the preserved, runnable pilot. The final models reuse our pilot code and weights, not an externally pretrained wildfire model.

## Run the presentation dashboard

Use PowerShell, with the existing environment (no dependency installation required):

```powershell
Set-Location '<PROJECT_ROOT>'
& ./.venv/Scripts/python.exe -m streamlit run ./wildfire/firescout_final/dashboard/app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
```

Open [FireScout](http://127.0.0.1:8503). Select **Final spatial model** in the sidebar for final predictions. The preserved pilot remains available. The live lab uses previously inspected development examples, clearly separate from the fresh final-test aggregate results.

## Saved evidence

- `REPORT.md`: final scientific findings, limitations and conclusions.
- `results/metrics.csv`: all strategies/budgets and secondary metrics.
- `results/confidence_intervals.json`: frozen primary comparison and map bootstrap.
- `results/secondary_global_intervals.json`: explicitly exploratory extra comparisons.
- `results/efficiency*.csv`, `results/efficiency_metadata.json`: actual warm CPU timing and memory measurements.
- `results/figures`, `results/screenshots`: presentation figures and dashboard screenshots.
- `checkpoints`: final best/latest forecaster, spatial model, pooled control and linear model.
- `data/splits.json`, `data/source_manifest.json`, `data/audit.json`: provenance, original-map identities and protected roles.
- `STATUS.md`, `current_job.json`, `job_events.jsonl`: progress and recoverable state.
- `ARCHITECTURES.md`, `diagrams`: model and workflow diagrams.
- `DEMO_WALKTHROUGH.md`: short presentation sequence.

## Reproduce or resume

Run these commands from the exploration root above. Existing artifacts are reused; the orchestrator skips completed stages. Never delete a completed evaluation or tune on the final test set.

```powershell
# Resume inside the original four-hour window, without extending it:
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final/scripts/train_all.py

# Only if intentionally allocating a new bounded window after interruption:
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final/scripts/train_all.py --resume-hours 2

# Read-only scientific checks; neither retrains nor changes pilot artifacts:
& ./.venv/Scripts/python.exe ./wildfire/firescout_final/scripts/verify_final.py
& ./.venv/Scripts/python.exe ./wildfire/firescout_final/scripts/verify_dashboard.py

# Rebuild report/figures from cached results (a few representative forecasts only):
& ./.venv/Scripts/python.exe ./wildfire/firescout_final/scripts/finalize.py
```

The stand-alone stages are `expand_data.py`, `prepare_final.py`, `train_forecaster.py`, `generate_labels.py`, `train_acquisition.py`, `evaluate_final.py`, and `benchmark.py`. Training saves latest optimizer state every epoch and selects best checkpoints using validation only. Labels and evaluation cache each completed original map. Resume uses the same teacher checkpoint; labels from different teachers cannot be mixed. An interrupted epoch is replayed from its last complete checkpoint, not claimed as extra independent data.

`expand_data.py` is only necessary on a machine missing the expanded cache. It downloads selected compressed ZIP members with HTTP ranges, verifies CRC, and reuses the original first chunk. It does not download the whole archive. `prepare_final.py` constructs original-map splits and train-only normalization; it preserves an existing split manifest. The fresh test has already been evaluated; future model changes require a new independent evaluation protocol.

## Environment and scope

Existing Windows CPU environment: Python, PyTorch CPU, NumPy, SciPy, scikit-learn, Zarr, matplotlib, pandas, Altair, Streamlit and psutil. Actual versions are recorded in `results/environment.json`. Torch uses four CPU threads. No GPU, paid service, third-party model download or new dependency installation was used for final training.

Keep the neighboring pilot and existing raw/memory-mapped datasets in place: final code deliberately reuses their audited loader/statistics utilities and eval/test arrays. This workspace is reproducible in the existing project, not a self-contained data redistribution. Dataset source/terms and third-party attribution are in `ATTRIBUTION.md`. No inferred latitude/longitude, real drone path or physically validated fire simulation is supplied.

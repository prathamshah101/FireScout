# FireScout Phase 2

This separate workspace investigates frozen-linear plus spatial-neural residual observation acquisition. It reuses the final forecaster, datasets, candidate labels, exact-budget simulator, original spatial model and feature-matched MLP. Prior final/pilot code and the dashboard are preserved; nothing is downloaded or reinstalled.

## Single resumable execution

From PowerShell:

```powershell
Set-Location '<PROJECT_ROOT>'
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_phase2/scripts/run.py
```

The first launch allocates a 90-minute wall-clock window. Completed stage markers, per-epoch optimizer checkpoints and per-original-map evaluation caches are reused. A completed pipeline exits without changing its measured runtime. `STATUS.md`, `current_job.json`, `events.jsonl` and `results/*.log` record progress. The process can run independently of Codex.

If the initial window expires, explicitly allocate a new bounded window, preserving progress:

```powershell
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_phase2/scripts/run.py --resume-minutes 30
```

Do not delete completed evaluation or split manifests to obtain a different result. Once Phase 2 test results are seen, those maps are development evidence for any further research phase.

## Stages

1. `scripts/diagnose.py`: read-only prior results, engineered-feature comparison, score/label distributions, original CNN curves, oracle opportunity, original-file inventory, fresh official test reservation and nested original-map subsets.
2. `scripts/train.py`: three-fold map-grouped OOF Ridge anchors, ranking-only original spatial architecture, zero-initialized regression/ranking hybrids, selected-hybrid 25/50/100% learning curves and a second full-data seed. Latest checkpoints include optimizer/history; best checkpoints include model configuration. Initial linear-only hybrid is a valid validation fallback.
3. `scripts/evaluate.py select`: compare full-data controls on 64 fixed strategy-validation maps; select hybrid objective using normalized area under the AP–budget curve.
4. `scripts/evaluate.py validation`: evaluate nested subsets/replication and freeze the complete protocol. No test-based configuration selection.
5. `scripts/evaluate.py test`: evaluate 199 eligible untouched official test maps, all compared methods, three visibility variants and 5/10/20/30% missing-information recovery budgets. Fresh-map oracle counterfactuals are computed once and cached; training never regenerates old labels.
6. `scripts/analyze.py`: paired map bootstrap, subgroup counts, candidate correlations, signed oracle gaps, actual runtime/memory, learning curves, success/failure NPZ arrays, preservation checks and `PHASE2_REPORT.md`.

The exact number of reserved maps is authoritative in `data/splits.json`. “Original map” is the strongest available grouping: incident/date/geographic independence cannot be established from cached metadata.

## Outputs

- `PHASE2_REPORT.md`: measured answers to all research questions, with limitations.
- `results/feature_comparison.csv`, `diagnostics.json`: input and prior-model diagnosis.
- `checkpoints/*_best.pt`, `*_latest.pt`: selected and resumable models.
- `data/norm_*.npz`, `oof_*.npy`: subset-specific training normalizers/Ridge and grouped OOF predictions.
- `results/*_history.json`, `*_training.json`: epochs, selection, actual duration and parameters.
- `results/validation_metrics.csv`, `test_metrics.csv`, `test_aubc.csv`: downstream metrics and budget curves.
- `results/confidence_intervals.json`: primary and secondary paired bootstrap results.
- `results/per_scenario_metrics.csv`, `subgroups.csv`: all cases, costs, recovered fire pixels, correlations, overlap and predefined subgroup counts.
- `results/efficiency*.csv`, `efficiency_metadata.json`, `runtime.json`: actual CPU timing and process RSS.
- `results/figures`, `results/case_*.npz`: plots and arrays for later dashboard integration.
- `results/verification.json`: unchanged prior artifacts, fresh test, frozen selection and equal costs.

The existing presentation dashboard remains at http://127.0.0.1:8503 if its previously launched process is still running. Phase 2 deliberately does not modify it or integrate an unverified model.

## Scientific contracts

The primary comparison is the validation-selected hybrid versus existing linear at the fixed 20% recovery budget. All controls/budgets are reported. Model objective is selected with validation AUBC, not test AP. First seed is primary; the second is replication, not a test-selected replacement. Global AP includes negative-only maps and is exact for float16-rounded scores; macro AP is undefined for no-positive maps. Bootstrap clusters all three variants of each original map. Secondary intervals/subgroups are exploratory and unadjusted for multiplicity.

The hybrid has a frozen Ridge anchor plus a trainable CNN, engineered features, global spatial context and signed residual head. OOF splits group original maps. Huber predicts combined realized utility; sampled logistic ranking optimizes the combined score and ignores near-ties. Correction regularization is fixed. Epoch-zero linear fallback is retained. Forecast weights are never updated. Candidate features have no hidden current-fire or next-day label input.

Limits: synthetic masks and simulated surveys; no real drone routing or invented coordinates; 199-map holdout; no verified event independence; per-map teacher objectives differ from global AP; isolated candidate gains differ from joint acquisition; early stopping yields unequal achieved epochs. An oracle is privileged single-region ranking, not an optimal multi-region upper bound.

## Attribution

Our original Phase 2 implementation uses our preserved FireScout code (`../firescout_final`, `../active_sensing`) and standard PyTorch, NumPy, SciPy, scikit-learn, matplotlib, pandas and psutil. U-Net/CNN, Ridge, Huber, pairwise ranking and active sensing are established techniques, not claimed inventions. Dataset provenance and upstream terms are in the final project's `ATTRIBUTION.md` and `data/source_manifest.json`; no raw dataset is redistributed here. The existing Python environment and all checkpoints remain local; no paid APIs, new pretrained networks or GPU resources are used.

# Final analysis status — complete

Completed:
- Previous Phase2completion verified; no training/testing restart.
- Saved metrics and selected checkpoint fingerprints verified unchanged.
- Necessary20%scenario probability reconstruction:199maps /597scenarios /5principal methods;70.33seconds; maximum individual AP difference1.11e-16.
- Visibility, observed-size, joint, reliability, completely hidden-fire and paired-map-bootstrap analyses completed.
- Ten requested graph families saved as high-resolution PNG and SVG; five selected historical demo figures and exact configurations saved.
- Zero/full recovery, identical-input, budget, natural-unknown, label-mask and feature-signature checks passed.
- Five Streamlit demo workflows, mask state, regeneration and pilot fallback passed.
- Updated existing dashboard: exact seeds, clear model labels, retrospective filters, mask regeneration, progressive recovery maps and saved research results.
- Fixed24validation-scenario inference-only sensitivity completed in8.36seconds; no causal feature-importance claim.
- Six final reports, README, machine-readable metrics, model inventory, source backups and live browser screenshots saved.
- Final desktop/narrow browser verification passed; server intentionally running at http://127.0.0.1:8503.

Skipped deliberately:
- Independent entropy ablation: entropy depends deterministically on probability; tested together.
- Training, new architectures, extra datasets/labels, paid services/GPU, drone routing and forecaster replacement.
- Strong sparse-joint/incident-level/causal/age/operational claims: evidence is insufficient.

Unfinished required stages: none. No training or evaluation job remains active.

Execute/resume from the exploration root (completed stages exit without rerunning):
```powershell
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final_analysis/scripts/run.py
```
See README.md and DEMO_GUIDE.md for the exact dashboard launch command and all five preset configurations.

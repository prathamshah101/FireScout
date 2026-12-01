# Dashboard correctness and changes

Identified issues: ambiguous learned-model label; RNG convention differed from Phase 2 random; fixed seeds reused a cloud-like oval across maps; no controls for exact large experimental seeds or 0/100% recovery; presentation lacked retrospective visibility/size filters and measured case presets. These were addressed after numerical verification. Source backups: `backups/app.py`, `backups/engine.py`; UI extension: `../firescout_final/review_ui.py`.

Not bugs: fixed same-seed masks are deterministic; map-area obstruction need not hide active fire; acquiring fire/non-fire may worsen AP; full information need not be better for each sample. These behaviors remain visible.

Checkpoint identity: same final forecaster/normalization/calibration and spatial weights as Phase 2. Pilot has different weights/inputs and is labeled separately. Random is now `rng(seed).random(64)[candidate_ids]`; static priorities and exact pixel allocation match experiment. Explicit strategy names identify the final CNN, Ridge and frozen pilot MLP. Original trained checkpoints/results are unchanged.

Sanity checks: `results/numerical_verification.json` passed zero/full recovery, repeated inputs, natural unknown preservation, fixed target-valid mask, inference-feature signature review and all-five-demo exact selected-pixel matching. All probability errors≤1e-6; maximum observed demo error 2.68e-07. Recovery uses current-day source values, never next-day targets. Original counts/filter categories are retrospective only. Existing CNN inputs do not accept exact total original fire count.

`results/app_verification.json` passed all five presets, AP and recovery counts, mask stability when strategy/budget changes, seed regeneration and pilot fallback. Stale scene/comparison output is invalidated by model/example/visibility changes and budget/strategy changes as appropriate. Recommended presets reset exact controls; custom changes are marked as potentially changing the retrospective filter category.

The existing Streamlit framework, chart helper, backend, environment layers, wind glyphs, fixed-threshold error maps, pilot fallback and historical result access are retained. Added stages distinguish original data, synthetic missingness, initial forecast, priorities, actual recovered fire/non-fire and updated forecast. Colors distinguish natural unknown from artificial gaps. All probability maps share 0–1 scale. Results use saved tables/figures; interaction launches no aggregate evaluation/training.

Remaining limitations: categorical legends and wide result tables require scrolling on narrow screens; warm UI timings use cached context and differ from formal benchmark timings. Fire-front stress masks are privileged diagnostics and are excluded from aggregate claims. No real drone routing, coordinate registration, incident ages or physical missingness model. Live browser verification/screenshots are recorded in `results/browser_verification.json` when available; numerical/AppTest checks do not alone establish browser rendering.

## Final live verification

Native browser verification passed on the running local app after a restart: presetA reproduced initial AP0.5653and updated AP0.5838/0.9329/0.9329/0.9437for Random/Uncertainty/Linear/Spatial CNN, each surveying410pixels. Saved research graphs rendered; desktop and narrow layouts were inspected, legend clipping corrected, temporary viewport reset. Evidence: `results/browser_verification.json` and `figures/dashboard_*.jpg`. The server is intentionally left running on http://127.0.0.1:8503.

Supplementary sensitivity by visibility is saved in `results/sensitivity_by_visibility.csv`. These conditional24-case validation summaries remain descriptive, not causal importance. Regional obstruction has only four band orientations; different seeds may repeat a regional mask. Cloud-like masks provide more varied geometry. No claim of unique physical clouds is made.

Leakage safeguard: the privileged fire-front stress option is no longer offered in the validated presentation controls because its mask geometry depends on original hidden fire. Its original diagnostic code/results remain preserved offline; normal cloud/multiple/regional masks are independent of fire values. No inference claim uses that stress option.

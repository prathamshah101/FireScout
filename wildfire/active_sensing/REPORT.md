# FireScout feasibility: INCONCLUSIVE

## Decision from executed evidence

**INCONCLUSIVE.** At the validation-selected budget of5% of initially missing recoverable
pixels, learned acquisition changed next-day pixel AP by **+0.00247** versus the validation-selected
strongest heuristic (uncertainty), or **+1.33% relative**. Paired original-map bootstrap95% CI:
**[-0.00145,+0.00673]**. Newly active recall difference:+0.0062.
The test decision is not based on a rigid two-percentage-point rule. GO requires a positive
paired interval and no more than1 absolute percentage point deterioration in new-fire recall;
the actual magnitude/cost tradeoff is reported for review. INCONCLUSIVE is not a rejection of
forecast-driven observation acquisition. A negative tested architecture result does not prove
the broader research problem impossible.
The neural-versus-linear utility AP difference is+0.00138. A result that does
not exceed the linear point estimate is not labeled GO for added neural value, even when
it improves on conventional observation heuristics.

## Data and separation of fitting roles

Local physical coverage: train1873 of14979 declared,
official validation1877, official test1689.
Every spatial chunk needed for each used row was checked before reading. Unavailable chunks
and their fill values were never treated as genuine maps. Audit includes missing environmental
values, natural unknown fire pixels, active/growth counts, fire-size/growth quantiles, exact
full-map duplicates and repeated fire-mask pairs. These are in `audit.json` and `data/*sample_audit.json`.

Forecaster fitting:1500 original maps; disjoint acquisition fitting
pool:357. The forecaster did not fit those acquisition-label maps.
This held-out official-training allocation avoids in-sample utility-label memorization without
the cost of multiple out-of-fold forecasters. All eligible unique local training maps are
assigned to one of these roles. The forecaster uses all11 environment variables, current fire,
and explicit observation validity (13 channels). Natural unknowns remain unknown.

Validation roles are disjoint:768 forecaster/checkpoint/calibration maps,96 acquisition-validation
maps,96 strategy-selection maps. Official partitions are preserved. Independent testing uses
600 original official-test maps, each with3 visibility scenarios;
the previously inspected first256 test indices are excluded. Exact duplicate full maps were
removed across roles/partitions. Numerical time/x/y row/grid indices are not incident/date/
geolocation metadata. Event-level independence cannot be established; even original maps
may be correlated crops of the same incident. No600-independent-wildfires claim is made.

## Actual training and supervision

Forecaster:Two-level U-Net13->12->24->32 bottleneck; bilinear skip decoding24->12; GroupNorm/ReLU;1 next-day logit; **49,705 parameters**. Fitting time
750.7 s, best epoch20;24 epochs executed.
Loss:BCE positive weight10 +.3 Dice; newly active positive BCE weight1.25; unknown targets ignored. Dynamic independent cloud/multiple/regional masks span0/25/50/75/100%.
Environmental normalization uses forecaster-training maps only; missing environmental entries
are mean-imputed, not removed. Unknown targets are excluded from both BCE and Dice.
The model is not the old11,313 parameter CNN. No auxiliary reconstruction head was added.

Acquisition supervision actually generated:357 original maps,
1785 scenarios and **64,454 candidate-region examples**.
Validation labels:96 maps/11,809 candidates.
Training maps with a positive candidate gain:357.
Utility fractions:negative0.432, near-zero0.015,
positive0.553, with1 e-6 near-zero tolerance. Raw negative utilities
are retained. Counts represent correlated augmentations, not independent incidents.

Every candidate starts from the same original incomplete state. Target utility is initial
minus updated per-map class-balanced BCE (mean positive and mean negative losses, or the
single available class), on exactly the same naturally known tomorrow pixels. AP, IoU and
new-fire IoU/recall changes are also cached. No-positive maps still have a defined utility.
Candidate regions are8 x8; labels use batched frozen-forecaster inference. Caches store pooled
features/scalars rather than duplicated full-resolution inputs. Some training scenarios have
10/20% random pre-restoration to expose the model to sequential states.

Acquisition network:39 pooled nonleaking features ->64 ReLU ->32 ReLU ->1 signed utility; **4,673 parameters**;
training4.4 s. Loss:Huber utility regression plus.2 pairwise within-scenario ranking, weighted by true utility differences.
Inputs are only environmental/visible-fire/validity/initial-probability/entropy/geographical
pooled features and visible-fire distances. Circular wind features use sine/cosine. Hidden
true fire and tomorrow labels are excluded by the feature function signature and tests.
They are used only after a region is selected to simulate recovery or to score supervision.
The linear Ridge utility predictor is fitted on the same supervised examples and evaluated.

## Does observation acquisition have value?

On48 representative validation maps, mean full-restoration balanced-loss gain was
+0.083257; mean best independent candidate gain was
+0.117412, with positive candidates on
100.0% of maps. Mean within-map utility standard deviation:
0.030642. Mean independent single-region gains: random+0.000098,
risk-0.009502, entropy-0.007406. Oracle-minus-stronger-heuristic gain:
+0.124818, paired48 map bootstrap95% CI[+0.075334,+0.180576].
These single-region diagnostics have variable recoverable area; the primary comparison below
enforces exactly matched recovered-pixel costs. Complete per-map random, risk, entropy and oracle comparisons
are in `restoration_diagnostic.json`. Full information is a reference, not a mathematical
upper bound for an imperfect model. Oracle candidate selection is retrospective/nondeployable.

## Matched-cost held-out results

| Strategy | Pixel AP | AP gain vs no acquisition | IoU | Newly active recall | Acquired % whole map |
|---|---:|---:|---:|---:|---:|
| none | 0.16643 | +0.00000 | 0.1414 | 0.2376 | 0.000 |
| random0 | 0.17056 | +0.00413 | 0.1454 | 0.2418 | 2.470 |
| random1 | 0.17187 | +0.00544 | 0.1466 | 0.2418 | 2.470 |
| random2 | 0.17298 | +0.00655 | 0.1468 | 0.2429 | 2.470 |
| proximity | 0.18352 | +0.01709 | 0.1567 | 0.2575 | 2.470 |
| risk | 0.18494 | +0.01851 | 0.1612 | 0.2576 | 2.470 |
| uncertainty | 0.18532 | +0.01889 | 0.1614 | 0.2580 | 2.470 |
| combined | 0.18532 | +0.01889 | 0.1614 | 0.2580 | 2.470 |
| linear | 0.18641 | +0.01998 | 0.1597 | 0.2649 | 2.470 |
| learned | 0.18779 | +0.02136 | 0.1611 | 0.2642 | 2.470 |
| learned_seed2 | 0.18820 | +0.02177 | 0.1612 | 0.2597 | 2.470 |
| oracle_loss | 0.23531 | +0.06888 | 0.1911 | 0.3261 | 2.470 |
| oracle_ap | 0.24420 | +0.07777 | 0.1963 | 0.3253 | 2.470 |
| full | 0.23435 | +0.06793 | 0.1954 | 0.3295 | 49.428 |
| outage | 0.07130 | -0.09513 | 0.0716 | 0.1466 | 0.000 |

No-acquisition/outage/full are references with different information availability. Full restores
all artificially hidden original observations, not naturally unknown ones. Oracle_loss ranks
retrospective balanced-loss gains; oracle_ap ranks retrospective one-step AP changes. Neither
is a deployable or globally optimal multi-step oracle. The learned-oracle AP gap at the
selected budget is+0.05641.

For every5/10/20% budget, all strategies restore exactly the same number of initially missing,
recoverable pixels in a scenario. The last selected block is deterministically truncated using
a state-fixed pixel order. Candidate blocks with fewer unknown pixels do not receive extra
cost allowance. Realized costs are saved. Random acquisition uses3 seeds. Proximity falls back
to predicted risk when no fire is visible. Combined risk/entropy weight and primary budget
were selected on strategy-validation data and frozen in `selection.json` before testing.
Static multi-block acquisition is scored with an actual joint forecast, not by adding single-block
utilities. Sequential evaluation is included only if the prespecified validation trigger passed:
False. If included, priorities/forecasts update after every reveal.

Global AP is pixel-level AP of float16-rounded scores, accumulated exactly for those scores
in compact histograms. A validation numerical-precision check found maximum per-map AP change
0.0088459 on8 maps compared with float32. All methods use the same rounding.
Float32 per-map AP is retained as a secondary metric. Maps with no positive tomorrow pixels
have undefined per-map AP and are excluded only from that macro statistic/CI; they remain
in global AP, loss, confusion, cost and the primary global bootstrap. No pixel-level bootstrap
or independent-candidate confidence interval is used. Global bootstrap resamples original maps,
carrying all3 obstruction variants together;500 replicates. Secondary macro-AP intervals use2000.
Unverified incident overlap limits confidence-interval interpretation.

IoU/precision/recall and newly active precision/recall/IoU are in `metrics.csv`. New-fire masks
always use originally known current non-fire and known tomorrow pixels, unchanged across strategies.
Obscured/visible-region metrics are also retained. Brier scores and validation affine-logit
calibration are recorded; predictive entropy is not epistemic uncertainty and calibration is
not guaranteed. Stratified small/large fire, growth, visible/no-visible-fire, missingness and
obstruction results are in `confidence_intervals.json`.
Near(<8 pixels), intermediate and far(>=24 pixels) independent-candidate reveal diagnostics
are in `regional_candidate_diagnostics.json`, with no-visible-fire states reported separately.

## Learning behavior, compute and limitations

Executed additional training curves/seeds:utility_maps25_training.json, utility_maps50_training.json, utility_scenarios1_training.json, utility_scenarios3_training.json, utility_seed2_training.json.
See histories/plots for convergence, data-size and scenario-size behavior. Acquisition data-size
curves use nested original-map subsets; more scenario labels do not add independent geography.
Scenario-count curves also change visibility/pre-restoration diversity, so they are descriptive
and do not isolate the causal effect of example count alone.
Optional forecaster curves use the same architecture, masks, loss and early-stopping protocol.
A second utility seed, when present, has saved validation results; it is not used to tune test
choices and is also evaluated on the same test maps. Its primary AP advantage vs the frozen
heuristic is0.0028779330325961194. Opposite seed directions
make the feasibility verdict inconclusive. Weak forecaster accuracy or improving data curves
also limit negative conclusions.

Runtime status:core stages completed; elapsed recorded compute window
52.1 min. Sampled process-tree RSS sum peak
1209.6 MiB, including the external forecaster only
from monitoring start; shared pages may double count and this is not guaranteed whole-run peak.
CPU only,4 PyTorch threads; no paid resources or new dependencies. Actual throughput benchmarks,
label-generation estimates and measured durations are in *_benchmark.json and runtime.json.
Estimated durations are distinct from completed durations. No original dataset download repeated.

The held-out acquisition fitting pool is357 maps rather than the illustrative1500, because
the available official-training chunk must also support a1500 map forecaster without label
memorization. This is an explicit diversity limitation, not hidden by the larger candidate count.
No reliable incident separation, continuous trajectories, physical cloud truth, real sensing cost,
drone flight/routing/battery constraints or operational validation are available here.

## Visual evidence and files

- [figures/test_1036_scenario2.png](figures/test_1036_scenario2.png): map1036, cloud, 75% hidden, AP change-0.3401.
- [figures/test_0574_scenario2.png](figures/test_0574_scenario2.png): map574, cloud, 75% hidden, AP change+0.9767.
- [figures/test_0311_scenario0.png](figures/test_0311_scenario0.png): map311, regional, 25% hidden, AP change+0.0004.
- [figures/test_0360_scenario0.png](figures/test_0360_scenario0.png): map360, cloud, 25% hidden, AP change+0.0030.
- [figures/test_0989_scenario2.png](figures/test_0989_scenario2.png): map989, multiple, 75% hidden, AP change-0.0001.

Aggregate plots are under `figures/`: acquisition curves, missingness, forecast/acquisition
training, map/scenario learning curves and marginal-utility distributions. Examples include
descriptively selected best/worst/median gains, high growth and no-visible-fire where available;
these are not used for tuning. Unknown observations are grey, distinct from black known non-fire.

Code/checkpoints/manifests/labels/results and exact PowerShell execution/resume commands are
listed in `README.md`. Forecaster:`forecaster_best.pt`; acquisition:`utility_best.pt`;
linear:`linear_utility.npz`. All earlier wildfire/audio experiments are preserved.

## Interpretation and cheapest next experiment

Review the paired advantage, oracle gap and learning curves together. A large oracle gap with
weak learned selection points to representation/supervision/diversity limitations, not proof
that intelligent observation is useless. If curves continue improving, the cheapest next
experiment is more independent acquisition-label maps via out-of-fold forecasters, preserving
the untouched-test policy for any new final comparison. If strong heuristics nearly close the
oracle gap, further model complexity may have little value under this mask/budget setup.
Some oracle advantage may also be irreducible: privileged hidden observations and tomorrow's
outcomes can distinguish states that are indistinguishable from the available inputs. The
oracle gap is headroom, not proof that a deployable network can learn to close it.
No such extension or production dashboard was implemented automatically.

The original contribution tested is forecast-improvement-driven learned region ranking and its
controlled comparison. Active sensing, reconstruction and uncertainty-guided wildfire observation
are existing research topics and are not claimed as wholly novel. NDWS observations are daily
satellite-derived active-fire labels, not continuous fire trajectories. Retrospective recovery
of saved pixels is not real drone sensing. Third-party data/libraries retain their ownership;
new models, utility supervision and evaluation code are original pilot work. See DATA_PROVENANCE.md.

Additional data-quality audit: wind direction is outside 0–360 degrees at 0.335% of training pixels. Raw channels remain consistent throughout this pilot; normalization clips extreme standardized values. Derived wind features are periodic sine/cosine. These anomalous values and possible interpolation/fill artifacts limit physical interpretation; see environment_range_audit.json.

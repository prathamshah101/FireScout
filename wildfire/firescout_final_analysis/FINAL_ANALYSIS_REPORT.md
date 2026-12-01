# FireScout — final experimental analysis

## Objective and recovered status

Investigate whether intelligent acquisition of missing current-day observations improves a fixed next-day wildfire forecaster more effectively than random/conventional acquisition under the same pixel budget. This is not a claim to build the best wildfire simulator or operational drone system.

Phase 2 was already computationally complete:199 previously unused official test maps ×3 visibility variants=597 scenarios; saved verification passed, preserving 8,458 prior files. Its runtime was 66.65 minutes with 2,216 MiBprocess-tree peak RSS (shared pages may double-count). No previous model training, test sweep or training-utility generation was restarted. Phase 1's599-map experiment and pilot's600-map experiment remain separate historical evidence. Phase 2 is now inspected; all new subgroup/sensitivity interpretations are retrospective/exploratory, not another untouched confirmatory test.

No new training, architectures, datasets, dependency installation, paid APIs or GPUs were used. All trained checkpoints are unchanged. Targeted dashboard source backups are in `backups/`.

## Methodology and necessary extra inference

Primary budget is 20% of **initially missing, originally known/recoverable** pixels, not 20% of the whole geographical map or a drone operational limit. No claim that 20% is optimal. Three fixed synthetic cloud-like/multiple-region/regional visibility variants conceal 25/50/75% of map area. Fire visibility is a separate retrospective quantity. Natural unknowns are never revealed as truth. Every method shares the exact mask, source environment, candidates, forecaster and recovered-pixel count.

Saved per-map histograms pool three variants and cannot yield pooled AP inside categories that separate those variants. We therefore reconstructed only the five principal methods'20% predictions using cached scenario inputs and fixed checkpoints; this is necessary missing analysis, not repeated training or budget experimentation. It took 70.3 seconds. Maximum float 32 individual AP difference from saved results was 1.11e-16. Selected pixels and recovered-fire counts match cached results exactly. Other budgets, auxiliary models, individual AP/confusion metrics and existing utility labels were reused.

Pooled global AP uses float 16-rounded scores and all known target pixels, including no-positive maps. Individual AP uses the saved float 32 values; it is undefined without positive next-day labels. 525 of 597 scenarios have defined individual AP; undefined cases remain in global metrics, recovery statistics and costs. Unchanged means |individual ΔAP|≤1e-06. IoU uses the fixed validation threshold 0.15. New-fire recall is restricted to known current non-fire pixels. Grouped bootstrap uses 300 paired resamples of original maps with all matching variants together; incident independence is unverified. CIs are unadjusted for multiple comparisons. Sparse means<10 maps or<20 scenarios; heatmaps mark these cells, with no interpolation. CIs are omitted below 5 maps.

Visibility bins are 0%,(0,25%],(25,50%],(50,75%],(75,100%),100%; zero-original-fire maps are a separate category. Fire-size bins are 1–5,6–20,21–100,>100 pixels. There are 0 zero-recorded-fire maps in this cohort. Observed size does not establish age. Original fire counts are used only for categorization/evaluation, never as new inference inputs.

Hidden-fire recovery in the main tables/graphs is sum(recovered fire)/sum(hidden fire), a pooled pixel-weighted rate. `hidden_discovery_by_size.csv` additionally gives mean individual recovery rates and discovery probabilities. If no recorded fire is hidden, rates are N/A, never zero.

## Verified aggregate results — same Phase 2 cohort

| strategy | global_ap | absolute_gain_pp | relative_gain_percent |
| --- | --- | --- | --- |
| Initial forecast | 0.2262 | 0.0000 | 0.0000 |
| Random | 0.2424 | 1.6186 | 7.1563 |
| Proximity | 0.2566 | 3.0462 | 13.4683 |
| Linear utility | 0.2631 | 3.6894 | 16.3120 |
| Uncertainty | 0.2637 | 3.7556 | 16.6047 |
| Spatial CNN | 0.2644 | 3.8221 | 16.8988 |
| hybrid_rank | 0.2606 | 3.4461 | 15.2364 |
| Full recoverable information | 0.2871 | 6.0895 | 26.9235 |
| Retrospective oracle | 0.3044 | 7.8194 | 34.5722 |

AP is not classification accuracy. Absolute AP percentage-point gain is 100×(APafter−APbefore); relative percentage gain is 100×(APafter/APbefore−1). Full recoverable information is a reference, not cost-matched 20% acquisition. Oracle uses privileged next-day outcomes to rank single-region gains, is undeployable, and is not an optimal joint-budget upper bound.

New retrospective paired comparisons for the original spatial CNN:

| comparator | spatial_ap_difference_pp | ci_low_pp | ci_high_pp | original_maps |
| --- | --- | --- | --- | --- |
| none | 3.8221 | 2.7301 | 4.9402 | 199 |
| random | 2.2035 | 1.1963 | 3.1984 | 199 |
| uncertainty | 0.0665 | -0.3440 | 0.4805 | 199 |
| linear | 0.1327 | -0.2568 | 0.5099 | 199 |

The CNN improves global AP over no acquisition and random. There is no established superiority over uncertainty or linear. Phase 2 hybrid experiments remain negative/mixed evidence: primary ranking hybrid 0.260639 versus linear 0.263072, difference−0.243 pp, CI[−0.950,+0.354]pp; second seed 0.263507. Original spatial CNN has the highest deployable point estimate in this holdout. Do not claim linear was universally superior just because its earlier cohort point estimate was higher.

## Initial recorded-fire visibility

| group | scenarios | original_maps | fire_count_median | initial_global_ap | updated_global_ap | global_ap_gain_pp | global_gain_ci_low_pp | global_gain_ci_high_pp | mean_individual_ap_gain_pp | hidden_fire_recovery_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0% | 209 | 152 | 5.0000 | 0.1840 | 0.2323 | 4.8347 | 2.4018 | 7.2401 | 2.8605 | 0.5854 |
| (0,25%] | 42 | 36 | 52.5000 | 0.1875 | 0.2595 | 7.2020 | 3.6494 | 11.6795 | 6.4478 | 0.5348 |
| (25,50%] | 61 | 51 | 41.0000 | 0.2759 | 0.3287 | 5.2874 | 2.5982 | 7.7599 | 2.0889 | 0.5083 |
| (50,75%] | 43 | 38 | 46.0000 | 0.2094 | 0.2343 | 2.4919 | 0.0209 | 5.6331 | 2.5188 | 0.5411 |
| (75,100%) | 47 | 44 | 35.0000 | 0.2996 | 0.3167 | 1.7144 | 0.5031 | 2.9114 | 0.9759 | 0.7251 |
| 100% | 195 | 141 | 5.0000 | 0.2600 | 0.2690 | 0.8967 | 0.5365 | 1.2347 | 0.4115 | N/A |

CNN gains are not a monotonic function of visibility. The greatest group point gain is at low-but-nonzero visibility; zero-visible cases also improve. Higher visibility can leave less opportunity for acquisition. This is not evidence that hiding fire physically helps, or that the CNN internally depends on a particular cue. Initial performance, observed size, obstruction shape and remaining survey opportunity differ across groups.

## Observed fire size and joint confounding

| group | scenarios | original_maps | global_ap_gain_pp | global_gain_ci_low_pp | global_gain_ci_high_pp | mean_individual_ap_gain_pp |
| --- | --- | --- | --- | --- | --- | --- |
| Very small: 1–5 | 246 | 82 | 1.0031 | -0.0880 | 2.6305 | 0.4326 |
| Small: 6–20 | 141 | 47 | 1.4854 | -0.3392 | 3.6980 | 1.8213 |
| Medium: 21–100 | 162 | 54 | 4.9334 | 3.3812 | 6.4815 | 3.1144 |
| Large: >100 | 48 | 16 | 4.2015 | 1.1831 | 7.7296 | 5.5860 |

Medium/large observed fires have greater point gains than very small/small fires here, supporting a tentative association, not monotonic or causal superiority. Large has only 16 original maps; its global gain is lower than medium even though mean individual gain is higher. Joint results and paired CNN-minus-random/uncertainty/linear contrasts are in `joint_metrics.csv`/`paired_contrasts.csv`; sparse cells prohibit strong conditional conclusions. Zero/full visibility is common among very small fires; visibility alone cannot explain all differences. Exact size×visibility counts are in `size_visibility_counts.csv` and figure 04. No small fire is labeled verified early-stage and no large fire verified mature.

## Completely hidden recorded fire

| method | scenarios | original_maps | probability_any_fire_recovered | mean_recovered_fire_count | hidden_fire_recovery_rate | global_ap_gain_pp | mean_individual_ap_gain_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | 209 | 152 | 0.3780 | 2.8612 | 0.1468 | 2.4141 | 0.9678 |
| proximity | 209 | 152 | 0.6364 | 10.7799 | 0.5530 | 4.1326 | 2.8749 |
| uncertainty | 209 | 152 | 0.6411 | 10.8278 | 0.5555 | 4.1284 | 2.8469 |
| linear | 209 | 152 | 0.6268 | 10.7464 | 0.5513 | 3.9287 | 2.8232 |
| spatial | 209 | 152 | 0.6459 | 11.4115 | 0.5854 | 4.8347 | 2.8605 |

CNN recovers at least one fire pixel in 64.6% of 0%-visible scenarios, recovers 58.5% of hidden fire pixels, versus 14.7% for actual region-based random and 55.5% for uncertainty. These are empirical results, not proof of hidden-fire detection or early ignition capability. Probability/rate denominators include no-positive next-day cases. Size-specific discovery probabilities, map-bootstrap intervals, rates and counts are in `hidden_discovery_by_size.csv`; paired map-bootstrap differences from random are in `completely_hidden_paired_intervals.json`. The CNN-minus-random pooled-recovery difference interval is[+34.44,+51.50]percentage points and the discovery-probability difference interval[+18.18,+35.62]points. These are exploratory, unadjusted group analyses. No analytical uniform-pixel reference is substituted for actual region-random results.

## Reliability and discovery versus forecasting

| method | ap_defined_scenarios | improved_count | deteriorated_count | unchanged_count | improved_percent | deteriorated_percent | unchanged_percent | mean_individual_ap_gain_pp | median_individual_ap_gain_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | 525 | 264 | 203 | 58 | 50.2857 | 38.6667 | 11.0476 | 0.7277 | 0.0002 |
| proximity | 525 | 283 | 196 | 46 | 53.9048 | 37.3333 | 8.7619 | 1.7075 | 0.0332 |
| uncertainty | 525 | 290 | 191 | 44 | 55.2381 | 36.3810 | 8.3810 | 2.3135 | 0.0353 |
| linear | 525 | 284 | 194 | 47 | 54.0952 | 36.9524 | 8.9524 | 2.2505 | 0.0264 |
| spatial | 525 | 295 | 179 | 51 | 56.1905 | 34.0952 | 9.7143 | 2.0731 | 0.0767 |

CNN improves 295, worsens 179 and leaves 51 of 525 defined scenarios unchanged. The 72 undefined individual AP cases are explicit, not assigned zero. Aggregate AP pools pixels and ranks scores across all cases; macro AP averages per-scenario statistics and weights maps differently. Many modest/negative cases can coexist with a larger aggregate gain. AP values are not additive across maps.

Fire discovery does not guarantee forecast improvement. The exact contingency table `discovery_forecast_crosstab.csv` includes both discovered-fire/worsened-forecast cases and no-discovered-fire/improved-forecast cases. Known non-fire changes the validity mask and can correct false positives or alter spatial context. This explains a possible mechanism, not proven internal reasoning. Even the full-information reference worsens individual AP in 168/525 defined scenarios. Do not enforce monotonic AP by changing metrics or removing failures.

## Inference-only sensitivity

| group | scenarios | original_maps | mean_rank_spearman | mean_selection_jaccard | mean_recovered_fire_change | mean_ap_change_pp |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 24 | 14 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| forecast_and_entropy | 24 | 14 | 0.7992 | 0.5532 | -7.7500 | -3.2116 |
| other_environment | 24 | 14 | 0.7221 | 0.6020 | 1.2500 | -0.7078 |
| terrain | 24 | 14 | 0.8903 | 0.6929 | -2.1250 | -0.7028 |
| vegetation | 24 | 14 | 0.8700 | 0.7922 | 0.5000 | -0.1142 |
| visible_fire_and_distance | 24 | 14 | 0.9732 | 0.9467 | -0.0417 | -0.0205 |
| wind | 24 | 14 | 0.9457 | 0.7551 | 0.0417 | -0.0093 |

Largest selected-pixel change in this fixed validation subset came from forecast_and_entropy: mean Jaccard 0.553. This is a conditional neutral-input perturbation result, not causal importance or proof of internal reliance. The fixed 24 validation scenarios are selected by visibility/size, not outcome. Only acquisition inputs are perturbed; actual collection conditions and the frozen forecaster remain original. Wind/vegetation/elevation/other normalized environmental groups use neutral 0 values; circular wind components 0 represent absent direction. Removing direct visible-fire evidence resets its distance channel consistently; original validity/eligibility and initial forecast remain, so indirect fire evidence can persist. Forecast probability and entropy are replaced jointly with a constant training-sample prior and its entropy. Independent entropy removal is skipped because it would contradict its defining probability. These interventions can be out of distribution and are not physical wind simulations, training feature-importance estimates or definitive causal explanations.

## Dashboard audit, changes and demonstration integrity

The dashboard's final bundle uses the same 77,745 parameter forecaster and 78,465 parameter spatial checkpoint as Phase 2. The pilot bundle uses different earlier models and remains labeled as such. Normalization, probability calibration, label-validity masks, static candidate scores and exact-pixel recovery match the experiment. The old random RNG convention differed; it now matches Phase 2. Ambiguous Learned Utility is now Spatial CNN utility, with separate Pilot pooled MLP. Unknown strategy names are rejected. Same fixed seed yielding the same oval on different examples was deterministic behavior, not stale state: masks do not use the map ID by themselves. Saved examples now load distinct exact experimental seeds, with explicit regeneration. Geographical missingness without hidden fire and real AP deterioration were not “fixed away.”

Numerical verification passed all five demos: zero recovery matches initial, full recovery matches original recoverable inputs with natural unknowns preserved, repeated inputs match, all methods have exact equal costs, labels/valid masks stay fixed, and selections reproduce saved experiment cases. Maximum demo probability error is 2.68e-07, tolerance 1e-6. All five Streamlit workflows passed; changing strategy/budget retains the mask, regeneration changes the seed, and pilot fallback works. See `DASHBOARD_VERIFICATION.md` and machine-readable records. Browser screenshots/verification are added separately after live inspection.

Selected demos are post-test presentation material, never unbiased estimates. They include favorable, central, fully hidden, failure and fully visible cases; exact settings/results are in `demo_manifest.json`/`DEMO_GUIDE.md`. No coordinates, satellite imagery, fire age or drone routing are invented.

## Research questions — evidence grading

1. Intelligent acquisition improves global AP over no acquisition: **supported for this cohort**, with the CNN interval above zero.
2. CNN versus random under equal budget: **supported map-level association** (+2.204 pp, interval[+1.196,+3.198]pp), not incident-level deployment proof.
3. CNN versus uncertainty/linear: **superiority not established**; intervals cross zero.
4. Individual reliability:295/525 improve,179/525 worsen,51/525 unchanged;72 undefined AP cases.
5. Global versus individual disagreement: pixel pooling and cross-case ranking/weighting differ from scenario averages; both must be presented.
6. Some-visible-fire advantage: low-partial-visibility point gains are high, but zero-visible also gains; **no universal monotonic effect**.
7. Size influence: **tentative association** favoring medium/large over very small point gains; not verified age/causality.
8. Visibility confounding: small fires often lie at visibility extremes; sparse joint cells leave **insufficient conditional evidence**.
9. Completely hidden discovery: measured recovery exceeds region-random point rates, but is **not a trained hidden-fire detector claim**.
10. Discovery→forecasting: **not guaranteed**; contingency tables retain counterexamples.
11. Input sensitivity: selections respond to measured neutral-input perturbations; **internal reliance/causal importance unsupported**.
12. Simple competitors: engineered geometry/statistics give linear a representation advantage; entropy already exploits the shared forecaster; earlier point differences were small/uncertain.
13. Forecaster limitation: non-monotonic survey effects and an oracle gap show imperfect information use; remaining oracle opportunities need not be learnable from available inputs.
14. Full information always improves: **false** at individual-case level; the global reference is higher here.
15. Unreliable conditions: small or completely hidden observed fires, unfamiliar missingness, natural label gaps, sparse groups and distribution shift need caution; no calibrated confidence/operational guarantee exists for a given case.
16. Strongest future evidence: independently grouped incidents/geographies, realistic sensor missingness/cost, repeated training seeds, and forecaster-specific utility validation—not more favorable test subsets.

## Future work — documented, not implemented

A stronger external forecasting backbone requires matching channels, normalization, grid/resolution, current-day/missingness semantics and one-day target, plus verifying pretrained-data provenance and leakage. Utility labels depend on that forecaster; acquisition weights do not automatically transfer. Recompute utility and retrain/adapt only in a separate authorized experiment.

Historical sequences or previous satellite observations could help when current fire is hidden, but these caches provide no verified continuous incident trajectories or ages. An independent fire-extent estimate from earlier observations/other sensors/probabilistic inference may be useful. Exact original unmasked total fire is privileged and must not become a feature unless independently available operationally. Visible count is permissible; estimated hidden extent must carry uncertainty and be evaluated without leakage.

Future realism includes real obstruction masks, sensor noise, travel/time-dependent costs, flight constraints, sequential re-ranking after each update and independent-incident validation. None is demonstrated here. Better hardware can accelerate computation but does not guarantee better utility prediction, observability or generalization. No new model training was done to force a positive result.

## Reproducibility

From the exploration root:
```powershell
& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final_analysis/scripts/run.py
& ./.venv/Scripts/python.exe -m streamlit run ./wildfire/firescout_final/dashboard/app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
```
All primary outputs, sampled sensitivity arrays, selected regions/probabilities, bootstrap summaries and source backups are in this workspace. Checkpoints/data remain in their original directories. Final analysis does not combine different cohorts or alter original results. `STATUS.md` lists completed, skipped and remaining work.

## Final live verification

Native browser verification passed on the running local app after a restart: presetA reproduced initial AP0.5653and updated AP0.5838/0.9329/0.9329/0.9437for Random/Uncertainty/Linear/Spatial CNN, each surveying410pixels. Saved research graphs rendered; desktop and narrow layouts were inspected, legend clipping corrected, temporary viewport reset. Evidence: `results/browser_verification.json` and `figures/dashboard_*.jpg`. The server is intentionally left running on http://127.0.0.1:8503.

Additional qualification: these are cropped historical fire-containing patches, and all199reviewed maps have recorded current fire. Relative coordinates and crop/mask structure may carry dataset-location priors; the hidden-fire result does not establish broad-area ignition detection. AP-undefined bootstrap draws are omitted when a resample has no positives; sparse-group intervals are conditional on defined draws and should not support strong conclusions.

Supplementary sensitivity by visibility is saved in `results/sensitivity_by_visibility.csv`. These conditional24-case validation summaries remain descriptive, not causal importance. Regional obstruction has only four band orientations; different seeds may repeat a regional mask. Cloud-like masks provide more varied geometry. No claim of unique physical clouds is made.

Leakage safeguard: the privileged fire-front stress option is no longer offered in the validated presentation controls because its mask geometry depends on original hidden fire. Its original diagnostic code/results remain preserved offline; normal cloud/multiple/regional masks are independent of fire values. No inference claim uses that stress option.

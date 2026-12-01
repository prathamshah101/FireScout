# FireScout: learning observation utility under limited visibility

## Findings

The final project is complete on CPU. The spatial utility model achieves global pixel AP **0.285063**, compared with **0.280469** for the validation-selected conventional strategy (**Proximity**) at a budget recovering **20% of initially missing recoverable observations**. The absolute advantage is **0.459 percentage points**, or **1.64% relative**, with a paired original-map bootstrap 95% interval of **[0.149, 0.799] percentage points** (500 replicates; 599 original maps and 1,797 visibility scenarios).

This is a modest primary global-AP benefit, below the aspirational **2 absolute percentage points**. It does not establish a consistent per-map benefit: the primary macro-AP difference is -0.000569, with interval [-0.0035841010274643413, 0.00223643600494789]. The final-data linear model outperforms the spatial network on the test global-AP point estimate. No test-based model replacement or retuning was performed.

## Motivation and related work

With incomplete current-day observations, surveying every location may be impractical. We ask whether a neural network can learn which geographical grid regions would improve a fixed next-day forecaster, rather than simply surveying high-entropy or high-risk regions.

[Huot et al., Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447) provides historical US fire patches and aligned environmental variables for one-day-ahead prediction. [U-Net](https://arxiv.org/abs/1505.04597) supplies the established encoder/decoder design. [Pu et al., Learning to Acquire Information](https://proceedings.mlr.press/r15/pu17a.html) studies learned informative-observation selection; learned acquisition and entropy selection are prior ideas. [Yang et al., Robust Wildfire Forecasting under Partial Observability](https://arxiv.org/abs/2603.09042) studies reconstruction before forecasting on WSTS. Our experiment instead learns the forecast value of revealing originally known current-day NDWS observations under an explicit budget. We do not claim the broad concepts of active sensing, uncertainty sampling or mask-aware forecasting as inventions.

## Dataset and safeguards

Expanded training data contain 9,365 physically present original maps, of which 9,184 are unique and eligible. We reused the first existing chunk and downloaded four additional original time chunks: 666,394,472 bytes in 144.75 seconds, using range requests and verified member CRCs. More mask variants are not counted as more independent maps.

| Role | Original maps |
| --- | ---: |
| Forecast fitting | 6,000 |
| Acquisition teacher supervision | 3,000 |
| Forecast validation | 766 evaluable |
| Acquisition validation | 200 |
| Strategy/configuration validation | 199 |
| Fresh final test | 599 |

Forecast fitting includes every original map used to fit the pilot warm-start forecaster; acquisition supervision is disjoint from all of them. Validation roles are disjoint. The final test excludes previously inspected POC/pilot IDs and exact content duplicates. All-next-day-unknown maps were removed by an eligibility rule, not by prediction quality: two forecast-validation maps, one strategy-validation map and one test map. Negative-only next-day maps remain. The running forecast fit initially loaded 768 validation maps; the two all-unknown targets contributed no evaluated pixels, yielding the same 766-map labeled cohort. Calibration uses the filtered manifest.

Normalization/clipping statistics use forecast-training maps only. Natural unknown labels (-1) are never treated as non-fire or revealable truth. Wind directions outside 0–360 are masked; invalid temperatures at zero are treated as missing, consistent with the pilot data contract. Environmental missing values are imputed to training means after clipping; explicit validity primarily represents fire observations, not individual environmental variables.

The cache lacks trustworthy event IDs, dates and geographical coordinates. Official train/eval/test array roles and exact-map deduplication are preserved, but event/spatiotemporal leakage cannot be ruled out. Downloading more chunks increases original-map coverage, not verified geographical diversity. All expanded training patches contain some current fire; this is a selected historical-fire dataset, not broad operational background surveillance.

## Architectures and training

**Forecaster:** 77,745 parameters; 15 channels (11 normalized environmental fields, wind cosine/sine, visible fire and validity), a compact U-Net with skip connections and a dilated residual bottleneck. Warm-started from our own preserved pilot with expanded-channel initialization and approximate normalization adjustment, then fully fine-tuned on 6,000 maps with independent synthetic missingness. Weighted BCE plus 0.3 Dice, additional newly active positive weighting; validation early stopping with patience five and at most 16 epochs. Selected epoch 11; best validation AP 0.235135. This backbone gain is not an acquisition gain. Validation affine-logit calibration gives Brier 0.023369 → 0.012018; the IoU threshold is 0.15. Calibration is not guaranteed under every mask or distribution shift.

**Spatial acquisition:** 78,465 parameters. A shared 21-channel convolutional encoder sees the observable forecast inputs, forecast probability/entropy, distance to visible fire, grid coordinates and recoverability. Its 37-pixel local receptive field and global pooled context feed an 8×8 utility-score map. It sees no hidden current-day fire or next-day target. Candidate blocks are 8×8 pixels; all 64 scores are produced in one forward pass. Scores are signed utilities, not probabilities.

For each supervision state, the fixed final forecaster is rerun after independently revealing each eligible region. Training uses 3,000 original maps, 9,000 masked states and 370,359 candidate examples, with 48.3% negative and 50.1% positive balanced-loss gains. Targets mix 0.7 standardized per-map AP gain and 0.3 standardized balanced-loss gain, with Huber regression plus 0.3 AP-oriented within-state pairwise ranking. AP-undefined negative-only maps use balanced-loss targets. Scaling is fitted on training labels; best checkpoints maximize validation top-candidate AP gain. This reduces the pilot loss/AP mismatch but does not directly optimize global pooled-pixel AP or joint multi-region utility.

Controls include conventional random (three seeds), proximity, risk, entropy and combined risk/entropy; a newly fitted linear utility model; the frozen pilot pooled MLP; and an identically supervised retrained pooled MLP. All use the same final forecasting backbone in this experiment. The frozen pilot model is a transfer comparison, while the retrained pooled control matches the final data and objective. Data, model architecture and target changes from the pilot are confounded; no standalone causal improvement is attributed to any one change.

## Evaluation protocol

Each final-test map has three deterministic, independently generated visibility states spanning cloud-like, multiple-region and regional masks at 25%, 50% and 75% hidden coverage. Budgets recover 5%, 10% or 20% of initially missing, originally known pixels. Rankings are static within a collection round; partial boundary blocks make recovered-pixel costs exact and identical between methods. The final forecaster predicts again after the reveal. Model/threshold selection uses validation only. Primary budget 20% and comparator Proximity were frozen before any final-test predictions, based on the validation advantage (+0.000272). This is a selected primary configuration, not a uniform guarantee over all budgets.

Global pixel AP is primary and includes negative-only maps. It is computed exactly for float16-rounded probabilities using cached score histograms; per-map AP uses float32. The rounding can introduce ties, so tiny differences should not be overinterpreted. Secondary confusion metrics use the fixed validation threshold, and newly active evaluation is restricted to known current non-fire pixels. Global-AP uncertainty resamples whole original maps with all three visibility variants together. Macro-AP intervals use 2,000 map-bootstrap samples and omit only AP-undefined maps. Map independence is weaker than incident independence; confidence intervals are conditional on this limitation. One final training seed was used.

## Actual held-out results

Primary-budget results (AP gains below are versus no acquisition, not versus the conventional comparator):

| strategy | budget | AP | gain_pp | iou | precision | recall | new_fire_iou | new_fire_recall | mean_map_cost_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Risk + uncertainty | 0.20000 | 0.28336 | 3.91254 | 0.22205 | 0.27650 | 0.52998 | 0.16927 | 0.40924 | 0.09892 |
| Full information | 1.00000 | 0.30719 | 6.29477 | 0.23164 | 0.27676 | 0.58689 | 0.17328 | 0.43508 | 0.49453 |
| Spatial utility | 0.20000 | 0.28506 | 4.08234 | 0.22316 | 0.27535 | 0.54074 | 0.16816 | 0.41473 | 0.09892 |
| Linear utility | 0.20000 | 0.28666 | 4.24202 | 0.22322 | 0.27653 | 0.53659 | 0.16846 | 0.41065 | 0.09892 |
| No acquisition | 0.00000 | 0.24424 | 0.00000 | 0.19126 | 0.24777 | 0.45608 | 0.14672 | 0.37443 | 0.00000 |
| Retrospective AP oracle | 0.20000 | 0.32739 | 8.31552 | 0.24366 | 0.29095 | 0.59984 | 0.18448 | 0.46539 | 0.09892 |
| Loss oracle | 0.20000 | 0.31411 | 6.98697 | 0.22980 | 0.26803 | 0.61704 | 0.17382 | 0.48204 | 0.09892 |
| No current observations | 0.00000 | 0.17950 | -6.47420 | 0.14020 | 0.19418 | 0.33528 | 0.11648 | 0.32675 | 0.00000 |
| Frozen pilot MLP | 0.20000 | 0.28306 | 3.88157 | 0.21717 | 0.26830 | 0.53266 | 0.16306 | 0.41090 | 0.09892 |
| Retrained pooled MLP | 0.20000 | 0.28575 | 4.15072 | 0.22198 | 0.27401 | 0.53897 | 0.16730 | 0.41505 | 0.09892 |
| Proximity | 0.20000 | 0.28047 | 3.62297 | 0.21712 | 0.26871 | 0.53070 | 0.16330 | 0.40765 | 0.09892 |
| Random | 0.20000 | 0.26597 | 2.17323 | 0.20424 | 0.25737 | 0.49732 | 0.15551 | 0.39533 | 0.09892 |
| nan | 0.20000 | 0.26555 | 2.13089 | 0.20589 | 0.25949 | 0.49917 | 0.15659 | 0.39639 | 0.09892 |
| nan | 0.20000 | 0.26441 | 2.01748 | 0.20477 | 0.25896 | 0.49458 | 0.15556 | 0.39168 | 0.09892 |
| Risk | 0.20000 | 0.28341 | 3.91682 | 0.22194 | 0.27639 | 0.52977 | 0.16931 | 0.40938 | 0.09892 |
| Uncertainty | 0.20000 | 0.28315 | 3.89073 | 0.22181 | 0.27630 | 0.52935 | 0.16928 | 0.40935 | 0.09892 |

The retrospective oracles rank regions using privileged next-day outcomes and are diagnostic only. The AP oracle ranks individual-region marginal gains, so it is not an optimal joint-budget oracle or a guaranteed upper bound. Full information is a reference, not a cost-matched strategy; additional information can hurt an imperfect trained forecaster on individual cases.

Additional global-AP comparisons at the frozen budget are exploratory, post-evaluation analyses without multiple-comparison correction:

| comparator | gain_pp | CI_low_pp | CI_high_pp |
| --- | --- | --- | --- |
| Uncertainty | 0.19161 | -0.10424 | 0.49579 |
| Risk | 0.16552 | -0.11861 | 0.45845 |
| Linear utility | -0.15969 | -0.45091 | 0.15730 |
| Retrained pooled MLP | -0.06838 | -0.38061 | 0.22749 |

`results/scenario_metrics.csv` and the missingness graph report per-pattern/level **mean defined per-map AP**, clearly secondary to the global metric. Success, failure, median and additional final-test illustrations were selected after evaluation for explanation, never for tuning. Success/failure illustrations use cases with at least 16 current-fire and 16 newly active pixels to avoid single-pixel visual extremes. This is an illustration-only filter: all maps, including deteriorations and small fires, remain in aggregate results.

![All budgets](results/figures/budget_performance.png)

![Visibility conditions](results/figures/missingness.png)

## Measured computational trade-offs

CPU-only pipeline runtime: **152.7 minutes**; peak sampled process-tree RSS **2311 MiB** (shared pages can be double-counted). Forecaster fitting: **36.0 minutes**. Teacher-label generation: **60.7 minutes**. Spatial fitting: **20.4 minutes**. Label generation is an additional offline cost for learned strategies, not charged to conventional methods.

Warm inference was measured using 24 validation maps, randomized method order, one discarded warm-up repetition and two measured repetitions (48 samples per method). Acquisition-only timing includes each method's required feature construction/ranking/reveal work. End-to-end timing directly measures preprocessing → initial forecast → acquisition → updated forecast, including the shared computation. No real observation-collection latency is included. These are local warm-cache measurements, not guaranteed production latencies.

| strategy | additional_parameters | checkpoint_bytes | acquisition_only_mean_ms | end_to_end_mean_ms | acquisition_training_seconds |
| --- | --- | --- | --- | --- | --- |
| Random | 0 | 0 | 3.39154 | 24.69738 | 0.00000 |
| Proximity | 0 | 0 | 3.20604 | 23.69459 | 0.00000 |
| Risk | 0 | 0 | 3.48661 | 25.41967 | 0.00000 |
| Uncertainty | 0 | 0 | 3.32312 | 23.92128 | 0.00000 |
| Risk + uncertainty | 0 | 0 | 3.40949 | 24.97187 | 0.00000 |
| Linear utility | 40 | 1462 | 20.95749 | 42.69112 | 0.16642 |
| Frozen pilot MLP | 4673 | 22202 | 20.03817 | 40.84869 | 0.00000 |
| Retrained pooled MLP | 4673 | 22192 | 18.25626 | 38.68137 | 61.94852 |
| Spatial utility | 78465 | 321818 | 8.54331 | 29.90216 | 1221.82137 |

Benchmark process peak RSS: 282.6 MiB; cold model loading (all rankers) 0.091 seconds. The sampled memory is process-level, not a separate causal memory allocation per strategy. Checkpoint sizes exclude optimizer state. Models ran without a GPU; GPU memory/time requirements were not measured and are not necessary for this implementation. The same scripts can use CPU reproducibly; no claimed GPU speedup is supplied.

The spatial network is faster than our pooled-feature implementation despite more parameters, because it avoids much Python/region-feature overhead. It is still slower than uncertainty end to end. The linear model is compact but its feature extraction dominates latency. This comparison is implementation-specific; optimized vectorized baselines could change it. See efficiency CSV for p95 acquisition latency and AP gain per acquired map percentage point, a descriptive ratio rather than monetary or operational value.

![Compute trade-off](results/figures/efficiency_tradeoff.png)

## Pilot preservation and originality

The entire original pilot remains in `../active_sensing`; critical artifacts are copied to `pilot_snapshot` and inventoried with hashes in `PILOT_PRESERVATION.json`. Pilot primary gain was +0.247 AP percentage points versus uncertainty, with an interval crossing zero. Its 600 inspected test maps are now development demonstrations, not the fresh final test. No pilot training or testing was repeated.

Our original contribution is this trained, spatially shared forecast-utility acquisition implementation and controlled empirical comparison, including AP-aligned supervision, architecture/data controls and measured efficiency. Conventional strategies, U-Net, neural layers, bootstrap and active sensing are established. We reuse our own pilot loaders/statistical helpers, standard open-source libraries and third-party NDWS data. See `ATTRIBUTION.md` for provenance and terms. No external pretrained wildfire checkpoint or third-party reconstruction model was executed as our final model.

## Limitations, bugs and incomplete work

- The two-point improvement goal was not met. Spatial acquisition is not the strongest test point estimate, and its advantage is not positive for every map or scenario.
- Global AP favors large/positive-rich cases differently from macro AP; the latter does not show a primary advantage. AP-oriented labels remain per-map, while primary AP pools pixels across maps.
- Teacher gains are single-region and cannot model all interactions when collecting several regions. The last partial block spends exact pixels but its training label described a whole block reveal.
- Synthetic masks do not reproduce actual cloud physics or sensor missingness. Fire-front-dependent masks in the live dashboard are labeled stress diagnostics and excluded from primary training/test comparisons.
- Unobserved natural labels remain unknown; no real survey, drone feasibility, observation cost heterogeneity, dynamic multi-step planning or incident-held-out validation is demonstrated.
- Only a subset of the full NDWS training archive was used. Geographic diversity cannot be verified from the cached metadata. No extensive architecture search, final repeated-seed study or final data-scale learning curve was performed under the deadline. Epoch curves are not independent-data learning curves.
- Frozen pilot feature compatibility is approximate under the stronger final forecaster. Environmental imputation validity is not modeled per channel. Old pooled features retain their pilot wind-angle convention; the spatial model uses explicit valid wind sine/cosine.
- Dashboard selection timings use cached context and are labeled accordingly; aggregate formal benchmarks recompute required features. Browser-client native transport was unavailable, so native CUA and Streamlit app tests provide UI verification instead.
- Final checkpoints and cached data depend on neighboring preserved pilot utilities; this is a complete local project, not a packaged standalone deployment. No accuracy or latency claim is made beyond this saved experiment.

## Conclusion and recommendation

FireScout supports a modest global-AP benefit for learned spatial acquisition over its validation-frozen conventional comparator, but not the desired substantial improvement. Uncertainty remains a strong, faster conventional option. The linear acquisition control has a higher final global-AP point estimate than the spatial network, while the spatial implementation improves latency over the pooled controls. Present the result as an accuracy/compute trade-off with mixed evidence, not universal superiority of greater neural complexity.

The final project is worth presenting as completed, scientifically defensible work. For a practical deployment prototype, retain uncertainty as the simple fast default and expose learned/linear strategies as alternatives; operational deployment requires independent incident/geographical validation. Further research should target global-AP-consistent utility, joint-budget interactions, verified incident splits and repeated-seed validation, rather than tuning this final test set.

Execution instructions: `README.md`. Presentation sequence: `DEMO_WALKTHROUGH.md`. Raw metrics, training histories, checkpoints, visibility scenarios, representative evidence and actual efficiency samples are saved alongside this report.

## Verification evidence

Scientific checks passed (`results/verification.json`): all 2,398 inventoried pilot files retained, 66 critical hashes unchanged, separated fitting/validation/test roles, 599 complete fresh-test map records, exact matched costs, visibility boundary cases and unchanged teacher checkpoint. Both final and pilot dashboard bundles passed initial forecasting and three-strategy comparisons with 199 recovered pixels each on the development fixture (`results/dashboard_verification.json`). Native browser verification confirmed actual final-model forecast/priority/recovery maps and the correct 599-map research results, with desktop and 390-pixel-wide layouts. Screenshots and UI qualifications are recorded in `results/browser_verification.json`. The local server is left running with file watching disabled for presentation stability.

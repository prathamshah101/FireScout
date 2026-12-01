# FireScout Phase 2 — hybrid neural observation acquisition

## Measured conclusion

Validation selected **hybrid_rank**, using normalized area under the global-AP versus observation-budget curve (0%, 5%, 10%, 20%, 30%) on the same64original strategy-validation maps. The fresh official test contains **199 original maps ×3visibility scenarios**. Primary20%recovery global AP is **0.260639 hybrid versus 0.263072 existing linear**: **-0.243 absolute percentage points**, 95%paired-map-bootstrap interval **[-0.950, +0.354]**. The primary interval includes zero; superiority over linear is not established. No rigid2-point threshold was applied.

The objective was selected **among the two hybrids**, not by claiming the hybrid was the best of every validation control. Full selection evidence:

| model | validation_normalized_aubc |
| --- | --- |
| linear | 0.284287 |
| spatial | 0.285885 |
| mlp | 0.283554 |
| spatial_rank | 0.281808 |
| hybrid_reg | 0.284287 |
| hybrid_rank | 0.285666 |

## Reused evidence and data independence

Saved Phase1 results verify 6,000forecast-training maps, 3,000independent acquisition-supervision maps, 599previous final-test maps, ~153minutes CPU and ~2.3GBprocess-tree peak RSS. At20%, saved spatial AP0.285063, linear0.286660, uncertainty0.283147 and proximity0.280469. Those maps influenced this research direction and are diagnostic/development evidence only, not a fresh confirmatory set here. The frozen forecaster, cached370,359training candidate labels, all prior checkpoints and the existing dashboard are preserved. No data were downloaded and the forecaster was not retrained.

The Phase2 test excludes all POC/pilot/Phase1 used test IDs, exact hashes across known splits and all-unknown targets. This leaves 199 eligible unused official test maps. Selection was frozen before their inference. Natural unknowns remain unknown. Splits/deduplication are map-based, not verified independent incidents; incident/date/geographic metadata are absent. Test eligibility is label-availability based, not performance based.

## 1. Why did linear previously outperform the spatial CNN?

The test point-estimate difference was small and its earlier exploratory interval crossed zero, so a universal causal explanation is unsupported. Measured representation and optimization differences offer plausible explanations. Linear receives explicit minimum/mean fire distances, local statistics and wind–centroid alignment. Original spatial CNN must learn several of these from pixels and pooled context. Its validation mean candidate Spearman correlation was 0.0440, versus 0.0631 for linear. Yet spatial's best validation top-candidate AP gain was higher (0.00839 versus 0.00535); top-one utility selection does not guarantee best multi-block/global-AP acquisition.

The original CNN training loss decreased 0.2639→0.2576, while validation selected AP peaked at epoch9 then fell. This supports validation instability/overfitting more than a simple assertion of insufficient epochs. Nonzero score variance shows it was not an exactly constant predictor, although its median within-state variation was smaller than linear. These observations do not establish that a larger CNN or more epochs would improve downstream forecasts.

## 2. Was the comparison feature-matched?

No: it shared available environmental/observation information but not engineered representation. Phase2 hybrid receives both representations; the existing retrained pooled MLP already provides an exact engineered-feature nonlinear control and is reused rather than wastefully retrained.

| feature | linear | original_spatial | hybrid |
| --- | --- | --- | --- |
| Visible-fire distance | Candidate mean and minimum EDT | Pixel EDT plus CNN pooling | Both representations |
| Local visible-fire density | Explicit candidate mean | Pixel fire/validity; must learn pooling | Both representations |
| Forecast probability | Candidate mean/max/std on recoverable pixels | Pixel probability; must learn statistics | Both representations |
| Entropy | Candidate mean/std on recoverable pixels | Pixel entropy | Both representations |
| Wind direction/speed | Environmental mean/std, mean sin/cos, centroid alignment | Raw normalized fields + valid sin/cos; no explicit alignment | Both representations |
| Vegetation/terrain | Candidate NDVI/elevation mean and std | Pixel NDVI/elevation | Both representations |
| Missingness | Candidate validity and recoverability fractions; global missingness | Pixel masks and global CNN context | Both representations |
| Nearby fire geometry | EDT + global fire centroid/wind alignment | Spatial convolutions with37pixel local receptive field and global mean | Both representations |
| Candidate environmental statistics | 22explicit means/stds | Must learn or approximate statistics | Both representations |
| Coordinates | Candidate centers | Pixel coordinate channels | Both representations |

Standardized linear coefficients are saved for diagnosis; correlated predictors and engineered geometry prevent a causal feature-importance interpretation.

## Architecture, supervision and controlled training

`hybrid_score = frozen_Ridge_score + CNN_correction`. The CNN reuses the original spatial encoder architecture from scratch, combines local/global spatial features with39standardized candidate features and the linear score, and emits64signed corrections. The final correction convolution is initialized exactly zero. Ridge is frozen. Three-fold original-map-grouped OOF Ridge predictions anchor training; all3mask variants stay in one fold. Each fold fits its own input normalization and coefficients; target units use the training-only scale defining the regression task. Validation/deployment use the full corresponding training-subset Ridge. The OOF/full discrepancy is measured in `results/oof_*.json`.

Regression uses Huber on combined linear+correction scores against the existing 0.7standardized AP-gain +0.3balanced-loss-gain target. Ranking uses vectorized sampled within-state pairs, weighted logistic loss, differences above0.05standardized units, and the **combined final score**. AP-undefined negative-only maps retain balanced-loss targets. Both hybrids penalize squared corrections with coefficient0.01. There is one preset regularizer and no search. Selected hybrid trainable parameters: 79,745; checkpoint epoch5. Epoch0linear fallback is eligible, preventing claims of learned improvements if validation prefers no correction.

The original spatial model used Huber plus a smaller ranking term, not pure regression. Its new ranking-only control uses the same architecture, initialization seed, optimizer, input channels, data and batch8, but changes objective/pair sampling and has a bounded10-epoch/patience4schedule. The original early-stopped after14epochs with best9. Thus this is a close objective ablation, not perfect training-compute matching. No model is warm-started from a trained control for this comparison. Hybrid regression/ranking otherwise share architecture, data, initialization, regularizer and checkpoint criterion. The MLP is reused exactly from Phase1 (39→64→32→1,4,673parameters), with its original combined objective.

Acquisition training needs no new counterfactual predictions. New counterfactuals are computed once only for fresh test maps to support retrospective oracle/ranking diagnostics. Scenario inputs, targets and utility labels are kept separate in model calls. Fresh test predictions never enter training or selection.

## 3–5. Ranking, hybrid corrections and the most useful modification

All six requested controls and conventional strategies use the identical frozen forecaster, visibility masks, candidate regions and exact recovered-pixel budgets. The table below reports fresh-test20%globalAP; full/no-observation references and all four budgets are in the metrics CSV. Realized loss gains and acquired fire pixels are separate from surveyed area.

| strategy | global_ap | ap_gain | mean_defined_map_ap | iou | new_fire_recall | mean_realized_loss_gain | mean_cost_pixels | mean_recovered_fire_pixels | mean_candidate_spearman | mean_selection_jaccard_linear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Risk + uncertainty | 0.263681 | 0.037503 | 0.451136 | 0.206117 | 0.375480 | 0.038666 | 403.323283 | 10.731993 | 0.068750 | 0.530570 |
| Hybrid · ranking | 0.260639 | 0.034461 | 0.447258 | 0.203085 | 0.374722 | 0.048356 | 403.323283 | 9.921273 | 0.058606 | 0.529669 |
| hybrid_rank_seed2 | 0.263507 | 0.037330 | 0.451371 | 0.205415 | 0.377249 | 0.048614 | 403.323283 | 10.822446 | 0.060329 | 0.538288 |
| Hybrid · regression | 0.263072 | 0.036894 | 0.450271 | 0.206443 | 0.377754 | 0.040554 | 403.323283 | 10.525963 | 0.073222 | 1.000000 |
| Existing linear | 0.263072 | 0.036894 | 0.450271 | 0.206443 | 0.377754 | 0.040554 | 403.323283 | 10.525963 | 0.073222 | 1.000000 |
| Feature-matched MLP | 0.263374 | 0.037196 | 0.448943 | 0.205783 | 0.379877 | 0.048693 | 403.323283 | 10.509213 | 0.046828 | 0.412286 |
| Retrospective oracle | 0.304372 | 0.078194 | 0.490265 | 0.230133 | 0.431474 | 0.100549 | 403.323283 | 11.149079 | 1.000000 | 0.217122 |
| Proximity | 0.256640 | 0.030462 | 0.444842 | 0.200037 | 0.377704 | 0.038324 | 403.323283 | 10.537688 | 0.031696 | 0.396435 |
| Random | 0.242363 | 0.016186 | 0.435043 | 0.189173 | 0.363604 | 0.023755 | 403.323283 | 3.341709 | -0.003757 | 0.126267 |
| Risk | 0.263487 | 0.037310 | 0.450676 | 0.206007 | 0.375783 | 0.038367 | 403.323283 | 10.706868 | 0.068818 | 0.534773 |
| Original spatial CNN | 0.264399 | 0.038221 | 0.448497 | 0.206078 | 0.376036 | 0.042305 | 403.323283 | 10.276382 | 0.053530 | 0.357801 |
| Ranking-only spatial CNN | 0.259506 | 0.033328 | 0.444828 | 0.203521 | 0.369315 | 0.041317 | 403.323283 | 9.700168 | 0.046080 | 0.347569 |
| Uncertainty | 0.263734 | 0.037556 | 0.450902 | 0.206392 | 0.375379 | 0.038725 | 403.323283 | 10.678392 | 0.068351 | 0.527337 |

Ablation differences are model-minus-comparator, in absolute AP percentage points:

| model | comparator | role | AP_gain_pp | CI_low_pp | CI_high_pp |
| --- | --- | --- | --- | --- | --- |
| hybrid_rank | linear | primary | -0.243283 | -0.950290 | 0.354108 |
| hybrid_rank | uncertainty | secondary | -0.309490 | -1.112810 | 0.317888 |
| spatial_rank | spatial | ablation | -0.489305 | -0.959954 | -0.020018 |
| hybrid_rank | hybrid_reg | ablation | -0.243283 | -0.950290 | 0.354108 |
| mlp | linear | ablation | 0.030227 | -0.382462 | 0.467694 |
| hybrid_rank | spatial | secondary | -0.375988 | -0.924468 | 0.123709 |
| hybrid_rank_seed2 | linear | replication | 0.043596 | -0.433026 | 0.527996 |
| hybrid_rank | hybrid_rank_seed2 | seed_variation | -0.286879 | -0.685556 | 0.111202 |

Use these paired results to judge ranking versus the original CNN and hybrid ranking versus hybrid regression. Smaller regression error or better top-one utility alone is not evidence of better downstream acquisition. Secondary/ablation intervals are unadjusted for multiple comparisons and should not be presented as independent confirmatory discoveries. Full model point estimates, AUBC and curves are retained, including negative outcomes. A neural correction can change recommendations without improving them; mean selected-pixel Jaccard with linear quantifies that difference.

The largest observed point-estimate modification contrast is **Feature-matched nonlinear MLP versus linear**, +0.030AP percentage points. This is an exploratory description, not a causal proof or a new test-selected model. If the selected hybrid checkpoint is epoch0, the validated output is exactly the linear fallback and no effective neural correction benefit is demonstrated.

![Budget comparison](results/figures/budget_performance.png)

![Objective ablations](results/figures/ranking_ablation.png)

## 6. Does more original training data help?

Nested750/1,500/3,000original-map subsets use identical validation maps. Each subset fits its own statistics, Ridge and grouped OOF anchors; mask variants are never counted as independent maps. The hybrid architecture/objective is selected before this experiment. All three fractions have the same maximum10epoch schedule but can stop by validation patience or the780-second per-fit cap. Selected checkpoints and achieved epochs are recorded.

| model | original_maps | validation_normalized_aubc | validation_ap20 |
| --- | --- | --- | --- |
| linear | 750 | 0.280472 | 0.290655 |
| linear | 1500 | 0.283455 | 0.294668 |
| linear | 3000 | 0.284287 | 0.295268 |
| hybrid_rank | 750 | 0.283364 | 0.291411 |
| hybrid_rank | 1500 | 0.284213 | 0.291594 |
| hybrid_rank | 3000 | 0.285666 | 0.294987 |

These are actual downstream validation curves, not training regression loss. Three nested points and one seed per subset do not establish a general scaling law or a statistically reliable plateau. Non-monotonic curves must remain visible. The full-data chosen architecture also has an independently initialized second seed; its test comparison is shown above, not used to select the primary seed or replace a model after testing.

The hybrid-minus-matching-linear AUBC gaps at750/1,500/3,000maps are [0.002891799939866657, 0.0007571988104951299, 0.0013786159738205517]. Increasing hybrid performance can arise from a better Ridge anchor; only this matched gap addresses an additional neural contribution. The hybrid full-minus750-map AUBC change is +0.002302; the corresponding linear change is +0.003815. These measured three-point differences do not establish hypothetical gains beyond3,000maps.

Both models improve over750→3,000maps, but the linear anchor improves more; this does not support disproportionate neural data scaling.

Normalized fresh-test AUBC (trapezoidal0–30%, divided by0.3):

| model | normalized_aubc |
| --- | --- |
| combined | 0.256075 |
| hybrid_rank | 0.253041 |
| hybrid_rank_seed2 | 0.255089 |
| hybrid_reg | 0.255624 |
| linear | 0.255624 |
| mlp | 0.255617 |
| oracle | 0.293190 |
| proximity | 0.251081 |
| random | 0.238641 |
| risk | 0.255919 |
| spatial | 0.255446 |
| spatial_rank | 0.252790 |
| uncertainty | 0.255706 |

The smallest evaluated hybrid recovery budget reaching the linear20%globalAP point estimate is 0.3. This discrete curve check alone does not establish statistically comparable quality with fewer observations; no interpolation or monotonicity assumption was imposed.

![Original-map learning curves](results/figures/data_learning_curve.png)

## 7. Is forecasting the bottleneck?

On the earlier inspected test, linear captured only 51.0% of the retrospective oracle gain over initial forecasting; oracle-minus-linear AP was 0.04073. On the fresh test the corresponding oracle/linear AP values are 0.304372/0.263072. This indicates selection headroom under the existing forecaster; it does **not** demonstrate that observable inputs contain enough information to learn oracle decisions. Many improvements are very small, losses are heavy-tailed, and region interactions differ from isolated labels.

Fresh-test full-information AP is 0.287072; retrospective20%oracle minus full-information AP is +0.017300. Full information is not guaranteed to outperform selected partial information in an imperfect learned model. This diagnoses non-monotonic forecast behavior, not a physical benefit of missing data. A separate phase could study missingness calibration and forecast robustness, but no forecasting weights or cached training labels were changed here.

Training labels contain 185,454positive, 178,735negative and 6,170near-zero balanced-loss gains (tolerance1e-6). AP labels have 80,086near-zero candidates among 327,275defined candidates. The top1%of positive candidates account for 42.6%of positive balanced-loss gain mass and 29.9%of positive AP-gain mass. These tails and state-dependent scale make near-zero regression predictions plausible, not a demonstrated sole failure mechanism. No automatic forecaster retraining was undertaken; changing it would invalidate the cached teacher labels and deserves a separate phase.

## 8–9. Conventional comparisons and statistical reliability

The strongest conventional strategy at20%was selected on validation as **uncertainty**, before fresh test inference. Its hybrid comparison is in the paired table. All maps and deteriorations are included. Global pixelAP is primary, exact for float16-rounded scores; float32 macroAP omits only no-positive cases where AP is undefined. Negative-only cases remain in globalAP, costs, loss and confusion metrics. The bootstrap uses500paired original-map samples, with all3visibility scenarios together; event-level independence cannot be claimed. Primary hybrid-vs-linear at20%is fixed; secondary tests and subgroups are exploratory, without multiplicity correction.

`results/subgroups.csv` contains sample counts and hybrid-minus-linear macroAP across low/high missingness, fire size, obstruction pattern, no visible fire, disconnected current-fire components (4-connectivity), substantial growth and oracle opportunity. Fire-size32/growth16thresholds are fixed from the existing protocol; high/low opportunity threshold is fixed from acquisition-validation labels. Subgroup differences are not evidence of universal superiority. Successful and unsuccessful correction cases are shown, with an illustration-only minimum16current/growth-pixel filter where feasible; all small fires remain evaluated.

![Successful correction](results/figures/hybrid_success.png)

![Unsuccessful correction](results/figures/hybrid_failure.png)

## Computational cost

| strategy | parameters | historical_or_phase2_training_seconds | new_phase2_training | acquisition_only_mean_ms | acquisition_only_p95_ms | end_to_end_mean_ms | samples |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Existing linear | 40 | 0.166420 | False | 27.090242 | 36.131675 | 55.735917 | 24 |
| Original spatial CNN | 78465 | 1221.821367 | False | 9.868542 | 13.834905 | 37.227837 | 24 |
| Feature-matched MLP | 4673 | 61.948516 | False | 26.732988 | 37.650115 | 54.566008 | 24 |
| Ranking-only spatial CNN | 78465 | 645.839144 | True | 10.094912 | 12.334950 | 36.594138 | 24 |
| Hybrid · regression | 79745 | 402.040473 | True | 33.628317 | 52.254435 | 60.752975 | 24 |
| Hybrid · ranking | 79745 | 784.561678 | True | 34.200221 | 49.625885 | 62.240467 | 24 |
| Uncertainty | 0 | 0.000000 | False | 1.675179 | 2.363910 | 29.802742 | 24 |

Timing includes each strategy's actual required engineered-feature construction, shared initial forecast and updated forecast; the full pipeline is measured directly, not inferred by counting calls. Twelvevalidation maps, randomized method order, one discarded warm-up and two measured repetitions provide24samples/method. No real observation-collection latency is modeled. Memory is sampled process RSS, not a causal per-model allocation; runtime metadata records exact measurements. Shared forecaster/old checkpoints require no Phase2 fitting. Hybrid adds engineered-feature work to CNN work; parameter count alone does not predict latency. All runs use CPU/fourTorch threads; no GPU speedup is measured or claimed.

The benchmark process RSS peak was 341.5MiB, including loaded comparison models and data. Training process-tree memory and overall invocation duration are recorded by the independent pipeline in `results/runtime.json` and appended below after completion.

## 10–12. Resources, presentation claims and limitations

Additional data or GPU time are hypotheses, not measured improvements. The nested downstream curves, validation histories and second full-data seed are the relevant evidence. GPU hardware would plausibly accelerate convolution, but it cannot be assumed to resolve label observability, per-map/globalAP mismatch, teacher noise, overfitting or multi-region interaction errors. More independent incident-diverse data are preferable to more masks of the same maps.

Presentation claim: **we tested whether linear utility and spatial neural corrections complement one another, using grouped OOF anchors, controlled objectives, untouched maps and measured downstream forecasts/compute.** Present the primary interval and all controls, not only the best example or regression loss. The primary interval includes zero; superiority over linear is not established. The linear model remains a strong benchmark; no positive outcome is forced.

Supported outcome interpretation: Outcome A is not established; linear remains a competitive practical choice under this experiment (a qualified Outcome D, not proof that no nonlinear relationship is learnable). Outcome B is not reliably established for the hybrid-ranking contrast. Outcome C (data-limited neural scaling) is at most a hypothesis from three nested validation points and must be assessed using the matched-linear gaps; greater future-data or GPU gains are not demonstrated. Any superiority statement remains limited to the reported comparator/budget/metric, not all methods or scenarios.

Disclose the199-map-scale holdout, lack of incident/geographic independence verification, reuse of previously inspected validation data, one seed per learning-curve subset, two full-data seeds only for the chosen hybrid, unequal achieved early-stopping epochs, synthetic visibility and simulated exact-pixel surveys, single-region teacher labels versus multi-block deployment, AP target/global-metric mismatch, float16histogram ties, and the oracle's privileged/non-optimal nature. “Regret” is the signed AP difference from a retrospective single-region ranking, not regret to an optimal joint acquisition policy. AUBC is trapezoidal over0/5/10/20/30%and divided by0.3; it is not full0–100%area. Budget-equivalence claims require curve support and do not imply real survey-time savings.

## Deliverables and preservation

Code/checkpoints/splits/logs are confined to `firescout_phase2`. The prior final/pilot files are inventoried and verified unchanged, excluding interpreter caches. `results/verification.json` checks preservation, untouched IDs, selection timestamp, equal costs and exact zero-correction initialization. `results/learning_curves.csv`, `test_aubc.csv`, `per_scenario_metrics.csv`, `subgroups.csv`, confidence intervals and raw efficiency samples preserve underlying numerical evidence. Representative priority/correction/selection/forecast arrays are saved as NPZ for later dashboard integration. The existing dashboard was intentionally not rebuilt or changed during Phase2.

Exact execution/resume instructions are in `README.md`; `STATUS.md` and `current_job.json` record recoverable progress. No third-party pretrained model was downloaded. U-Net/CNN/Ridge/Huber/pairwise ranking/active acquisition are established methods; the contribution is this original hybrid implementation and its controlled wildfire-observation study.

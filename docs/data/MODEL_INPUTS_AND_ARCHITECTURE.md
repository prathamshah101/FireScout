# Exact model inputs and architecture

This reference describes the actual frozen final models, not a new design. Definitions: `../firescout_final/final_core.py`, `../active_sensing/common.py`, final training scripts and `../firescout_phase2/phase2.py`. Exact PyTorch layer representations and counts are saved in `results/model_inventory.json`. Input order is zero-based below.

## Forecasting network —77,745 trainable parameters

Input **[B,15,64,64]**, one current daily observation, not a temporal sequence. Channels 0–10 are elevation, wind direction (`th`), wind speed (`vs`), minimum/maximum temperature (`tmmn`,`tmmx`), specific humidity (`sph`), precipitation (`pr`), drought PDSI, vegetation NDVI, population and energy-release component. Channels 11/12 are valid wind cosine/sine;13 is visible-fire binary;14 is observation validity. Dataset `PrevFireMask` supplies current-day observations; `FireMask` supplies the next-day training/evaluation target. No verified fire age, incident ID, time series, future target or exact original total-fire count is an inference channel.

| channel | meaning | forecaster | spatial_acquisition |
| --- | --- | --- | --- |
| 0 | elevation | True | True |
| 1 | th | True | True |
| 2 | vs | True | True |
| 3 | tmmn | True | True |
| 4 | tmmx | True | True |
| 5 | sph | True | True |
| 6 | pr | True | True |
| 7 | pdsi | True | True |
| 8 | NDVI | True | True |
| 9 | population | True | True |
| 10 | erc | True | True |
| 11 | wind_cos_valid | True | True |
| 12 | wind_sin_valid | True | True |
| 13 | visible_fire | True | True |
| 14 | fire_observation_validity | True | True |
| 15 | forecast_probability | False | True |
| 16 | forecast_binary_entropy | False | True |
| 17 | distance_to_visible_fire/91 | False | True |
| 18 | grid_x[-1,1] | False | True |
| 19 | grid_y[-1,1] | False | True |
| 20 | recoverable_missing_pixel | False | True |

Visible fire is 1 only when current>0 and available. Known non-fire is fire 0/valid 1. Natural unknown and artificially hidden values are both fire 0/valid 0: **the forecaster does not distinguish their causes**. The acquisition network additionally sees recoverability, which marks only artificially hidden originally known pixels; natural unknowns stay unrecoverable. Original recorded fire counts are retrospective metadata only.

Normalization uses forecast-training maps only: per-variable 0.001/0.999 robust clipping bounds, training mean/std, normalized values clipped±6. Temperature 0 is treated as missing; direction outside 0–360 or nonfinite is missing. Missing environmental values become normalized 0(training mean). Valid direction has derived cosine/sine; invalid direction has both 0. Individual environmental missingness masks are not separately supplied. Linear engineered wind circular features retain the original helper's raw-angle convention; no claim of physically calibrated wind bearings is made.

U-Net: two 3×3 Conv→GroupNorm(4 groups)→ReLU layers per block; encoder 15→12 at 64², average-pool 2 then 12→24 at 32², average-pool 2 then 24→32 at 16². Residual context 32→48(k3,dilation 2,padding 2)→GN 4→ReLU→32(k3,dilation 4,padding 4), added to bottleneck. Bilinear upsample/concat 24-channel skip gives 56→24 decoder block; upsample/concat 12-channel skip gives 36→12 decoder block;1×1 Conv 12→1. `forward` outputs logits **[B,64,64]**. Inference uses sigmoid after a validation-fitted positive affine-logit calibration. Fixed final threshold is 0.15 for IoU/error maps; AP uses continuous probabilities.

Fitted on 6,000 original maps, warm-started from our own pilot; not a downloaded third-party pretrained wildfire model. Objective: valid-target weighted BCE with positive weight 10, newly active positive multiplier 1.25 when current==0 and next-day>0, plus 0.3 mean soft Dice. Targets-1 are excluded. AdamWlr 0.0003, weight decay 0.0001, gradient clipping 5, batch 32, up to 16 epochs/patience 5. Training masks independently sample 0/25/50/75/100% with probabilities 0.15/0.20/0.30/0.25/0.10 and cloud/multiple/regional patterns. Forecast validation has 766 evaluable maps (768 initially loaded,2 all-unknown targets contributed no pixels); best checkpoint epoch 11. Calibration/threshold use validation, not test. Phase 1 test 599 maps and Phase 2 test 199 maps are distinct cohorts, never pooled here.

## Original spatial utility CNN —78,465 parameters

Input **[B,21,64,64]**: the 15 observable forecast-input channels above plus initial forecast probability, binary entropy, normalized Euclidean distance to visible fire, grid x/y and recoverability. Forecast entropy is `−p log₂p −(1−p)log₂(1−p)`; it is deterministic, not a Bayesian epistemic estimate. Distance is EDT to visible positive fire divided by 91; with no visible fire the entire distance channel is 1. There is **no explicit scalar visible-fire count/density** in this CNN. The binary fire map contains spatial fire evidence, but we do not claim what internal features it learns.

Encoder Conv/GN 4/ReLU sequence:21→24(k3,s1);24→32(k3,s2);32→48(k3,d2);48→48(k3,s2);48→64(k3,d2). Spatial sizes 64→32→32→16→16. Adaptive average pool to 8×8 provides 64 local channels; global mean 64 channels is broadcast and concatenated for 128 channels.1×1 head 128→32→1 with ReLU between. Output **[B,8,8]**,64 signed utility scores, not fire probabilities. Nominal convolutional receptive field is 33 pixels before local pooling,37 after its 2×2 pooling. GroupNorm's spatial statistics and explicit global context make the strict effective dependence patch-wide. The earlier shorthand “37 before pooling” should not be used.

Feature caches use float 16 spatial inputs converted to float 32 consistently for scoring. Ineligible blocks are masked from ranking/loss. Candidate regions are an 8×8 grid of 8×8 pixels. Score all candidates once; sort descending; reveal eligible pixels in that order, randomizing within each block with a fixed seed and using a partial final block to spend exactly `round(budget×initially_missing_recoverable_count)`pixels. Natural unknowns cannot be acquired. Ranking is static, not iteratively recomputed after each reveal.

## Utility supervision and losses

The final forecaster is frozen first. On 3,000 original acquisition-training maps disjoint from all forecasting fitting (including pilot warm-start fitting),3 visibility states/map yield 9,000 states and 370,359 eligible candidate labels. Each candidate is revealed independently from original current-day truth, then the same forecaster predicts again. Future fire labels score the resulting improvement **only for supervision**. No hidden current values or next-day labels enter inference features.200 acquisition-validation maps select checkpoints;199 strategy-validation maps existed in Phase 1, with a fixed 64-map subset used for Phase 2 architecture/budget-curve selection.

Target is 0.7 standardized per-map AP gain +0.3 standardized balanced-loss reduction. No-positive next-day maps have undefined per-map AP and fall back to balanced loss. Balanced loss averages positive-class and negative-class mean log losses where those classes exist. Training scales come from training labels. Original CNN/feature-matched MLP use Huber plus 0.3 gain-weighted within-state pairwise logistic ranking; retain negative utilities. AdamWlr 0.0007/weight decay 0.0001, gradient clipping 5; CNNbatch 8, MLPbatch 64. Best validation top-ranked candidate AP gain selects checkpoints. This surrogate is not identical to global pooled-pixel AP or joint multi-block utility.

## Linear and conventional strategies

Ridge uses 39 engineered features, standardized using acquisition-training feature mean/std, score `((features−mean)/std)·coef + intercept`, alpha 10,40 coefficients including intercept. It fits the same combined utility target with squared-error Ridge. Features are candidate whole-block environmental means/stds, local visible-fire/valid fractions, recoverable-pixel risk/entropy/distance summaries, block coordinates, global visible-fire/missing fractions, raw-direction circular wind means/alignment with the visible-fire centroid, and recoverable fraction. No visible fire: distance mean/min=1 and centroid defaults to patch center; proximity falls back to risk. These are engineered representations, so linear versus original CNN is **not feature-matched**.

Exact feature order:

1. `elevation_mean`
2. `th_mean`
3. `vs_mean`
4. `tmmn_mean`
5. `tmmx_mean`
6. `sph_mean`
7. `pr_mean`
8. `pdsi_mean`
9. `NDVI_mean`
10. `population_mean`
11. `erc_mean`
12. `elevation_std`
13. `th_std`
14. `vs_std`
15. `tmmn_std`
16. `tmmx_std`
17. `sph_std`
18. `pr_std`
19. `pdsi_std`
20. `NDVI_std`
21. `population_std`
22. `erc_std`
23. `observed_fire`
24. `valid_fraction`
25. `risk`
26. `risk_max`
27. `risk_std`
28. `entropy`
29. `entropy_std`
30. `distance`
31. `distance_min`
32. `cx`
33. `cy`
34. `global_fire`
35. `global_missing`
36. `wind_cos`
37. `wind_sin`
38. `wind_alignment`
39. `recoverable_fraction`

Uncertainty averages **next-day forecast binary entropy over eligible missing pixels in each region**; it is not current-fire reconstruction entropy. Risk averages next-day probabilities there. Proximity uses minimum visible-fire distance there (risk fallback if none visible). Phase 2 random draws 64 uniform scores with `rng(seed)`, then ranks eligible candidate IDs; it is region-based random acquisition, not uniform-pixel sampling. The dashboard now uses that same convention. Combined risk/uncertainty averages their valid-candidate min-max-normalized scores.

## Other preserved models

Feature-matched MLP 39→64→32→1 has 4,673 parameters; its source is the existing final pooled-control checkpoint. Ranking-only CNN has the same 78,465 parameter spatial architecture, trained from scratch with sampled pairwise loss. Hybrids have 79,745 trainable correction parameters plus 40 frozen Ridge coefficients: same spatial encoder, local/global 128 channels concatenated with 39 candidate features and 1 linear-score channel,1×1 head 168→32→1, final layer initially zero. Final score=linear+correction. Three-fold original-map-grouped OOF linear predictions anchor training. Huber and ranking hybrids share correction penalty 0.01. Ranking uses 64 sampled pairs/state, standardized utility differences>0.05, gain-weighted logistic loss on the combined score. Phase 2 regression validation selected epoch 0(linear fallback); ranking primary selected epoch 5, with a second fixed seed also reported. No retraining occurs in this final analysis.

The preserved pilot bundle has a different 13-channel 49,705 parameter forecaster and pooled utility MLP; it remains a fallback and is explicitly labeled. It must not be substituted for the final forecaster in claimed Phase 2 results.

**Utility is not hidden-fire detection:** a useful survey can reveal only non-fire and still alter false-positive forecasts. Finding fire can also worsen an imperfect forecaster. No exact unmasked total count is supplied to improve discovery. No unsupported internal feature-reliance or physical-fire-simulation claim is made.

"""Measured final reports, professor Q&A, provenance and presentation handoff."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *

def md(frame,columns):
    def fmt(v):
        if pd.isna(v):return 'N/A'
        return f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(fmt(row[k]) for k in columns)+' |' for _,row in frame.iterrows()])
def write(name,text):
    # Keep executable code/inline identifiers exact; improve number/unit spacing in prose.
    import re
    output=[];fenced=False
    for line in text.splitlines():
        if line.strip().startswith('```'):fenced=not fenced;output.append(line);continue
        if not fenced:
            parts=re.split(r'(`[^`]*`)',line)
            for i in range(0,len(parts),2):
                s=re.sub(r'([A-Za-z]{2,})(\d)',r'\1 \2',parts[i]);s=re.sub(r'(\d)(?![eE][+-]?\d)([A-Za-z])',r'\1 \2',s);s=re.sub(r'%(?=[A-Za-z])','% ',s);parts[i]=s
            line=''.join(parts)
        output.append(line)
    (ROOT/name).write_text('\n'.join(output)+'\n',encoding='utf8')

def extra_metrics():
    d=pd.read_csv(ROOT/'results/individual_scenarios.csv');records=[];rng=np.random.default_rng(20261201)
    zero=d[d.visibility=='0%'];ids=np.sort(zero['index'].unique());rr=np.random.default_rng(51222027);weights=np.stack([np.bincount(z,minlength=len(ids)) for z in rr.integers(0,len(ids),size=(500,len(ids)))]);parts={}
    for name in METHODS:
        a=zero[zero.method==name].copy();a['discovered']=(a.recovered_fire_count>0).astype(int);s=a.groupby('index').agg(recovered=('recovered_fire_count','sum'),hidden=('hidden_fire_count','sum'),discovered=('discovered','sum'),scenarios=('scenario','size')).reindex(ids);parts[name]=dict(rate=(weights@s.recovered)/(weights@s.hidden),discovery=(weights@s.discovered)/(weights@s.scenarios),count=(weights@s.recovered)/(weights@s.scenarios))
    paired=[dict(method=name,comparator='random',original_maps=len(ids),scenarios=int(len(zero[zero.method==name])),pooled_recovery_difference_ci_pp=100*np.quantile(parts[name]['rate']-parts['random']['rate'],[.025,.975]),discovery_probability_difference_ci_pp=100*np.quantile(parts[name]['discovery']-parts['random']['discovery'],[.025,.975]),mean_recovered_count_difference_ci=np.quantile(parts[name]['count']-parts['random']['count'],[.025,.975])) for name in METHODS if name!='random']
    save(ROOT/'results/completely_hidden_paired_intervals.json',dict(comparisons=paired,policy='Exploratory paired original-map bootstrap,500replicates; zero-visible group only; no multiplicity adjustment.'))
    for group,subset in [('All hidden-fire scenarios',d[d.hidden_fire_count>0])]+[(sz,d[(d.visibility=='0%')&(d.fire_size==sz)]) for sz in SIZE]:
        for name in METHODS:
            a=subset[subset.method==name]
            if not len(a):continue
            ids=np.sort(a['index'].unique());lookup={v:k for k,v in enumerate(ids)};ix=np.array([lookup[v] for v in a['index']]);numerator=np.bincount(ix,weights=(a.recovered_fire_count>0).astype(float),minlength=len(ids));denominator=np.bincount(ix,minlength=len(ids));weights=np.stack([np.bincount(z,minlength=len(ids)) for z in rng.integers(0,len(ids),size=(300,len(ids)))]) if len(ids)>=5 else None;ci=np.quantile((weights@numerator)/(weights@denominator),[.025,.975]) if weights is not None else [np.nan,np.nan]
            records.append(dict(group=group,method=name,scenarios=len(a),original_maps=len(ids),probability_any_fire_recovered=float((a.recovered_fire_count>0).mean()),discovery_ci_low=ci[0],discovery_ci_high=ci[1],mean_recovered_fire_count=float(a.recovered_fire_count.mean()),pooled_hidden_fire_recovery_rate=float(a.recovered_fire_count.sum()/a.hidden_fire_count.sum()),mean_individual_hidden_fire_recovery_rate=float(a.hidden_fire_recovery_rate.mean()),mean_defined_ap_gain_pp=float(a.ap_gain.mean()*100),ap_defined=int(a.ap_gain.notna().sum())))
    pd.DataFrame(records).to_csv(ROOT/'results/hidden_discovery_by_size.csv',index=False)
    cross=[]
    for (name,discovered),a in d.assign(found_fire=d.recovered_fire_count>0).groupby(['method','found_fire']):
        good=a.ap_gain.notna();delta=a.ap_gain[good];cross.append(dict(method=name,found_recorded_fire=bool(discovered),scenarios=len(a),ap_defined=int(good.sum()),improved=int((delta>TOL).sum()),worsened=int((delta< -TOL).sum()),unchanged=int((abs(delta)<=TOL).sum()),mean_ap_gain_pp=float(delta.mean()*100)))
    pd.DataFrame(cross).to_csv(ROOT/'results/discovery_forecast_crosstab.csv',index=False)
    old=cached_rows();full=old[old.method=='full'].copy();full.to_csv(ROOT/'results/full_information_scenarios.csv',index=False);supp=old[(old.budget==.2)&~old.method.isin(METHODS)];supp=supp.join(pd.read_csv(ROOT/'results/scenario_catalog.csv').set_index(['index','scenario'])[['visibility','fire_size']],on=['index','scenario']);supp.groupby(['method','visibility','fire_size'],as_index=False).agg(scenarios=('index','size'),original_maps=('index','nunique'),ap_defined=('ap','count'),mean_individual_ap_gain=('ap_gain','mean')).to_csv(ROOT/'results/supplementary_macro_groups.csv',index=False);pd.read_csv(P2/'results/test_metrics.csv').to_csv(ROOT/'results/phase2_all_models_cached_metrics.csv',index=False)
    return pd.DataFrame(cross),full

def models():
    channels=p.ENV+['wind_cos_valid','wind_sin_valid','visible_fire','fire_observation_validity','forecast_probability','forecast_binary_entropy','distance_to_visible_fire/91','grid_x[-1,1]','grid_y[-1,1]','recoverable_missing_pixel']
    pd.DataFrame([dict(channel=i,meaning=label,forecaster=i<15,spatial_acquisition=True) for i,label in enumerate(channels)]).to_csv(ROOT/'results/model_channels.csv',index=False)
    inventory={}
    for name in ['linear','spatial','mlp','spatial_rank','hybrid_reg','hybrid_rank','hybrid_rank_seed2']:
        model,_=q.load_model(name);inventory[name]=dict(parameters=sum(v.numel() for v in model.parameters()),architecture=str(model)) if hasattr(model,'parameters') else dict(parameters=40,architecture='Ridge:39standardizedfeatures +intercept; alpha10')
    fore=f.load_forecaster();inventory['forecaster']=dict(parameters=sum(v.numel() for v in fore.parameters()),architecture=str(fore));save(ROOT/'results/model_inventory.json',inventory)
    feature_names='\n'.join(f'{i+1}. `{name}`' for i,name in enumerate(p.FEATURE_NAMES))
    write('MODEL_INPUTS_AND_ARCHITECTURE.md',f'''# Exact model inputs and architecture

This reference describes the actual frozen final models, not a new design. Definitions: `../firescout_final/final_core.py`, `../active_sensing/common.py`, final training scripts and `../firescout_phase2/phase2.py`. Exact PyTorch layer representations and counts are saved in `results/model_inventory.json`. Input order is zero-based below.

## Forecasting network —77,745trainable parameters

Input **[B,15,64,64]**, one current daily observation, not a temporal sequence. Channels0–10 are elevation, wind direction (`th`), wind speed (`vs`), minimum/maximum temperature (`tmmn`,`tmmx`), specific humidity (`sph`), precipitation (`pr`), drought PDSI, vegetation NDVI, population and energy-release component. Channels11/12 are valid wind cosine/sine;13is visible-fire binary;14is observation validity. Dataset `PrevFireMask` supplies current-day observations; `FireMask` supplies the next-day training/evaluation target. No verified fire age, incident ID, time series, future target or exact original total-fire count is an inference channel.

{md(pd.read_csv(ROOT/'results/model_channels.csv'),['channel','meaning','forecaster','spatial_acquisition'])}

Visible fire is1only when current>0and available. Known non-fire is fire0/valid1. Natural unknown and artificially hidden values are both fire0/valid0: **the forecaster does not distinguish their causes**. The acquisition network additionally sees recoverability, which marks only artificially hidden originally known pixels; natural unknowns stay unrecoverable. Original recorded fire counts are retrospective metadata only.

Normalization uses forecast-training maps only: per-variable0.001/0.999robust clipping bounds, training mean/std, normalized values clipped±6. Temperature0is treated as missing; direction outside0–360or nonfinite is missing. Missing environmental values become normalized0(training mean). Valid direction has derived cosine/sine; invalid direction has both0. Individual environmental missingness masks are not separately supplied. Linear engineered wind circular features retain the original helper's raw-angle convention; no claim of physically calibrated wind bearings is made.

U-Net: two3×3Conv→GroupNorm(4groups)→ReLU layers per block; encoder15→12at64², average-pool2then12→24at32², average-pool2then24→32at16². Residual context32→48(k3,dilation2,padding2)→GN4→ReLU→32(k3,dilation4,padding4), added to bottleneck. Bilinear upsample/concat24-channel skip gives56→24decoder block; upsample/concat12-channel skip gives36→12decoder block;1×1Conv12→1. `forward` outputs logits **[B,64,64]**. Inference uses sigmoid after a validation-fitted positive affine-logit calibration. Fixed final threshold is0.15for IoU/error maps; AP uses continuous probabilities.

Fitted on6,000original maps, warm-started from our own pilot; not a downloaded third-party pretrained wildfire model. Objective: valid-target weighted BCE with positive weight10, newly active positive multiplier1.25when current==0and next-day>0, plus0.3mean soft Dice. Targets-1are excluded. AdamWlr0.0003, weight decay0.0001, gradient clipping5, batch32, up to16epochs/patience5. Training masks independently sample0/25/50/75/100%with probabilities0.15/0.20/0.30/0.25/0.10and cloud/multiple/regional patterns. Forecast validation has766evaluable maps (768initially loaded,2all-unknown targets contributed no pixels); best checkpoint epoch11. Calibration/threshold use validation, not test. Phase1test599maps and Phase2test199maps are distinct cohorts, never pooled here.

## Original spatial utility CNN —78,465parameters

Input **[B,21,64,64]**: the15observable forecast-input channels above plus initial forecast probability, binary entropy, normalized Euclidean distance to visible fire, grid x/y and recoverability. Forecast entropy is `−p log₂p −(1−p)log₂(1−p)`; it is deterministic, not a Bayesian epistemic estimate. Distance is EDT to visible positive fire divided by91; with no visible fire the entire distance channel is1. There is **no explicit scalar visible-fire count/density** in this CNN. The binary fire map contains spatial fire evidence, but we do not claim what internal features it learns.

Encoder Conv/GN4/ReLU sequence:21→24(k3,s1);24→32(k3,s2);32→48(k3,d2);48→48(k3,s2);48→64(k3,d2). Spatial sizes64→32→32→16→16. Adaptive average pool to8×8provides64local channels; global mean64channels is broadcast and concatenated for128channels.1×1head128→32→1with ReLU between. Output **[B,8,8]**,64signed utility scores, not fire probabilities. Nominal convolutional receptive field is33pixels before local pooling,37after its2×2pooling. GroupNorm's spatial statistics and explicit global context make the strict effective dependence patch-wide. The earlier shorthand “37before pooling” should not be used.

Feature caches use float16spatial inputs converted to float32consistently for scoring. Ineligible blocks are masked from ranking/loss. Candidate regions are an8×8grid of8×8pixels. Score all candidates once; sort descending; reveal eligible pixels in that order, randomizing within each block with a fixed seed and using a partial final block to spend exactly `round(budget×initially_missing_recoverable_count)`pixels. Natural unknowns cannot be acquired. Ranking is static, not iteratively recomputed after each reveal.

## Utility supervision and losses

The final forecaster is frozen first. On3,000original acquisition-training maps disjoint from all forecasting fitting (including pilot warm-start fitting),3visibility states/map yield9,000states and370,359eligible candidate labels. Each candidate is revealed independently from original current-day truth, then the same forecaster predicts again. Future fire labels score the resulting improvement **only for supervision**. No hidden current values or next-day labels enter inference features.200acquisition-validation maps select checkpoints;199strategy-validation maps existed in Phase1, with a fixed64-map subset used for Phase2architecture/budget-curve selection.

Target is0.7standardized per-map AP gain +0.3standardized balanced-loss reduction. No-positive next-day maps have undefined per-map AP and fall back to balanced loss. Balanced loss averages positive-class and negative-class mean log losses where those classes exist. Training scales come from training labels. Original CNN/feature-matched MLP use Huber plus0.3gain-weighted within-state pairwise logistic ranking; retain negative utilities. AdamWlr0.0007/weight decay0.0001, gradient clipping5; CNNbatch8, MLPbatch64. Best validation top-ranked candidate AP gain selects checkpoints. This surrogate is not identical to global pooled-pixel AP or joint multi-block utility.

## Linear and conventional strategies

Ridge uses39engineered features, standardized using acquisition-training feature mean/std, score `((features−mean)/std)·coef + intercept`, alpha10,40coefficients including intercept. It fits the same combined utility target with squared-error Ridge. Features are candidate whole-block environmental means/stds, local visible-fire/valid fractions, recoverable-pixel risk/entropy/distance summaries, block coordinates, global visible-fire/missing fractions, raw-direction circular wind means/alignment with the visible-fire centroid, and recoverable fraction. No visible fire: distance mean/min=1and centroid defaults to patch center; proximity falls back to risk. These are engineered representations, so linear versus original CNN is **not feature-matched**.

Exact feature order:

{feature_names}

Uncertainty averages **next-day forecast binary entropy over eligible missing pixels in each region**; it is not current-fire reconstruction entropy. Risk averages next-day probabilities there. Proximity uses minimum visible-fire distance there (risk fallback if none visible). Phase2random draws64uniform scores with `rng(seed)`, then ranks eligible candidate IDs; it is region-based random acquisition, not uniform-pixel sampling. The dashboard now uses that same convention. Combined risk/uncertainty averages their valid-candidate min-max-normalized scores.

## Other preserved models

Feature-matched MLP39→64→32→1has4,673parameters; its source is the existing final pooled-control checkpoint. Ranking-only CNN has the same78,465parameter spatial architecture, trained from scratch with sampled pairwise loss. Hybrids have79,745trainable correction parameters plus40frozen Ridge coefficients: same spatial encoder, local/global128channels concatenated with39candidate features and1linear-score channel,1×1head168→32→1, final layer initially zero. Final score=linear+correction. Three-fold original-map-grouped OOF linear predictions anchor training. Huber and ranking hybrids share correction penalty0.01. Ranking uses64sampled pairs/state, standardized utility differences>0.05, gain-weighted logistic loss on the combined score. Phase2regression validation selected epoch0(linear fallback); ranking primary selected epoch5, with a second fixed seed also reported. No retraining occurs in this final analysis.

The preserved pilot bundle has a different13-channel49,705parameter forecaster and pooled utility MLP; it remains a fallback and is explicitly labeled. It must not be substituted for the final forecaster in claimed Phase2results.

**Utility is not hidden-fire detection:** a useful survey can reveal only non-fire and still alter false-positive forecasts. Finding fire can also worsen an imperfect forecaster. No exact unmasked total count is supplied to improve discovery. No unsupported internal feature-reliance or physical-fire-simulation claim is made.
''')

def main():
    stage('final scientific documentation');cross,full=extra_metrics();models();recovery=read(ROOT/'results/recovery.json');overall=pd.read_csv(ROOT/'results/aggregate_metrics.csv');visibility_table=pd.read_csv(ROOT/'results/visibility_metrics.csv');size_table=pd.read_csv(ROOT/'results/fire_size_metrics.csv');contrasts=pd.read_csv(ROOT/'results/paired_contrasts.csv');catalog=pd.read_csv(ROOT/'results/scenario_catalog.csv');joint=catalog.pivot_table(index='fire_size',columns='visibility',values='case_id',aggfunc='count',fill_value=0).reindex(index=SIZE[:4],columns=VIS[:6],fill_value=0);joint.to_csv(ROOT/'results/size_visibility_counts.csv');checks=read(ROOT/'results/numerical_verification.json');app=read(ROOT/'results/app_verification.json');sensitivity=pd.read_csv(ROOT/'results/sensitivity_summary.csv') if (ROOT/'results/sensitivity_summary.csv').exists() else pd.DataFrame();demos=read(ROOT/'results/demo_manifest.json');cnn=overall[overall.method=='spatial'].iloc[0];zero=visibility_table[visibility_table.group=='0%'];full_defined=full.ap_gain.notna();full_worse=int((full.ap_gain[full_defined]<-TOL).sum());original_counts=catalog.drop_duplicates('index').original_fire_count
    zero_cn=zero[zero.method=='spatial'].iloc[0];zero_random=zero[zero.method=='random'].iloc[0];zero_unc=zero[zero.method=='uncertainty'].iloc[0];top=sensitivity[sensitivity.group!='baseline'].sort_values('mean_selection_jaccard').head(1) if len(sensitivity) else pd.DataFrame();sensitivity_text=(f"Largest selected-pixel change in this fixed validation subset came from {top.group.iloc[0]}: mean Jaccard {top.mean_selection_jaccard.iloc[0]:.3f}. This is a conditional neutral-input perturbation result, not causal importance or proof of internal reliance.") if len(top) else 'Sensitivity was not executed; no feature-importance claim is made.'
    launch="& ./.venv/Scripts/python.exe -m streamlit run ./wildfire/firescout_final/dashboard/app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false"
    resume="& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final_analysis/scripts/run.py"
    actual=pd.DataFrame([dict(strategy=LABELS.get(n,n),global_ap=v,absolute_gain_pp=100*(v-recovery['verified_global_ap']['none']),relative_gain_percent=100*(v/recovery['verified_global_ap']['none']-1)) for n,v in recovery['verified_global_ap'].items()]);actual.to_csv(ROOT/'results/verified_aggregate_reference.csv',index=False)
    write('FINAL_ANALYSIS_REPORT.md',f'''# FireScout — final experimental analysis

## Objective and recovered status

Investigate whether intelligent acquisition of missing current-day observations improves a fixed next-day wildfire forecaster more effectively than random/conventional acquisition under the same pixel budget. This is not a claim to build the best wildfire simulator or operational drone system.

Phase2was already computationally complete:199previously unused official test maps ×3visibility variants=597scenarios; saved verification passed, preserving8,458prior files. Its runtime was66.65minutes with2,216MiBprocess-tree peak RSS (shared pages may double-count). No previous model training, test sweep or training-utility generation was restarted. Phase1's599-map experiment and pilot's600-map experiment remain separate historical evidence. Phase2is now inspected; all new subgroup/sensitivity interpretations are retrospective/exploratory, not another untouched confirmatory test.

No new training, architectures, datasets, dependency installation, paid APIs or GPUs were used. All trained checkpoints are unchanged. Targeted dashboard source backups are in `backups/`.

## Methodology and necessary extra inference

Primary budget is20%of **initially missing, originally known/recoverable** pixels, not20%of the whole geographical map or a drone operational limit. No claim that20%is optimal. Three fixed synthetic cloud-like/multiple-region/regional visibility variants conceal25/50/75%of map area. Fire visibility is a separate retrospective quantity. Natural unknowns are never revealed as truth. Every method shares the exact mask, source environment, candidates, forecaster and recovered-pixel count.

Saved per-map histograms pool three variants and cannot yield pooled AP inside categories that separate those variants. We therefore reconstructed only the five principal methods'20%predictions using cached scenario inputs and fixed checkpoints; this is necessary missing analysis, not repeated training or budget experimentation. It took {read(ROOT/'results/reconstruction.json')['seconds']:.1f}seconds. Maximum float32individual AP difference from saved results was {read(ROOT/'results/reconstruction.json')['max_float32_per_scenario_ap_difference_from_saved']:.3g}. Selected pixels and recovered-fire counts match cached results exactly. Other budgets, auxiliary models, individual AP/confusion metrics and existing utility labels were reused.

Pooled global AP uses float16-rounded scores and all known target pixels, including no-positive maps. Individual AP uses the saved float32values; it is undefined without positive next-day labels. {int(cnn.ap_defined_scenarios)}of597scenarios have defined individual AP; undefined cases remain in global metrics, recovery statistics and costs. Unchanged means |individual ΔAP|≤{TOL:g}. IoU uses the fixed validation threshold0.15. New-fire recall is restricted to known current non-fire pixels. Grouped bootstrap uses300paired resamples of original maps with all matching variants together; incident independence is unverified. CIs are unadjusted for multiple comparisons. Sparse means<10maps or<20scenarios; heatmaps mark these cells, with no interpolation. CIs are omitted below5maps.

Visibility bins are0%,(0,25%],(25,50%],(50,75%],(75,100%),100%; zero-original-fire maps are a separate category. Fire-size bins are1–5,6–20,21–100,>100pixels. There are {int((original_counts==0).sum())}zero-recorded-fire maps in this cohort. Observed size does not establish age. Original fire counts are used only for categorization/evaluation, never as new inference inputs.

Hidden-fire recovery in the main tables/graphs is sum(recovered fire)/sum(hidden fire), a pooled pixel-weighted rate. `hidden_discovery_by_size.csv` additionally gives mean individual recovery rates and discovery probabilities. If no recorded fire is hidden, rates are N/A, never zero.

## Verified aggregate results — same Phase2cohort

{md(actual,['strategy','global_ap','absolute_gain_pp','relative_gain_percent'])}

AP is not classification accuracy. Absolute AP percentage-point gain is100×(APafter−APbefore); relative percentage gain is100×(APafter/APbefore−1). Full recoverable information is a reference, not cost-matched20%acquisition. Oracle uses privileged next-day outcomes to rank single-region gains, is undeployable, and is not an optimal joint-budget upper bound.

New retrospective paired comparisons for the original spatial CNN:

{md(contrasts[contrasts.dimension=='overall'],['comparator','spatial_ap_difference_pp','ci_low_pp','ci_high_pp','original_maps'])}

The CNN improves global AP over no acquisition and random. There is no established superiority over uncertainty or linear. Phase2hybrid experiments remain negative/mixed evidence: primary ranking hybrid0.260639versus linear0.263072, difference−0.243pp, CI[−0.950,+0.354]pp; second seed0.263507. Original spatial CNN has the highest deployable point estimate in this holdout. Do not claim linear was universally superior just because its earlier cohort point estimate was higher.

## Initial recorded-fire visibility

{md(visibility_table[visibility_table.method=='spatial'],['group','scenarios','original_maps','fire_count_median','initial_global_ap','updated_global_ap','global_ap_gain_pp','global_gain_ci_low_pp','global_gain_ci_high_pp','mean_individual_ap_gain_pp','hidden_fire_recovery_rate'])}

CNN gains are not a monotonic function of visibility. The greatest group point gain is at low-but-nonzero visibility; zero-visible cases also improve. Higher visibility can leave less opportunity for acquisition. This is not evidence that hiding fire physically helps, or that the CNN internally depends on a particular cue. Initial performance, observed size, obstruction shape and remaining survey opportunity differ across groups.

## Observed fire size and joint confounding

{md(size_table[size_table.method=='spatial'],['group','scenarios','original_maps','global_ap_gain_pp','global_gain_ci_low_pp','global_gain_ci_high_pp','mean_individual_ap_gain_pp'])}

Medium/large observed fires have greater point gains than very small/small fires here, supporting a tentative association, not monotonic or causal superiority. Large has only16original maps; its global gain is lower than medium even though mean individual gain is higher. Joint results and paired CNN-minus-random/uncertainty/linear contrasts are in `joint_metrics.csv`/`paired_contrasts.csv`; sparse cells prohibit strong conditional conclusions. Zero/full visibility is common among very small fires; visibility alone cannot explain all differences. Exact size×visibility counts are in `size_visibility_counts.csv` and figure04. No small fire is labeled verified early-stage and no large fire verified mature.

## Completely hidden recorded fire

{md(zero,['method','scenarios','original_maps','probability_any_fire_recovered','mean_recovered_fire_count','hidden_fire_recovery_rate','global_ap_gain_pp','mean_individual_ap_gain_pp'])}

CNN recovers at least one fire pixel in {100*zero_cn.probability_any_fire_recovered:.1f}%of0%-visible scenarios, recovers {100*zero_cn.hidden_fire_recovery_rate:.1f}%of hidden fire pixels, versus {100*zero_random.hidden_fire_recovery_rate:.1f}%for actual region-based random and {100*zero_unc.hidden_fire_recovery_rate:.1f}%for uncertainty. These are empirical results, not proof of hidden-fire detection or early ignition capability. Probability/rate denominators include no-positive next-day cases. Size-specific discovery probabilities, map-bootstrap intervals, rates and counts are in `hidden_discovery_by_size.csv`; paired map-bootstrap differences from random are in `completely_hidden_paired_intervals.json`. The CNN-minus-random pooled-recovery difference interval is[+34.44,+51.50]percentage points and the discovery-probability difference interval[+18.18,+35.62]points. These are exploratory, unadjusted group analyses. No analytical uniform-pixel reference is substituted for actual region-random results.

## Reliability and discovery versus forecasting

{md(overall,['method','ap_defined_scenarios','improved_count','deteriorated_count','unchanged_count','improved_percent','deteriorated_percent','unchanged_percent','mean_individual_ap_gain_pp','median_individual_ap_gain_pp'])}

CNN improves295, worsens179and leaves51of525defined scenarios unchanged. The72undefined individual AP cases are explicit, not assigned zero. Aggregate AP pools pixels and ranks scores across all cases; macro AP averages per-scenario statistics and weights maps differently. Many modest/negative cases can coexist with a larger aggregate gain. AP values are not additive across maps.

Fire discovery does not guarantee forecast improvement. The exact contingency table `discovery_forecast_crosstab.csv` includes both discovered-fire/worsened-forecast cases and no-discovered-fire/improved-forecast cases. Known non-fire changes the validity mask and can correct false positives or alter spatial context. This explains a possible mechanism, not proven internal reasoning. Even the full-information reference worsens individual AP in {full_worse}/{int(full_defined.sum())}defined scenarios. Do not enforce monotonic AP by changing metrics or removing failures.

## Inference-only sensitivity

{md(sensitivity,['group','scenarios','original_maps','mean_rank_spearman','mean_selection_jaccard','mean_recovered_fire_change','mean_ap_change_pp']) if len(sensitivity) else 'Supplementary sensitivity not executed.'}

{sensitivity_text} The fixed24validation scenarios are selected by visibility/size, not outcome. Only acquisition inputs are perturbed; actual collection conditions and the frozen forecaster remain original. Wind/vegetation/elevation/other normalized environmental groups use neutral0values; circular wind components0represent absent direction. Removing direct visible-fire evidence resets its distance channel consistently; original validity/eligibility and initial forecast remain, so indirect fire evidence can persist. Forecast probability and entropy are replaced jointly with a constant training-sample prior and its entropy. Independent entropy removal is skipped because it would contradict its defining probability. These interventions can be out of distribution and are not physical wind simulations, training feature-importance estimates or definitive causal explanations.

## Dashboard audit, changes and demonstration integrity

The dashboard's final bundle uses the same77,745parameter forecaster and78,465parameter spatial checkpoint as Phase2. The pilot bundle uses different earlier models and remains labeled as such. Normalization, probability calibration, label-validity masks, static candidate scores and exact-pixel recovery match the experiment. The old random RNG convention differed; it now matches Phase2. Ambiguous Learned Utility is now Spatial CNN utility, with separate Pilot pooled MLP. Unknown strategy names are rejected. Same fixed seed yielding the same oval on different examples was deterministic behavior, not stale state: masks do not use the map ID by themselves. Saved examples now load distinct exact experimental seeds, with explicit regeneration. Geographical missingness without hidden fire and real AP deterioration were not “fixed away.”

Numerical verification passed all five demos: zero recovery matches initial, full recovery matches original recoverable inputs with natural unknowns preserved, repeated inputs match, all methods have exact equal costs, labels/valid masks stay fixed, and selections reproduce saved experiment cases. Maximum demo probability error is {checks['max_demo_prediction_error']:.3g}, tolerance1e-6. All five Streamlit workflows passed; changing strategy/budget retains the mask, regeneration changes the seed, and pilot fallback works. See `DASHBOARD_VERIFICATION.md` and machine-readable records. Browser screenshots/verification are added separately after live inspection.

Selected demos are post-test presentation material, never unbiased estimates. They include favorable, central, fully hidden, failure and fully visible cases; exact settings/results are in `demo_manifest.json`/`DEMO_GUIDE.md`. No coordinates, satellite imagery, fire age or drone routing are invented.

## Research questions — evidence grading

1. Intelligent acquisition improves global AP over no acquisition: **supported for this cohort**, with the CNN interval above zero.
2. CNN versus random under equal budget: **supported map-level association** (+2.204pp, interval[+1.196,+3.198]pp), not incident-level deployment proof.
3. CNN versus uncertainty/linear: **superiority not established**; intervals cross zero.
4. Individual reliability:295/525improve,179/525worsen,51/525unchanged;72undefined AP cases.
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
{resume}
{launch}
```
All primary outputs, sampled sensitivity arrays, selected regions/probabilities, bootstrap summaries and source backups are in this workspace. Checkpoints/data remain in their original directories. Final analysis does not combine different cohorts or alter original results. `STATUS.md` lists completed, skipped and remaining work.
''')
    write('DASHBOARD_VERIFICATION.md',f'''# Dashboard correctness and changes

Identified issues: ambiguous learned-model label; RNG convention differed from Phase2random; fixed seeds reused a cloud-like oval across maps; no controls for exact large experimental seeds or0/100%recovery; presentation lacked retrospective visibility/size filters and measured case presets. These were addressed after numerical verification. Source backups: `backups/app.py`, `backups/engine.py`; UI extension: `../firescout_final/review_ui.py`.

Not bugs: fixed same-seed masks are deterministic; map-area obstruction need not hide active fire; acquiring fire/non-fire may worsen AP; full information need not be better for each sample. These behaviors remain visible.

Checkpoint identity: same final forecaster/normalization/calibration and spatial weights as Phase2. Pilot has different weights/inputs and is labeled separately. Random is now `rng(seed).random(64)[candidate_ids]`; static priorities and exact pixel allocation match experiment. Explicit strategy names identify the final CNN, Ridge and frozen pilot MLP. Original trained checkpoints/results are unchanged.

Sanity checks: `results/numerical_verification.json` passed zero/full recovery, repeated inputs, natural unknown preservation, fixed target-valid mask, inference-feature signature review and all-five-demo exact selected-pixel matching. All probability errors≤1e-6; maximum observed demo error {checks['max_demo_prediction_error']:.3g}. Recovery uses current-day source values, never next-day targets. Original counts/filter categories are retrospective only. Existing CNN inputs do not accept exact total original fire count.

`results/app_verification.json` passed all five presets, AP and recovery counts, mask stability when strategy/budget changes, seed regeneration and pilot fallback. Stale scene/comparison output is invalidated by model/example/visibility changes and budget/strategy changes as appropriate. Recommended presets reset exact controls; custom changes are marked as potentially changing the retrospective filter category.

The existing Streamlit framework, chart helper, backend, environment layers, wind glyphs, fixed-threshold error maps, pilot fallback and historical result access are retained. Added stages distinguish original data, synthetic missingness, initial forecast, priorities, actual recovered fire/non-fire and updated forecast. Colors distinguish natural unknown from artificial gaps. All probability maps share0–1scale. Results use saved tables/figures; interaction launches no aggregate evaluation/training.

Remaining limitations: categorical legends and wide result tables require scrolling on narrow screens; warm UI timings use cached context and differ from formal benchmark timings. Fire-front stress masks are privileged diagnostics and are excluded from aggregate claims. No real drone routing, coordinate registration, incident ages or physical missingness model. Live browser verification/screenshots are recorded in `results/browser_verification.json` when available; numerical/AppTest checks do not alone establish browser rendering.
''')
    write('PRESENTATION_FINDINGS.md',f'''# Presentation findings

Use only the Phase2cohort for the main aggregate/subgroup story:199maps,597scenarios,20%of initially missing recoverable pixels. All new subgroup evidence is retrospective/exploratory.

- Spatial CNN AP0.264399versus initial0.226178: **+3.822absolute percentage points**, map-bootstrap95%CI[+2.730,+4.940]pp.
- Spatial CNN versus random0.242363: **+2.204pp**, CI[+1.196,+3.198]pp.
- Versus uncertainty0.263734and linear0.263072: only+0.0665/+0.1327pp; intervals cross zero. **Do not claim established superiority.**
- Individual outcomes: **56.2%improve,34.1%worsen,9.7%unchanged**, among525defined cases;72AP-undefined cases retained in global/recovery metrics.
-0%-visible group:209scenarios/152maps; CNN recovers {100*zero_cn.hidden_fire_recovery_rate:.1f}%of hidden fire pixels and has+{zero_cn.global_ap_gain_pp:.3f}pp global gain. Recovery is not guaranteed or equivalent to early ignition detection.
- Medium/large fire groups have greater point gains than very small/small, but the joint analysis is sparse and age/causality are unknown.
- Phase2ranking hybrid did not establish a gain; retain these negative findings. No more training was performed.

Suggested sequence: figure10aggregate →05reliability →01/01bvisibility (global vs macro) →03size →04joint counts →07hidden discovery →08budget curves →09conditional sensitivity. Use demoAto explain the workflow, thenB/C/D/Eto show typical behavior, hidden-fire difficulty, failure and all-fire-visible conditions. Selected demos are not performance estimates.

Claims to avoid: AP is accuracy; CNN always beats simpler strategies; more discovered fire always helps; larger fires are older; maps are verified independent incidents; simulated recovery is drone routing; sensitivity establishes training importance;20%is an optimal operational budget; better hardware necessarily fixes limitations.
''')
    guide=f'''# Verified live demonstration guide

From PowerShell:
```powershell
Set-Location '<PROJECT_ROOT>'
{launch}
```
Open http://127.0.0.1:8503. Use **Final spatial model**, choose the named presentation preset, click **Generate initial forecast**, then **Simulate equal-budget collection**. Default compared strategies are Random, Uncertainty, Linear utility and Spatial CNN utility; add Proximity for the fifth comparison. Presets set exact pattern/coverage/seed and20%budget. Do not alter controls if reproducing the values below. Source split is official test, now post-evaluation demonstration material.

StartA(strong selected case), thenB(central case),C(no visible fire),D(failure),E(all recorded fire already visible). Explain counts marked retrospective and why area missingness differs from active-fire missingness. No observation values are hallucinated; recovery reveals original current-day pixels.

'''
    for case in demos:
        if not case['available']:guide+=f"## Example {case['example']} — unavailable\n\n{case['reason']}\n\n";continue
        guide+=f"## {case['example']} — {case['title']}\n\nPatch **{case['index']}**, variant **{case['scenario']}**, pattern **{case['pattern']}**, hidden geography **{case['hidden_fraction']:.0%}**, exact seed **{case['seed']}**, recovery **20%**. Fire originally recorded **{case['original_fire_count']}**, initially visible **{case['visible_fire_count']}**, hidden **{case['hidden_fire_count']}**; initial AP **{case['initial_ap']:.6f}**.\n\n"
        frame=pd.DataFrame([dict(method=n,**o) for n,o in case['outputs'].items()]);guide+=md(frame,['method','updated_ap','ap_gain','recovered_fire_count','surveyed_pixels'])+f"\n\n![Example {case['example']}](figures/demo_{case['example']}.png)\n\n"
    guide+='Changing only strategy or budget retains the mask. Regenerate Missing Region increments the explicit seed; changing the saved case loads its own seed. Custom changes invalidate exact expected results. A failure is not evidence of UI error after sanity checks pass.\n\nResume remaining analysis:\n```powershell\n'+resume+'\n```\n';write('DEMO_GUIDE.md',guide)
    qa=[('What is the research contribution?','A forecast-utility acquisition implementation and controlled, equal-budget empirical study under missing current observations. Active sensing, entropy selection, CNNs and U-Net are established ideas.'),('Is this the best wildfire forecaster?','No. The backbone is fixed so acquisition methods can be compared fairly; forecasting limits and non-monotonic information use are part of the findings.'),('What are the principal model sizes?','Final forecaster77,745parameters; spatial acquisition78,465; MLP4,673; Ridge40coefficients. Hybrids add79,745trainable correction parameters to a frozen Ridge anchor.'),('What is the exact forecasting input?','15channels at64×64:11environmental variables, valid wind cosine/sine, visible fire and validity. No continuous history or true total fire size.'),('What is the acquisition input?','21channels:the15observable inputs plus initial next-day probability/entropy, distance to visible fire, x/ygrid coordinates and recoverability. No future labels or hidden fire values.'),('How is missingness represented?','Fire0/valid0for natural or synthetic missingness; known non-fire is0/valid1. Acquisition eligibility marks artificially hidden originally known pixels. Natural unknowns remain unrecoverable.'),('Is visible fire density explicitly supplied?','Not as a scalar to the spatial CNN; its binary fire channel carries locations. Linear and hybrid engineered features contain local/global visible fractions.'),('What happens with no visible fire?','Distance channel becomes1everywhere. Proximity falls back to risk. CNN still has environment, forecast, coordinates and masks; that does not prove any particular internal reliance.'),('What is uncertainty?','Mean binary entropy in bits of calibrated next-day probabilities over eligible missing pixels in each region; not hidden-current-fire reconstruction or Bayesian epistemic uncertainty.'),('What does the utility target mean?','Forecast improvement after independently revealing a region, combining standardized per-map AP and balanced-loss gain. It is not a fire-occupancy label and differs from the pooled global metric.'),('Why can non-fire observations help?','They distinguish known non-fire from unknown and can change false positives/spatial context; this is a possible mechanism, not a claim about exact neural reasoning.'),('How are candidates selected?','64potential8×8regions. Score once, rank eligible regions, reveal exact rounded pixel budget, using a partial last region. There is no sequential re-ranking.'),('What does20%mean?','20%of initially missing recoverable pixels, not20%of the full map, hidden fire, drone range or an optimized operational budget.'),('Why do many examples get worse?','The forecaster is imperfect and information use is not guaranteed monotonic.295defined CNN scenarios improve and179worsen; global pooled AP and scenario means differ.'),('Does the CNN beat linear or uncertainty?','Only by small point estimates here; map-bootstrap intervals cross zero. The supported contrast is versus random/no acquisition, with map-level limitations.'),('Were the previous test sets reused improperly?','Phase2used199previously unused maps after the599-map study influenced model development. They have now been inspected; the final subgroup analysis is retrospective, not a new confirmatory test. Cohorts are not pooled.'),('Why group the bootstrap by map?','Three masks of one map share source data and are not independent events. All variants stay with their map in resampling. Maps may still share incidents; event independence cannot be verified.'),('Can fire size mean age?','No. A small observed fire can be new, declining, partly sampled or a fragment of a larger incident. Verified incident ages/time sequences are absent.'),('Why is visibility confounded by size?','A one-pixel fire is either0%or100%visible. Extreme categories contain many small fires; joint count/contrast heatmaps expose sparse conditional evidence.'),('What does the sensitivity study establish?','Only how fixed acquisition selections/forecast outcomes change under documented neutral-input interventions on24validation scenarios. It is not causal training feature importance. Entropy is perturbed jointly with probability.'),('Can a stronger external forecaster be substituted?','Only after aligning channel/preprocessing/grid/target/missingness semantics and checking data provenance. Utility labels depend on the forecaster; current acquisition weights do not automatically transfer.'),('How could fully hidden fires be handled better?','Future independent historical sequences, earlier satellites or other sensors may help, but exact original unmasked fire count is privileged. Estimated extent must be independently available and validated.'),('What is not implemented?','Operational drone routing/travel cost, actual cloud physics, sensor-noise uncertainty, sequential surveys and independent-incident deployment validation.'),('What should the presentation claim?','Intelligent acquisition improves aggregate forecasts over random/no acquisition under matched simulated budgets, while simpler uncertainty/linear strategies remain competitive and individual failures are common.')]
    write('PRESENTATION_QA.md','# Presentation technical Q&A\n\n'+'\n\n'.join('### '+question+'\n\n'+answer for question,answer in qa)+'\n')
    write('README.md',f'''# FireScout final analysis

All prior training/evaluation is preserved; no new model fitting or downloads. Existing environment/data/checkpoints are reused in place. Reports are `FINAL_ANALYSIS_REPORT.md`, `MODEL_INPUTS_AND_ARCHITECTURE.md`, `DASHBOARD_VERIFICATION.md`, `PRESENTATION_FINDINGS.md`, `DEMO_GUIDE.md` and `PRESENTATION_QA.md`. Numerical outputs: `results/`; slide PNG/SVGs and historical examples: `figures/`; necessary per-scenario probabilities/selections and sensitivity arrays: `cache/`. Source dashboard backups: `backups/`.

Execute/resume all remaining stages from PowerShell:
```powershell
Set-Location '<PROJECT_ROOT>'
{resume}
```
The pipeline reuses completion markers. A new run has a40-minute bound; if genuinely interrupted at the limit, add `--resume-minutes 15`for an explicit extra window. Existing complete results are never rerun. Source stages are analyze/present/verify/appcheck/sensitivity/documents. A crashed stage resumes from per-map caches. No training script is called.

Launch the updated existing dashboard:
```powershell
{launch}
```
URL: http://127.0.0.1:8503. If an older server with file watching disabled is still running, stop that server and restart with the command above; reloading a browser cannot replace Python modules already loaded by that server.

Use presentation presetAwith Final spatial model and its saved controls, as detailed in DEMO_GUIDE. All example selection is retrospective and not an unbiased performance estimate. No original fire counts are added to inference features. All probability maps share0–1scale. AppTest/numerical checks are reproducible by the pipeline; live browser inspection is recorded separately.
''')
    assert fingerprint()==read(ROOT/'results/checkpoint_fingerprints_before.json');save(ROOT/'results/documents_complete.json',dict(complete=True,checkpoints_unchanged=True,reports=6))
    print('Final reports, handoff instructions and technical Q&A saved.',flush=True)
if __name__=='__main__':main()

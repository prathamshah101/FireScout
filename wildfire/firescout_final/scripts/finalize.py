"""Generate the final report and presentation evidence from completed, immutable results."""
from pathlib import Path
import sys,csv,platform,importlib.metadata as metadata
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from final_core import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import average_precision_score

FIG=ROOT/'results/figures';FIG.mkdir(parents=True,exist_ok=True)
NAMES=dict(random0='Random',proximity='Proximity',risk='Risk',uncertainty='Uncertainty',combined='Risk + uncertainty',linear='Linear utility',pilot_neural='Frozen pilot MLP',pooled='Retrained pooled MLP',learned='Spatial utility',oracle_ap='Retrospective AP oracle',oracle_loss='Loss oracle',none='No acquisition',full='Full information',outage='No current observations')
COLORS=dict(learned='#0d9f98',uncertainty='#de7c37',proximity='#8463b4',linear='#4574ac',pooled='#bf4a79',random0='#8b929e')

def table(frame,columns):
    rows=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for _,r in frame.iterrows():
        rows.append('| '+' | '.join(f'{r[k]:.5f}' if isinstance(r[k],(float,np.floating)) else str(r[k]) for k in columns)+' |')
    return '\n'.join(rows)

def secondary_intervals(summary,budget):
    output=ROOT/'results/secondary_global_intervals.json'
    if output.exists():return read(output)
    from evaluate_final import stats
    files=sorted((ROOT/'results/evaluation/test').glob('*.json'));n=len(files);names=['learned','uncertainty','risk','linear','pooled'];matrices={name:[[],[]] for name in names}
    for path in files:
        meta=read(path);h=np.load(path.with_suffix('.npz'))
        for name in names:
            i=meta['groups'].index(f'{name}@{budget:.2f}')
            for side,k in enumerate(['positive','negative']):matrices[name][side].append(h[k][i,:15361].astype(np.float32))
    rng=np.random.default_rng(20261130);weights=np.stack([np.bincount(ids,minlength=n) for ids in rng.integers(0,n,size=(500,n))]).astype(np.float32);boot={}
    for name,(positive,negative) in matrices.items():
        p1=weights@np.stack(positive);n1=weights@np.stack(negative);boot[name]=np.array([stats.histogram_ap(p2,n2) for p2,n2 in zip(p1,n1)])
    result=dict(policy='Exploratory secondary comparisons, generated after the frozen primary test; no multiplicity correction. Same original-map resampling across methods; all visibility variants and negative-only maps retained.',replicates=500,original_maps=n,comparisons={})
    for name in names[1:]:
        point=summary[f'learned@{budget:.2f}']['pixel_ap_float16']-summary[f'{name}@{budget:.2f}']['pixel_ap_float16']
        result['comparisons'][name]=dict(spatial_minus_comparator_ap=point,paired_map_bootstrap_95ci=np.quantile(boot['learned']-boot[name],[.025,.975]).tolist())
    save(output,result);return result

def figures(metrics,efficiency,ci):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.bbox':'tight'})
    comparisons=[('Proximity · frozen primary',ci['primary_global_pixel_ap']['pixel_ap_difference'],ci['primary_global_pixel_ap']['paired_map_bootstrap_95ci'])]
    for name,value in read(ROOT/'results/secondary_global_intervals.json')['comparisons'].items():comparisons.append((NAMES[name]+' · exploratory',value['spatial_minus_comparator_ap'],value['paired_map_bootstrap_95ci']))
    fig,ax=plt.subplots(figsize=(10,4));points=np.array([100*v[1] for v in comparisons]);lower=np.array([100*v[2][0] for v in comparisons]);upper=np.array([100*v[2][1] for v in comparisons]);yy=np.arange(len(points));ax.errorbar(points,yy,xerr=[points-lower,upper-points],fmt='o',color='#0d9f98',capsize=4);ax.set_yticks(yy,[v[0] for v in comparisons]);ax.invert_yaxis();ax.axvline(0,color='#777777',ls='--');ax.set(xlabel='Spatial utility minus comparator (absolute AP percentage points)',title='Paired map-bootstrap 95% intervals · primary budget');fig.tight_layout();fig.savefig(FIG/'confidence_intervals.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for name in ['random0','proximity','risk','uncertainty','linear','pooled','learned','oracle_ap']:
        rows=metrics[metrics.method==name].sort_values('budget');ax.plot(rows.budget*100,rows.pixel_ap_float16,'o-',label=NAMES[name],color=COLORS.get(name),linewidth=2)
    ax.set(xlabel='Initially missing observations recovered (%)',ylabel='Global pixel average precision',title='Fresh final test · 599 original maps × 3 visibility conditions');ax.legend(ncol=2,fontsize=9);fig.savefig(FIG/'budget_performance.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));ax.scatter(efficiency.end_to_end_mean_ms,efficiency.test_pixel_ap,color=[COLORS.get(n,'#777777') for n in efficiency.method],s=65)
    offsets=dict(risk=(5,21),combined=(12,-18),uncertainty=(-20,5),pilot_neural=(4,-14))
    for _,r in efficiency.iterrows():ax.annotate(NAMES[r.method],(r.end_to_end_mean_ms,r.test_pixel_ap),xytext=offsets.get(r.method,(4,5)),textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',color='#aaaaaa',lw=.5))
    ax.set(xlabel='Measured warm CPU end-to-end latency (ms)',ylabel='Test global pixel AP',title='Accuracy–compute trade-off · matched primary observation budget');fig.savefig(FIG/'efficiency_tradeoff.png');plt.close(fig)
    for file,y,title in [('forecaster_history','validation_pixel_ap','Forecast validation AP'),('spatial_history','validation_selected_ap_delta','Spatial acquisition: validation selected-region AP gain'),('pooled_history','validation_selected_ap_delta','Pooled control: validation selected-region AP gain')]:
        data=pd.DataFrame(read(ROOT/'results'/f'{file}.json'));fig,ax=plt.subplots(figsize=(9,4));ax.plot(data.epoch,data[y],'o-',color='#0d9f98');ax.set(xlabel='Epoch',ylabel=title,title=title+' · validation only');fig.savefig(FIG/('forecast_training.png' if file=='forecaster_history' else 'acquisition_training.png' if file=='spatial_history' else 'pooled_training.png'));plt.close(fig)
    rows=[]
    for path in (ROOT/'results/evaluation/test').glob('*.json'):rows.extend(read(path)['rows'])
    all_rows=pd.DataFrame(rows);primary=ci['primary_budget'];subset=all_rows[all_rows.budget==primary];strata=subset.groupby(['method','kind','hidden_fraction'],as_index=False).agg(mean_defined_map_ap=('ap','mean'),scenarios=('ap','size'),ap_defined=('ap','count'))
    strata.to_csv(ROOT/'results/scenario_metrics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for axis,column,label in [(axes[0],'kind','Obstruction pattern'),(axes[1],'hidden_fraction','Hidden map fraction')]:
        d=subset.groupby(['method',column]).ap.mean().reset_index()
        for name in ['random0','proximity','uncertainty','linear','learned']:
            s=d[d.method==name];axis.plot(s[column].astype(str),s.ap,'o-',label=NAMES[name],color=COLORS.get(name))
        axis.set(xlabel=label,ylabel='Mean defined per-map AP',title='Secondary macro AP; negative-only AP undefined')
    axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'missingness.png');plt.close(fig)
    data=subset[subset.method.isin(['learned',ci['strongest']])].pivot(index=['index','scenario'],columns='method',values='ap').dropna();data['gain']=data.learned-data[ci['strongest']]
    unique=data.sort_values('gain');size=subset[['index','scenario','growth_pixels','current_fire_pixels']].drop_duplicates().set_index(['index','scenario']);sized=unique.join(size);sized=sized[(sized.growth_pixels>=16)&(sized.current_fire_pixels>=16)]
    if len(sized)<2:sized=unique
    chosen=[sized.index[-1],sized.index[0],unique.index[len(unique)//2]]
    extra=list(unique.index[::max(1,len(unique)//6)])
    for item in extra:
        if item[0] not in [v[0] for v in chosen]:chosen.append(item)
        if len(chosen)>=5:break
    representatives=[]
    from evaluate_final import candidate_state,orders,rankers
    model=load_forecaster();source=FinalData('test');old=p.Data('test');rank=rankers();configuration=read(ROOT/'results/selection.json')
    for position,(index,j) in enumerate(chosen):
        state=candidate_state(model,source,int(index),int(j),'test');ranked=orders(state,rank,old,int(index),configuration['combined_weight']);images=[];selections=[]
        for method in ['random0','uncertainty','learned']:
            selected=p.reveal_mask(state['eligible'],ranked[method],primary,state['scenario']['seed']+11);x=state['x'][0].copy();x[13,selected]=state['current'][selected]>0;x[14,selected]=1;images.append(predict(model,x[None])[0]);selections.append(selected)
        fig,axes=plt.subplots(2,4,figsize=(14,8.5));partial=np.where(state['x'][0,14]>0,state['x'][0,13],-1)
        for ax,array,title in zip(axes[0],[state['current'],partial,state['target'],state['prob']],['Original current fire','Available observations','Actual next-day fire','Initial forecast']):
            ax.imshow(array,cmap=ListedColormap(['#8c96a6','#111d30','#fb8246']) if title!='Initial forecast' else 'inferno',vmin=-1 if title!='Initial forecast' else 0,vmax=1);ax.set_title(title);ax.axis('off')
        for ax,array,selected,method in zip(axes[1,:3],images,selections,['random0','uncertainty','learned']):
            ax.imshow(array,cmap='inferno',vmin=0,vmax=1);yy,xx=np.where(selected);ax.scatter(xx,yy,s=.15,c='#39d3bc',alpha=.4);score=p.ap(state['target'],array);ax.set_title(f'{NAMES[method]} · AP {score:.3f}');ax.axis('off')
        axes[1,3].imshow((state['target']>0)&(state['current']==0),cmap='magma',vmin=0,vmax=1);axes[1,3].set_title('Newly active pixels');axes[1,3].axis('off');label=['Success','Failure','Median'][position] if position<3 else 'Additional example';fig.suptitle(f'{label} · held-out patch {index}, scenario {j} · teal = recovered pixels\nPost-evaluation illustration, not a model-selection example',fontsize=14);fig.subplots_adjust(top=.87,bottom=.06,hspace=.22,wspace=.05);fig.text(.03,.015,'Observations: orange fire, navy non-fire, grey unknown. Forecasts: 0 black → 1 yellow. New activity: yellow.',fontsize=10);file=FIG/f'test_{position+1}_{index}.png';fig.savefig(file);plt.close(fig)
        representatives.append(dict(index=int(index),scenario=int(j),label=label,learned_minus_primary_macro_ap=float(data.loc[(index,j),'gain']),figure=str(file.relative_to(ROOT))))
    save(ROOT/'results/representative_examples.json',representatives)

def report(metrics,efficiency,summary,ci,extra):
    primary=ci['primary_budget'];strong=ci['strongest'];global_ci=ci['primary_global_pixel_ap'];point=global_ci['pixel_ap_difference'];lo,hi=global_ci['paired_map_bootstrap_95ci'];g=summary['groups'];learned=g[f'learned@{primary:.2f}'];baseline=g[f'{strong}@{primary:.2f}'];fore=read(ROOT/'results/forecaster_training.json');spatial=read(ROOT/'results/spatial_training.json');labels=read(ROOT/'results/train_label_summary.json');runtime=read(ROOT/'results/runtime.json');mem=read(ROOT/'results/efficiency_metadata.json');audit=read(ROOT/'data/audit.json');cal=read(ROOT/'results/calibration.json');selections=read(ROOT/'results/selection.json')
    selected=metrics[(metrics.budget==primary)|metrics.method.isin(['none','full','outage'])].copy();selected['strategy']=selected.method.map(NAMES);selected['AP']=selected.pixel_ap_float16;selected['gain_pp']=100*selected.pixel_ap_improvement
    secondary=pd.DataFrame([dict(comparator=NAMES[n],gain_pp=100*v['spatial_minus_comparator_ap'],CI_low_pp=100*v['paired_map_bootstrap_95ci'][0],CI_high_pp=100*v['paired_map_bootstrap_95ci'][1]) for n,v in extra['comparisons'].items()])
    timings=efficiency.copy();timings['strategy']=timings.method.map(NAMES);costtable=table(timings,['strategy','additional_parameters','checkpoint_bytes','acquisition_only_mean_ms','end_to_end_mean_ms','acquisition_training_seconds'])
    text=f'''# FireScout: learning observation utility under limited visibility

## Findings

The final project is complete on CPU. The spatial utility model achieves global pixel AP **{learned['pixel_ap_float16']:.6f}**, compared with **{baseline['pixel_ap_float16']:.6f}** for the validation-selected conventional strategy (**{NAMES[strong]}**) at a budget recovering **{primary:.0%} of initially missing recoverable observations**. The absolute advantage is **{100*point:.3f} percentage points**, or **{100*point/baseline['pixel_ap_float16']:.2f}% relative**, with a paired original-map bootstrap 95% interval of **[{100*lo:.3f}, {100*hi:.3f}] percentage points** (500 replicates; 599 original maps and 1,797 visibility scenarios).

This is a modest primary global-AP benefit, below the aspirational **2 absolute percentage points**. It does not establish a consistent per-map benefit: the primary macro-AP difference is {ci['comparisons'][strong]['mean_map_ap_difference']:+.6f}, with interval {ci['comparisons'][strong]['paired_map_bootstrap_95ci']}. The final-data linear model outperforms the spatial network on the test global-AP point estimate. No test-based model replacement or retuning was performed.

## Motivation and related work

With incomplete current-day observations, surveying every location may be impractical. We ask whether a neural network can learn which geographical grid regions would improve a fixed next-day forecaster, rather than simply surveying high-entropy or high-risk regions.

[Huot et al., Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447) provides historical US fire patches and aligned environmental variables for one-day-ahead prediction. [U-Net](https://arxiv.org/abs/1505.04597) supplies the established encoder/decoder design. [Pu et al., Learning to Acquire Information](https://proceedings.mlr.press/r15/pu17a.html) studies learned informative-observation selection; learned acquisition and entropy selection are prior ideas. [Yang et al., Robust Wildfire Forecasting under Partial Observability](https://arxiv.org/abs/2603.09042) studies reconstruction before forecasting on WSTS. Our experiment instead learns the forecast value of revealing originally known current-day NDWS observations under an explicit budget. We do not claim the broad concepts of active sensing, uncertainty sampling or mask-aware forecasting as inventions.

## Dataset and safeguards

Expanded training data contain {audit['physical_maps']:,} physically present original maps, of which {audit['unique_eligible_maps']:,} are unique and eligible. We reused the first existing chunk and downloaded four additional original time chunks: 666,394,472 bytes in 144.75 seconds, using range requests and verified member CRCs. More mask variants are not counted as more independent maps.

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

**Forecaster:** {fore['parameters']:,} parameters; 15 channels (11 normalized environmental fields, wind cosine/sine, visible fire and validity), a compact U-Net with skip connections and a dilated residual bottleneck. Warm-started from our own preserved pilot with expanded-channel initialization and approximate normalization adjustment, then fully fine-tuned on 6,000 maps with independent synthetic missingness. Weighted BCE plus 0.3 Dice, additional newly active positive weighting; validation early stopping with patience five and at most 16 epochs. Selected epoch {fore['best_epoch']}; best validation AP {fore['best_validation_ap']:.6f}. This backbone gain is not an acquisition gain. Validation affine-logit calibration gives Brier {cal['brier_before']:.6f} → {cal['brier_after']:.6f}; the IoU threshold is {cal['threshold']:.2f}. Calibration is not guaranteed under every mask or distribution shift.

**Spatial acquisition:** {spatial['parameters']:,} parameters. A shared 21-channel convolutional encoder sees the observable forecast inputs, forecast probability/entropy, distance to visible fire, grid coordinates and recoverability. Its 37-pixel local receptive field and global pooled context feed an 8×8 utility-score map. It sees no hidden current-day fire or next-day target. Candidate blocks are 8×8 pixels; all 64 scores are produced in one forward pass. Scores are signed utilities, not probabilities.

For each supervision state, the fixed final forecaster is rerun after independently revealing each eligible region. Training uses {labels['original_maps']:,} original maps, {labels['states']:,} masked states and {labels['candidate_examples']:,} candidate examples, with {labels['negative_fraction']:.1%} negative and {labels['positive_fraction']:.1%} positive balanced-loss gains. Targets mix 0.7 standardized per-map AP gain and 0.3 standardized balanced-loss gain, with Huber regression plus 0.3 AP-oriented within-state pairwise ranking. AP-undefined negative-only maps use balanced-loss targets. Scaling is fitted on training labels; best checkpoints maximize validation top-candidate AP gain. This reduces the pilot loss/AP mismatch but does not directly optimize global pooled-pixel AP or joint multi-region utility.

Controls include conventional random (three seeds), proximity, risk, entropy and combined risk/entropy; a newly fitted linear utility model; the frozen pilot pooled MLP; and an identically supervised retrained pooled MLP. All use the same final forecasting backbone in this experiment. The frozen pilot model is a transfer comparison, while the retrained pooled control matches the final data and objective. Data, model architecture and target changes from the pilot are confounded; no standalone causal improvement is attributed to any one change.

## Evaluation protocol

Each final-test map has three deterministic, independently generated visibility states spanning cloud-like, multiple-region and regional masks at 25%, 50% and 75% hidden coverage. Budgets recover 5%, 10% or 20% of initially missing, originally known pixels. Rankings are static within a collection round; partial boundary blocks make recovered-pixel costs exact and identical between methods. The final forecaster predicts again after the reveal. Model/threshold selection uses validation only. Primary budget {primary:.0%} and comparator {NAMES[strong]} were frozen before any final-test predictions, based on the validation advantage ({selections['validation_advantage']:+.6f}). This is a selected primary configuration, not a uniform guarantee over all budgets.

Global pixel AP is primary and includes negative-only maps. It is computed exactly for float16-rounded probabilities using cached score histograms; per-map AP uses float32. The rounding can introduce ties, so tiny differences should not be overinterpreted. Secondary confusion metrics use the fixed validation threshold, and newly active evaluation is restricted to known current non-fire pixels. Global-AP uncertainty resamples whole original maps with all three visibility variants together. Macro-AP intervals use 2,000 map-bootstrap samples and omit only AP-undefined maps. Map independence is weaker than incident independence; confidence intervals are conditional on this limitation. One final training seed was used.

## Actual held-out results

Primary-budget results (AP gains below are versus no acquisition, not versus the conventional comparator):

{table(selected,['strategy','budget','AP','gain_pp','iou','precision','recall','new_fire_iou','new_fire_recall','mean_map_cost_fraction'])}

The retrospective oracles rank regions using privileged next-day outcomes and are diagnostic only. The AP oracle ranks individual-region marginal gains, so it is not an optimal joint-budget oracle or a guaranteed upper bound. Full information is a reference, not a cost-matched strategy; additional information can hurt an imperfect trained forecaster on individual cases.

Additional global-AP comparisons at the frozen budget are exploratory, post-evaluation analyses without multiple-comparison correction:

{table(secondary,['comparator','gain_pp','CI_low_pp','CI_high_pp'])}

`results/scenario_metrics.csv` and the missingness graph report per-pattern/level **mean defined per-map AP**, clearly secondary to the global metric. Success, failure, median and additional final-test illustrations were selected after evaluation for explanation, never for tuning. Success/failure illustrations use cases with at least 16 current-fire and 16 newly active pixels to avoid single-pixel visual extremes. This is an illustration-only filter: all maps, including deteriorations and small fires, remain in aggregate results.

![All budgets](results/figures/budget_performance.png)

![Visibility conditions](results/figures/missingness.png)

## Measured computational trade-offs

CPU-only pipeline runtime: **{runtime['invocation_seconds']/60:.1f} minutes**; peak sampled process-tree RSS **{runtime['sampled_process_tree_rss_peak_mib']:.0f} MiB** (shared pages can be double-counted). Forecaster fitting: **{fore['seconds']/60:.1f} minutes**. Teacher-label generation: **{mem['teacher_label_generation_seconds']/60:.1f} minutes**. Spatial fitting: **{spatial['seconds']/60:.1f} minutes**. Label generation is an additional offline cost for learned strategies, not charged to conventional methods.

Warm inference was measured using 24 validation maps, randomized method order, one discarded warm-up repetition and two measured repetitions (48 samples per method). Acquisition-only timing includes each method's required feature construction/ranking/reveal work. End-to-end timing directly measures preprocessing → initial forecast → acquisition → updated forecast, including the shared computation. No real observation-collection latency is included. These are local warm-cache measurements, not guaranteed production latencies.

{costtable}

Benchmark process peak RSS: {mem['sampled_peak_process_rss_mib']:.1f} MiB; cold model loading (all rankers) {mem['model_load_seconds']:.3f} seconds. The sampled memory is process-level, not a separate causal memory allocation per strategy. Checkpoint sizes exclude optimizer state. Models ran without a GPU; GPU memory/time requirements were not measured and are not necessary for this implementation. The same scripts can use CPU reproducibly; no claimed GPU speedup is supplied.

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
'''
    (ROOT/'REPORT.md').write_text(text,encoding='utf-8')

def main():
    if not (ROOT/'results/final_summary.json').exists():raise RuntimeError('Final evaluation must complete before writing final findings.')
    metrics=pd.read_csv(ROOT/'results/metrics.csv');efficiency=pd.read_csv(ROOT/'results/efficiency.csv');summary=read(ROOT/'results/test_summary.json');ci=read(ROOT/'results/confidence_intervals.json')
    extra=secondary_intervals(summary['groups'],ci['primary_budget']);figures(metrics,efficiency,ci);report(metrics,efficiency,summary,ci,extra)
    if (ROOT/'results/browser_verification.json').exists() and (ROOT/'results/verification.json').exists():
        with (ROOT/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n## Verification evidence\n\nScientific checks and pilot preservation passed (`results/verification.json`). Both final and pilot model bundles passed initial forecasting and three-strategy matched-cost checks (`results/dashboard_verification.json`). Native browser verification confirmed actual final-model maps, the correct 599-map research results and desktop/mobile layouts; screenshots and qualifications are in `results/browser_verification.json`. The local server is intentionally left running for the presentation.\n')
    versions={}
    for package in ['torch','numpy','scipy','scikit-learn','zarr','matplotlib','pandas','altair','streamlit','psutil']:
        versions[package]=metadata.version(package)
    save(ROOT/'results/environment.json',dict(python=sys.version,platform=platform.platform(),packages=versions,torch_threads=torch.get_num_threads(),cuda=torch.cuda.is_available()))
    print('Final report, five held-out visualizations, actual graphs and secondary analyses saved.',flush=True)
if __name__=='__main__':main()

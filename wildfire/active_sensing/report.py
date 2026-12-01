"""Create measured FireScout report/figures, or an honest partial-stage report."""
from common import *
from acquisition import load_utility
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def errors(y,p,threshold):
    out=np.zeros((64,64,3));known=y>=0;t=y>0;b=p>=threshold
    out[~known]=.45;out[t&b&known]=[0,.8,.15];out[~t&b&known]=[1,.5,0];out[t&~b&known]=[1,0,.6];return out

def examples():
    from evaluate import rankings
    selection=read(HERE/'selection.json');fraction=selection['primary_budget'];rows=[]
    for path in (HERE/'evaluation/test').glob('*.json'):
        rr=read(path)['rows'];initial={r['scenario']:r for r in rr if r['method']=='none'}
        for r in rr:
            if r['method']=='learned' and r['budget']==fraction and r['ap'] is not None:
                rows.append((r['ap']-initial[r['scenario']]['ap'],r))
    ordered=sorted(rows,key=lambda z:z[0]);chosen=[ordered[0],ordered[-1],ordered[len(ordered)//2],max(rows,key=lambda z:z[1]['growth_pixels'])]
    no_fire=[r for r in rows if r[1]['visible_fire_pixels']==0]
    if no_fire:chosen.append(no_fire[len(no_fire)//2])
    else:chosen.append(ordered[len(ordered)//4])
    chosen=list({(r['index'],r['scenario']):(delta,r) for delta,r in chosen}.values())
    data=Data('test');model=load_forecaster();utility=load_utility();threshold=read(HERE/'calibration.json')['threshold'];descriptions=[]
    cmap=plt.get_cmap('gray').copy();cmap.set_bad('.5')
    quantiles=read(HERE/'train_label_summary.json')['utility_quantiles'];priority_limit=max(abs(quantiles[1]),abs(quantiles[7]),1e-6)
    for delta,row in chosen:
        index=row['index'];s=scenario(index,row['scenario'],'test');current=np.asarray(data.current[index]);actual=np.asarray(data.target[index]);h=obstruction(s['kind'],s['fraction'],s['seed']);recoverable=h&(current>=0)
        x=data.input([index],h[None]);p=predict(model,x)[0];features,blocks=candidate_features(x[0,:11],x[0,11],x[0,12]>0,p,recoverable,np.asarray(data.env[index,1]));score=utility(features)
        selected=reveal_mask(recoverable,blocks[np.argsort(-score,kind='stable')],fraction,s['seed']+11);updated=x.copy();updated[0,11,selected]=current[selected]>0;updated[0,12,selected]=1;q=predict(model,updated)[0]
        priority=np.full(64,np.nan);priority[blocks]=score;priority=np.kron(priority.reshape(8,8),np.ones((8,8)))
        entropy=-(p*np.log2(np.clip(p,1e-8,1))+(1-p)*np.log2(np.clip(1-p,1e-8,1)))
        partial=np.ma.masked_where(x[0,12]==0,x[0,11]);revealed=np.ma.masked_where(~selected,current)
        fig,axes=plt.subplots(3,4,figsize=(16,11))
        panels=[(np.ma.masked_where(current<0,current),'Original current active fire',cmap,0,1),(partial,'Partially observed (grey unknown)',cmap,0,1),
            (p,'Initial next-day forecast','inferno',0,1),(entropy,'Predictive entropy (bits)','viridis',0,1),
            (np.ma.masked_invalid(priority),'Learned forecast-utility priority','coolwarm',-priority_limit,priority_limit),
            (selected,'Selected survey pixels','Blues',0,1),(revealed,'Newly revealed original observations',cmap,0,1),(q,'Updated next-day forecast','inferno',0,1),
            (np.ma.masked_where(actual<0,actual),'Actual next-day active fire',cmap,0,1),(errors(actual,p,threshold),'Before: TPgreen/FPorange/FNpink',None,None,None),
            (errors(actual,q,threshold),'After: TPgreen/FPorange/FNpink',None,None,None),(np.ma.masked_where(~recoverable,np.ones((64,64))),'Initially recoverable missing area','Greys',0,1)]
        for ax,(image,title,color,lo,hi) in zip(axes.flat,panels):
            ax.imshow(image,cmap=color,vmin=lo,vmax=hi);ax.set_title(title,fontsize=10);ax.axis('off')
        stem=f'test_{index:04d}_scenario{row["scenario"]}';fig.suptitle(f'{stem} | {s["kind"]} {s["fraction"]:.0%} hidden | {selected.sum()}pixels acquired | map AP change {delta:+.4f}')
        fig.tight_layout();fig.savefig(HERE/'figures'/(stem+'.png'),dpi=120);plt.close(fig)
        np.savez_compressed(HERE/'figures'/(stem+'.npz'),current=current,partial=x[0,11],valid=x[0,12],initial=p,entropy=entropy,priority=priority,selected=selected,revealed=np.where(selected,current,-1),updated=q,actual=actual)
        descriptions.append(dict(file='figures/'+stem+'.png',map_index=index,scenario=row['scenario'],ap_change=delta,kind=s['kind'],hidden=s['fraction'],actual_cost_pixels=int(selected.sum())))
    save(HERE/'visual_examples.json',descriptions);return descriptions

def plots():
    (HERE/'figures').mkdir(exist_ok=True)
    if (HERE/'test_summary.json').exists():
        groups=read(HERE/'test_summary.json')['groups'];fig,ax=plt.subplots(figsize=(10,6))
        for name in ['proximity','risk','uncertainty','combined','linear','learned','oracle_ap','oracle_loss']:
            g=[groups[f'{name}@{b:.2f}'] for b in [.05,.1,.2]];ax.plot([v['mean_map_cost_fraction']*100 for v in g],[v['pixel_ap_float16'] for v in g],marker='o',label=name)
        random=[np.mean([groups[f'random{i}@{b:.2f}']['pixel_ap_float16'] for i in range(3)]) for b in [.05,.1,.2]]
        ax.plot([groups[f'learned@{b:.2f}']['mean_map_cost_fraction']*100 for b in [.05,.1,.2]],random,'k:',marker='o',label='random mean(3seeds)')
        ax.axhline(groups['none@0.00']['pixel_ap_float16'],color='gray',ls='--',label='no acquisition');ax.set_xlabel('Newly observed pixels (% complete map)');ax.set_ylabel('Global pixel average precision');ax.legend(fontsize=8);ax.set_title('Matched-cost acquisition; oracle curves are retrospective diagnostics');fig.tight_layout();fig.savefig(HERE/'figures/acquisition_curves.png',dpi=130);plt.close(fig)
        selection=read(HERE/'selection.json');budget_fraction=selection['primary_budget'];rr=[]
        for p in (HERE/'evaluation/test').glob('*.json'):rr.extend(read(p)['rows'])
        fig,ax=plt.subplots(figsize=(9,5))
        for name in ['none','learned',selection['strongest_heuristic'],'oracle_ap']:
            yy=[]
            for f in [.25,.5,.75]:
                values=[r['ap'] for r in rr if r['method']==name and r['hidden_fraction']==f and r['budget']==(0 if name=='none' else budget_fraction) and r['ap'] is not None];yy.append(np.mean(values))
            ax.plot([25,50,75],yy,marker='o',label=name)
        ax.set_xlabel('Geographical coverage obscured (%)');ax.set_ylabel('Mean positive-target-map AP');ax.legend();fig.tight_layout();fig.savefig(HERE/'figures/missingness.png',dpi=130);plt.close(fig)
    if (HERE/'forecaster_history.json').exists():
        h=read(HERE/'forecaster_history.json');fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h]);ax[0].set_title('Forecaster training loss');ax[1].plot([r['epoch'] for r in h],[r['validation_pixel_ap'] for r in h]);ax[1].set_title('Partial-information validation pixel AP')
        for a in ax:a.set_xlabel('Epoch')
        fig.tight_layout();fig.savefig(HERE/'figures/forecast_training.png',dpi=130);plt.close(fig)
    if (HERE/'utility_history.json').exists():
        h=read(HERE/'utility_history.json');fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h]);ax[0].set_title('Acquisition learner training loss');ax[1].plot([r['epoch'] for r in h],[r['mean_selected_true_utility'] for r in h]);ax[1].set_title('Validation top-ranked actual utility')
        for a in ax:a.set_xlabel('Epoch')
        fig.tight_layout();fig.savefig(HERE/'figures/acquisition_training.png',dpi=130);plt.close(fig)
        data=[];ap_changes=[]
        for path in (HERE/'labels/train').glob('*.npz'):
            record=np.load(path);data.append(record['utility']);ap_changes.append(record['delta_ap'])
        utility_values=np.concatenate(data);ap_values=np.concatenate(ap_changes);finite=np.isfinite(ap_values)
        correlation=float(np.corrcoef(utility_values[finite],ap_values[finite])[0,1]) if finite.sum()>1 and ap_values[finite].std()>0 else None
        save(HERE/'target_alignment.json',dict(total_candidate_labels=len(utility_values),ap_defined_candidates=int(finite.sum()),
            balanced_utility_ap_delta_pearson=correlation,note='Diagnostic alignment of training targets, not independent outcome evidence; AP-undefined candidates retained for balanced-utility training.'))
        u=np.concatenate(data);fig,ax=plt.subplots(figsize=(9,4));ax.hist(u,bins=150);ax.set_yscale('log');ax.set_xlabel('Marginal balanced-loss reduction (negative retained)');ax.set_ylabel('Candidate examples (log count)');fig.tight_layout();fig.savefig(HERE/'figures/utility_distribution.png',dpi=130);plt.close(fig)
        curves=[]
        for name in ['utility_maps25','utility_maps50','utility']:
            if (HERE/(name+'_training.json')).exists():
                v=read(HERE/(name+'_training.json'));curves.append((v['maps'],v['best_validation_selected_utility']))
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        if curves:
            curves.sort();ax[0].plot(*zip(*curves),marker='o')
        ax[0].set_xlabel('Original acquisition-fitting maps');ax[0].set_ylabel('Validation selected true utility')
        curves=[]
        for name in ['utility_scenarios1','utility_scenarios3','utility']:
            if (HERE/(name+'_training.json')).exists():
                v=read(HERE/(name+'_training.json'));curves.append((v['scenario_count'],v['best_validation_selected_utility']))
        if curves:
            curves.sort();ax[1].plot(*zip(*curves),marker='o')
        ax[1].set_xlabel('Correlated scenarios per original map');ax[1].set_ylabel('Validation selected true utility');fig.tight_layout();fig.savefig(HERE/'figures/acquisition_learning_curves.png',dpi=130);plt.close(fig)
    curves=[]
    for name in ['forecast_maps25','forecast_maps50','forecaster']:
        if (HERE/(name+'_training.json')).exists():
            t=read(HERE/(name+'_training.json'));curves.append((t['training_maps'],t['best_validation_ap']))
    if curves:
        curves.sort();fig,ax=plt.subplots(figsize=(7,4));ax.plot(*zip(*curves),marker='o');ax.set_xlabel('Original forecaster-fitting maps');ax.set_ylabel('Best validation AP, same mask protocol');fig.tight_layout();fig.savefig(HERE/'figures/forecast_learning_curve.png',dpi=130);plt.close(fig)

def main():
    plots();audit=read(HERE/'audit.json');splits=read(HERE/'splits.json');runtime=read(HERE/'runtime.json') if (HERE/'runtime.json').exists() else {}
    if not (HERE/'confidence_intervals.json').exists():
        text='# FireScout: INCONCLUSIVE — execution incomplete\n\n'
        text+='Completed artifacts: '+', '.join(p.name for p in HERE.glob('*.json'))+'\n\n'
        text+='No unexecuted acquisition/test result is claimed. Read saved stage histories and diagnostics.\n\n'
        text+='Resume from the exploration root using:\n\n```powershell\n& ./.venv/Scripts/python.exe -u ./wildfire/active_sensing/run.py --resume-minutes 30\n```\n\n'
        text+='The broader research hypothesis has not been rejected. Status: '+runtime.get('status','stage still running')+'\n'
        (HERE/'REPORT.md').write_text(text,encoding='utf-8');print('INCONCLUSIVE: partial report saved');return
    groups=read(HERE/'test_summary.json')['groups'];selection=read(HERE/'selection.json');b=selection['primary_budget'];strongest=selection['strongest_heuristic'];ci=read(HERE/'confidence_intervals.json');primary=ci['primary_global_pixel_ap'];learned=groups[f'learned@{b:.2f}'];strong=groups[f'{strongest}@{b:.2f}'];initial=groups['none@0.00'];oracle=groups[f'oracle_ap@{b:.2f}']
    region_rows=[]
    for path in (HERE/'evaluation/test').glob('*.json'):region_rows.extend(read(path).get('regional_candidate_diagnostics',[]))
    regional={}
    for name in sorted({r['region'] for r in region_rows}):
        rr=[r for r in region_rows if r['region']==name];count=sum(r['candidates'] for r in rr);defined=sum(r['ap_defined'] for r in rr)
        regional[name]=dict(candidates=count,mean_utility=sum(r['mean_utility']*r['candidates'] for r in rr)/count,
            mean_ap_change=sum(r['mean_ap_change']*r['ap_defined'] for r in rr if r['mean_ap_change'] is not None)/defined if defined else None)
    save(HERE/'regional_candidate_diagnostics.json',regional)
    delta=primary['pixel_ap_difference'];lo,hi=primary['paired_map_bootstrap_95ci'];relative=delta/strong['pixel_ap_float16'];new_delta=(learned['new_fire']['recall'] or 0)-(strong['new_fire']['recall'] or 0)
    decision='GO' if lo>0 and new_delta>=-.01 else 'INCONCLUSIVE'
    if hi<0:
        curves=[read(HERE/(n+'_training.json')) for n in ['utility_maps25','utility_maps50','utility'] if (HERE/(n+'_training.json')).exists()]
        if len(curves)==3 and curves[-1]['best_validation_selected_utility']<=curves[1]['best_validation_selected_utility']:
            decision='NO-GO FOR THE TESTED CONFIGURATION'
    seed2_key=f'learned_seed2@{b:.2f}'
    seed2_delta=groups[seed2_key]['pixel_ap_float16']-strong['pixel_ap_float16'] if seed2_key in groups else None
    if seed2_delta is not None and seed2_delta*delta<0:decision='INCONCLUSIVE'
    linear_advantage=learned['pixel_ap_float16']-groups[f'linear@{b:.2f}']['pixel_ap_float16']
    if decision=='GO' and linear_advantage<=0:decision='INCONCLUSIVE'
    fore=read(HERE/'forecaster_training.json');acq=read(HERE/'utility_training.json');labels=read(HERE/'train_label_summary.json');validation_labels=read(HERE/'eval_label_summary.json');diag=read(HERE/'restoration_diagnostic.json')
    diagnostic_rows=diag['rows'];single_random=float(np.mean([r['random_candidate_gain'] for r in diagnostic_rows]));risk_gain=float(np.mean([r['risk_gain'] for r in diagnostic_rows]));entropy_gain=float(np.mean([r['entropy_gain'] for r in diagnostic_rows]));strong_diagnostic='risk_gain' if risk_gain>=entropy_gain else 'entropy_gain'
    gaps=np.array([r['candidate_best_gain']-r[strong_diagnostic] for r in diagnostic_rows]);rng=np.random.default_rng(5122);gap_ci=np.quantile(gaps[rng.integers(len(gaps),size=(2000,len(gaps)))].mean(1),[.025,.975]).tolist()
    rows=['| Strategy | Pixel AP | AP gain vs no acquisition | IoU | Newly active recall | Acquired % whole map |','|---|---:|---:|---:|---:|---:|']
    names=['none','random0','random1','random2','proximity','risk','uncertainty','combined','linear','learned','oracle_loss','oracle_ap','full','outage']
    if seed2_key in groups:names.insert(names.index('oracle_loss'),'learned_seed2')
    if f'learned_sequential@{b:.2f}' in groups:names.insert(names.index('oracle_loss'),'learned_sequential')
    for name in names:
        key=f'{name}@{0. if name in ["none","outage"] else 1. if name=="full" else b:.2f}';v=groups[key]
        rows.append(f"| {name} | {v['pixel_ap_float16']:.5f} | {v['pixel_ap_improvement']:+.5f} | {(v['iou'] or 0):.4f} | {(v['new_fire']['recall'] or 0):.4f} | {v['mean_map_cost_fraction']*100:.3f} |")
    visual=examples();descriptions='\n'.join(f"- [{v['file']}]({v['file']}): map{v['map_index']}, {v['kind']}, {v['hidden']:.0%}hidden, AP change{v['ap_change']:+.4f}." for v in visual)
    curve_names=[p.name for p in HERE.glob('*_training.json') if p.name!='forecaster_training.json' and p.name!='utility_training.json']
    precision=read(HERE/'score_precision_check.json') if (HERE/'score_precision_check.json').exists() else []
    error=max([r['absolute_error'] for r in precision if r['absolute_error'] is not None] or [0])
    report=f'''# FireScout feasibility: {decision}

## Decision from executed evidence

**{decision}.** At the validation-selected budget of{b:.0%}of initially missing recoverable
pixels, learned acquisition changed next-day pixel AP by **{delta:+.5f}** versus the validation-selected
strongest heuristic ({strongest}), or **{relative*100:+.2f}%relative**. Paired original-map bootstrap95%CI:
**[{lo:+.5f},{hi:+.5f}]**. Newly active recall difference:{new_delta:+.4f}.
The test decision is not based on a rigid two-percentage-point rule. GO requires a positive
paired interval and no more than1absolute percentage point deterioration in new-fire recall;
the actual magnitude/cost tradeoff is reported for review. INCONCLUSIVE is not a rejection of
forecast-driven observation acquisition. A negative tested architecture result does not prove
the broader research problem impossible.
The neural-versus-linear utility AP difference is{linear_advantage:+.5f}. A result that does
not exceed the linear point estimate is not labeled GO for added neural value, even when
it improves on conventional observation heuristics.

## Data and separation of fitting roles

Local physical coverage: train{audit['train']['physically_complete_samples']}of14979declared,
official validation{audit['eval']['physically_complete_samples']}, official test{audit['test']['physically_complete_samples']}.
Every spatial chunk needed for each used row was checked before reading. Unavailable chunks
and their fill values were never treated as genuine maps. Audit includes missing environmental
values, natural unknown fire pixels, active/growth counts, fire-size/growth quantiles, exact
full-map duplicates and repeated fire-mask pairs. These are in `audit.json` and `data/*sample_audit.json`.

Forecaster fitting:{len(splits['forecaster_train'])}original maps; disjoint acquisition fitting
pool:{len(splits['acquisition_train'])}. The forecaster did not fit those acquisition-label maps.
This held-out official-training allocation avoids in-sample utility-label memorization without
the cost of multiple out-of-fold forecasters. All eligible unique local training maps are
assigned to one of these roles. Theforecaster uses all11environment variables, current fire,
and explicit observation validity (13channels). Natural unknowns remain unknown.

Validation roles are disjoint:768forecaster/checkpoint/calibration maps,96acquisition-validation
maps,96strategy-selection maps. Official partitions are preserved. Independent testing uses
{read(HERE/'test_summary.json')['maps']}original official-test maps, each with3visibility scenarios;
the previously inspected first256test indices are excluded. Exact duplicate full maps were
removed across roles/partitions. Numerical time/x/y row/grid indices are not incident/date/
geolocation metadata. Event-level independence cannot be established; even original maps
may be correlated crops of the same incident. No600-independent-wildfires claim is made.

## Actual training and supervision

Forecaster:{fore['architecture']}; **{fore['parameters']:,}parameters**. Fitting time
{fore['invocation_seconds']:.1f}s, best epoch{fore['best_epoch']};{len(fore['history'])}epochs executed.
Loss:{fore['loss']}. Dynamic independent cloud/multiple/regional masks span0/25/50/75/100%.
Environmental normalization uses forecaster-training maps only; missing environmental entries
are mean-imputed, not removed. Unknown targets are excluded from both BCE and Dice.
The model is not the old11,313parameter CNN. No auxiliary reconstruction head was added.

Acquisition supervision actually generated:{labels['original_maps']}original maps,
{labels['scenarios']}scenarios and **{labels['candidate_examples']:,}candidate-region examples**.
Validation labels:{validation_labels['original_maps']}maps/{validation_labels['candidate_examples']:,}candidates.
Training maps with a positive candidate gain:{labels['positive_gain_maps']}.
Utility fractions:negative{labels['fraction_negative']:.3f}, near-zero{labels['fraction_near_zero']:.3f},
positive{labels['fraction_positive']:.3f}, with1e-6near-zero tolerance. Raw negative utilities
are retained. Counts represent correlated augmentations, not independent incidents.

Every candidate starts from the same original incomplete state. Target utility is initial
minus updated per-map class-balanced BCE (mean positive and mean negative losses, or the
single available class), on exactly the same naturally known tomorrow pixels. AP, IoU and
new-fire IoU/recall changes are also cached. No-positive maps still have a defined utility.
Candidate regions are8x8; labels use batched frozen-forecaster inference. Caches store pooled
features/scalars rather than duplicated full-resolution inputs. Some training scenarios have
10/20%random pre-restoration to expose the model to sequential states.

Acquisition network:{acq['architecture']}; **{acq['parameters']:,}parameters**;
training{acq['seconds']:.1f}s. Loss:{acq['loss']}.
Inputs are only environmental/visible-fire/validity/initial-probability/entropy/geographical
pooled features and visible-fire distances. Circular wind features use sine/cosine. Hidden
true fire and tomorrow labels are excluded by the feature function signature and tests.
They are used only after a region is selected to simulate recovery or to score supervision.
The linear Ridge utility predictor is fitted on the same supervised examples and evaluated.

## Does observation acquisition have value?

On48representative validation maps, mean full-restoration balanced-loss gain was
{diag['mean_full_loss_gain']:+.6f}; mean best independent candidate gain was
{diag['mean_best_candidate_gain']:+.6f}, with positive candidates on
{diag['fraction_any_positive']:.1%}of maps. Mean within-map utility standard deviation:
{diag['mean_candidate_std']:.6f}. Mean independent single-region gains: random{single_random:+.6f},
risk{risk_gain:+.6f}, entropy{entropy_gain:+.6f}. Oracle-minus-stronger-heuristic gain:
{float(gaps.mean()):+.6f}, paired48map bootstrap95%CI[{gap_ci[0]:+.6f},{gap_ci[1]:+.6f}].
These single-region diagnostics have variable recoverable area; the primary comparison below
enforces exactly matched recovered-pixel costs. Complete per-map random, risk, entropy and oracle comparisons
are in `restoration_diagnostic.json`. Full information is a reference, not a mathematical
upper bound for an imperfect model. Oracle candidate selection is retrospective/nondeployable.

## Matched-cost held-out results

{chr(10).join(rows)}

No-acquisition/outage/full are references with different information availability. Full restores
all artificially hidden original observations, not naturally unknown ones. Oracle_loss ranks
retrospective balanced-loss gains; oracle_ap ranks retrospective one-step AP changes. Neither
is a deployable or globally optimal multi-step oracle. The learned-oracle AP gap at the
selected budget is{oracle['pixel_ap_float16']-learned['pixel_ap_float16']:+.5f}.

For every5/10/20%budget, all strategies restore exactly the same number of initially missing,
recoverable pixels in a scenario. The last selected block is deterministically truncated using
a state-fixed pixel order. Candidate blocks with fewer unknown pixels do not receive extra
cost allowance. Realized costs are saved. Random acquisition uses3seeds. Proximity falls back
to predicted risk when no fire is visible. Combined risk/entropy weight and primary budget
were selected on strategy-validation data and frozen in `selection.json` before testing.
Static multi-block acquisition is scored with an actual joint forecast, not by adding single-block
utilities. Sequential evaluation is included only if the prespecified validation trigger passed:
{selection.get('include_sequential',False)}. If included, priorities/forecasts update after every reveal.

Global AP is pixel-level AP of float16-rounded scores, accumulated exactly for those scores
in compact histograms. A validation numerical-precision check found maximum per-map AP change
{error:.7f}on{len(precision)}maps compared with float32. All methods use the same rounding.
Float32 per-map AP is retained as a secondary metric. Maps with no positive tomorrow pixels
have undefined per-map AP and are excluded only from that macro statistic/CI; they remain
in global AP, loss, confusion, cost and the primary global bootstrap. No pixel-level bootstrap
or independent-candidate confidence interval is used. Global bootstrap resamples original maps,
carrying all3obstruction variants together;500replicates. Secondary macro-AP intervals use2000.
Unverified incident overlap limits confidence-interval interpretation.

IoU/precision/recall and newly active precision/recall/IoU are in `metrics.csv`. New-fire masks
always use originally known current non-fire and known tomorrow pixels, unchanged across strategies.
Obscured/visible-region metrics are also retained. Brier scores and validation affine-logit
calibration are recorded; predictive entropy is not epistemic uncertainty and calibration is
not guaranteed. Stratified small/large fire, growth, visible/no-visible-fire, missingness and
obstruction results are in `confidence_intervals.json`.
Near(<8pixels), intermediate and far(>=24pixels) independent-candidate reveal diagnostics
are in `regional_candidate_diagnostics.json`, with no-visible-fire states reported separately.

## Learning behavior, compute and limitations

Executed additional training curves/seeds:{', '.join(curve_names) or 'none before budget cutoff'}.
See histories/plots for convergence, data-size and scenario-size behavior. Acquisition data-size
curves use nested original-map subsets; more scenario labels do not add independent geography.
Scenario-count curves also change visibility/pre-restoration diversity, so they are descriptive
and do not isolate the causal effect of example count alone.
Optional forecaster curves use the same architecture, masks, loss and early-stopping protocol.
A second utility seed, when present, has saved validation results; it is not used to tune test
choices and is also evaluated on the same test maps. Its primary AP advantage vs the frozen
heuristic is{seed2_delta if seed2_delta is not None else 'not executed'}. Opposite seed directions
make the feasibility verdict inconclusive. Weak forecaster accuracy or improving data curves
also limit negative conclusions.

Runtime status:{runtime.get('status','not available')}; elapsed recorded compute window
{runtime.get('elapsed_since_budget_start_seconds',0)/60:.1f}min. Sampled process-tree RSS sum peak
{runtime.get('sampled_process_tree_rss_peak_mib',0):.1f}MiB, including the external forecaster only
from monitoring start; shared pages may double count and this is not guaranteed whole-run peak.
CPU only,4PyTorch threads; no paid resources or new dependencies. Actual throughput benchmarks,
label-generation estimates and measured durations are in *_benchmark.json and runtime.json.
Estimated durations are distinct from completed durations. No original dataset download repeated.

The held-out acquisition fitting pool is357maps rather than the illustrative1500, because
the available official-training chunk must also support a1500map forecaster without label
memorization. This is an explicit diversity limitation, not hidden by the larger candidate count.
No reliable incident separation, continuous trajectories, physical cloud truth, real sensing cost,
drone flight/routing/battery constraints or operational validation are available here.

## Visual evidence and files

{descriptions}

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
'''
    report=re.sub(r'(?<=[\d%])(?=[A-Za-z])',' ',report).replace('Theforecaster','The forecaster')
    if (HERE/'environment_range_audit.json').exists():
        ranges=read(HERE/'environment_range_audit.json')
        report+='\nAdditional data-quality audit: wind direction is outside 0–360 degrees at '+f"{100*ranges['wind_out_of_range_fraction']:.3f}%"+' of training pixels. Raw channels remain consistent throughout this pilot; normalization clips extreme standardized values. Derived wind features are periodic sine/cosine. These anomalous values and possible interpolation/fill artifacts limit physical interpretation; see environment_range_audit.json.\n'
    (HERE/'REPORT.md').write_text(report,encoding='utf-8');save(HERE/'decision.json',dict(verdict=decision,primary_ap_advantage=delta,relative_advantage=relative,paired_95ci=[lo,hi],new_fire_recall_difference=new_delta));print(decision)
if __name__=='__main__':main()

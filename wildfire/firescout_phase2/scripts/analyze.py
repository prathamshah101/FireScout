"""Saved-result statistics, efficiency, visual evidence and explicit scientific answers."""
from pathlib import Path
import sys,csv,threading,platform,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from phase2 import *
import importlib.util
spec=importlib.util.spec_from_file_location('phase2_evaluation',ROOT/'scripts/evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
import pandas as pd
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

FIG=ROOT/'results/figures';FIG.mkdir(parents=True,exist_ok=True)
NAMES={'linear':'Existing linear','spatial':'Original spatial CNN','mlp':'Feature-matched MLP','spatial_rank':'Ranking-only spatial CNN','hybrid_reg':'Hybrid · regression','hybrid_rank':'Hybrid · ranking','random':'Random','proximity':'Proximity','risk':'Risk','uncertainty':'Uncertainty','combined':'Risk + uncertainty','oracle':'Retrospective oracle','none':'No acquisition','full':'Full information'}

def md(frame,columns):
    out=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for _,row in frame.iterrows():out.append('| '+' | '.join(f'{row[k]:.6f}' if isinstance(row[k],(float,np.floating)) else str(row[k]) for k in columns)+' |')
    return '\n'.join(out)

def statistics():
    path=ROOT/'results/confidence_intervals.json'
    if path.exists():return read(path)
    selection=read(ROOT/'results/selection.json');winner=selection['primary_model'];names=list(dict.fromkeys([winner,'linear',selection['strongest_conventional'],'spatial','spatial_rank','hybrid_reg','hybrid_rank','mlp',winner+'_seed2']));files=sorted((ROOT/'results/evaluation/test').glob('*.json'));n=len(files);matrix={name:[[],[]] for name in names};rows=[]
    for file in files:
        obj=read(file);rows.extend(obj['rows']);h=np.load(file.with_suffix('.npz'));positive=h['positive'];negative=h['negative']
        for name in names:
            ix=obj['groups'].index(name+'@0.20')
            matrix[name][0].append(positive[ix].astype(np.float32));matrix[name][1].append(negative[ix].astype(np.float32))
        h.close()
    rng=np.random.default_rng(20261201);weights=np.stack([np.bincount(a,minlength=n) for a in rng.integers(0,n,size=(500,n))]).astype(np.float32);bootstrap={}
    for name,(pos,neg) in matrix.items():
        a=weights@np.stack(pos);b=weights@np.stack(neg);bootstrap[name]=np.array([ev.oldstats.histogram_ap(x,y) for x,y in zip(a,b)])
    metrics=pd.read_csv(ROOT/'results/test_metrics.csv');points=metrics[metrics.budget==.2].set_index('method');pairs=[(winner,'linear','primary'),(winner,selection['strongest_conventional'],'secondary'),('spatial_rank','spatial','ablation'),('hybrid_rank','hybrid_reg','ablation'),('mlp','linear','ablation'),(winner,'spatial','secondary'),(winner+'_seed2','linear','replication'),(winner,winner+'_seed2','seed_variation')];out=[]
    for a,b,role in pairs:
        out.append(dict(model=a,comparator=b,role=role,ap_difference=float(points.loc[a,'global_ap']-points.loc[b,'global_ap']),relative_ap_difference=float((points.loc[a,'global_ap']-points.loc[b,'global_ap'])/points.loc[b,'global_ap']),paired_map_bootstrap_95ci=np.quantile(bootstrap[a]-bootstrap[b],[.025,.975]).tolist(),original_maps=n,replicates=500))
    frame=pd.DataFrame(rows);frame.to_csv(ROOT/'results/per_scenario_metrics.csv',index=False);budget=frame[frame.budget==.2];pivot=budget.pivot(index=['index','scenario'],columns='method',values='ap');base=budget[budget.method=='linear'].set_index(['index','scenario']);groups={
        'low_missingness':base.hidden_fraction==.25,'high_missingness':base.hidden_fraction==.75,'small_fire':base.current_fire_pixels<32,'large_fire':base.current_fire_pixels>=32,'cloud':base.kind=='cloud','scattered_obstruction':base.kind=='multiple','regional_obstruction':base.kind=='regional','no_visible_fire':base.visible_fire_pixels==0,'multiple_fire_components':base.fire_components>=2,'substantial_growth':base.growth_pixels>=16,'high_oracle_opportunity':base.oracle_single_region_opportunity>=selection['oracle_opportunity_threshold'],'low_oracle_opportunity':base.oracle_single_region_opportunity<selection['oracle_opportunity_threshold']}
    subgroup=[]
    for label,mask in groups.items():
        delta=(pivot[winner]-pivot.linear).reindex(base.index)[mask];subgroup.append(dict(subgroup=label,scenarios=int(mask.sum()),original_maps=int(base[mask].index.get_level_values(0).nunique()),ap_defined_scenarios=int(delta.notna().sum()),mean_defined_map_ap_difference=float(delta.mean()) if delta.notna().any() else None,policy='Predefined subgroup definitions; exploratory macro AP, no subgroup superiority claim or multiple-testing correction.'))
    pd.DataFrame(subgroup).to_csv(ROOT/'results/subgroups.csv',index=False);result=dict(comparisons=out,subgroups=subgroup,policy='Paired bootstrap clusters original maps with all3variants; global AP includes negative-only maps. Primary comparison fixed before test. Secondary/ablation intervals unadjusted for multiplicity. No incident IDs available.');save(path,result);return result

def benchmark():
    path=ROOT/'results/efficiency.csv'
    if path.exists():return pd.read_csv(path)
    selected=read(ROOT/'results/selection.json');names=['linear','spatial','mlp','spatial_rank','hybrid_reg','hybrid_rank','uncertainty',selected['strongest_conventional']];names=list(dict.fromkeys(names));models={n:load_model(n) for n in names if n not in ev.CONVENTIONAL};fore=f.load_forecaster();data=f.FinalData('eval');maps=read(ROOT/'data/splits.json')['validation'][:12];records=[];rng=np.random.default_rng(20261201);peak=[0.];stop=threading.Event();process=psutil.Process()
    def memory():
        while not stop.wait(.02):peak[0]=max(peak[0],process.memory_info().rss/2**20)
    thread=threading.Thread(target=memory,daemon=True);thread.start()
    try:
        for repeat in range(3):
            for index in maps:
                state=ev.scene(index,'validation',fore);j=1;current=state['current'];eligible=state['eligible'][j];h=state['hidden'][j];s=ev.scenario(index,j,'eval')
                for name in rng.permutation(names):
                    begin=time.perf_counter();x=data.input([index],h[None]);prep=time.perf_counter()-begin;t=time.perf_counter();prob=f.predict(fore,x)[0];shared=time.perf_counter()-t;t=time.perf_counter()
                    if not eligible.any():values=np.zeros(64,np.float32)
                    elif name=='spatial' or name=='spatial_rank':
                        frame=f.spatial_input(x[0],prob,eligible).astype(np.float16);values=scores(name,frame[None],np.zeros((1,64,39),np.float32),loaded=models[name])[0]
                    elif name in ev.CONVENTIONAL:values=conventional_values(name,x[0],prob,eligible,s['seed'])
                    else:
                        feat,ids=p.candidate_features(x[0,:11],x[0,13],x[0,14]>0,prob,eligible,np.asarray(data.env[index,1]));features=np.zeros((64,39),np.float32);features[ids]=feat
                        values=scores(name,f.spatial_input(x[0],prob,eligible).astype(np.float16)[None] if name.startswith('hybrid') else np.zeros((1,21,64,64),np.float16),features[None],loaded=models[name])[0]
                    ids=np.flatnonzero(state['valid'][j]);order=ids[np.argsort(-values[ids],kind='stable')];observed=p.reveal_mask(eligible,order,.2,s['seed']+11);acquisition=time.perf_counter()-t;x[0,13,observed]=current[observed]>0;x[0,14,observed]=1;t=time.perf_counter();q=f.predict(fore,x);update=time.perf_counter()-t
                    records.append(dict(method=str(name),repeat=repeat,index=index,input_preprocess_ms=1000*prep,shared_forecast_ms=1000*shared,acquisition_only_ms=1000*acquisition,forecast_update_ms=1000*update,end_to_end_ms=1000*(time.perf_counter()-begin)))
    finally:stop.set();thread.join()
    frame=pd.DataFrame(records);frame.to_csv(ROOT/'results/efficiency_samples.csv',index=False);output=[]
    for name in names:
        d=frame[(frame.method==name)&(frame.repeat>0)];train=ROOT/'results'/f'{name}_training.json';meta=read(train) if train.exists() else read(FINAL/'results'/('spatial_training.json' if name=='spatial' else 'pooled_training.json' if name=='mlp' else 'linear_training.json')) if name not in ev.CONVENTIONAL else dict(parameters=0,seconds=0)
        output.append(dict(method=name,parameters=int(meta['parameters']),historical_or_phase2_training_seconds=meta['seconds'],new_phase2_training=bool(train.exists()),acquisition_only_mean_ms=float(d.acquisition_only_ms.mean()),acquisition_only_p95_ms=float(d.acquisition_only_ms.quantile(.95)),shared_forecast_mean_ms=float(d.shared_forecast_ms.mean()),forecast_update_mean_ms=float(d.forecast_update_ms.mean()),end_to_end_mean_ms=float(d.end_to_end_ms.mean()),samples=len(d)))
    output=pd.DataFrame(output);output.to_csv(path,index=False);save(ROOT/'results/efficiency_metadata.json',dict(process_peak_rss_mib=peak[0],warmup='first repetition discarded;2measured ×12validationmaps; randomized method order',timing='Raw input preprocessing + initial forecast + feature construction/acquisition + updated forecast measured directly; no real collection latency.',cpu_threads=torch.get_num_threads(),gpu_used=False));return output

def plots_and_cases(metrics,eff):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','figure.dpi':130});selection=read(ROOT/'results/selection.json');winner=selection['primary_model'];rows=pd.read_csv(ROOT/'results/per_scenario_metrics.csv');val=pd.read_csv(ROOT/'results/validation_metrics.csv');a=arrays('train');mask=np.asarray(a['eligible']);ap=np.array(a['ap_delta']);u=np.array(a['utility'])
    for filename,names,title in [('budget_performance',['linear','spatial',winner,'uncertainty','oracle'],'Forecast performance under matched observation budgets'),('ranking_ablation',['spatial','spatial_rank','hybrid_reg','hybrid_rank','mlp','linear'],'Objective and architecture ablations · fresh test')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for name in names:
            d=metrics[metrics.method==name].sort_values('budget');ax.plot(d.budget*100,d.global_ap,'o-',label=NAMES.get(name,name))
        ax.set(xlabel='Missing observations recovered (%)',ylabel='Global pixel AP',title=title);ax.legend(fontsize=8);fig.savefig(FIG/f'{filename}.png');plt.close(fig)
    ci=read(ROOT/'results/confidence_intervals.json')['comparisons'];fig,ax=plt.subplots(figsize=(10,4));yy=np.arange(len(ci));point=np.array([100*q['ap_difference'] for q in ci]);lower=np.array([100*q['paired_map_bootstrap_95ci'][0] for q in ci]);upper=np.array([100*q['paired_map_bootstrap_95ci'][1] for q in ci]);ax.hlines(yy,lower,upper,color='#139d95');ax.scatter(point,yy,color='#139d95');ax.set_yticks(yy,[q['model']+' − '+q['comparator'] for q in ci]);ax.axvline(0,color='#888888',ls='--');ax.invert_yaxis();ax.set(xlabel='Absolute AP percentage-point difference',title='Paired map-bootstrap95%intervals · primary20%budget');fig.tight_layout();fig.savefig(FIG/'confidence_intervals.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,values,title in [(axes[0],ap,'AP utility'),(axes[1],u,'Balanced-loss utility')]:
        values=values[mask&np.isfinite(values)];ax.hist(values,bins=100,range=np.quantile(values,[.005,.995]),color='#159d95');ax.set_yscale('log');ax.set(title=title+' · central99%range',xlabel='Actual candidate gain',ylabel='Count (log)')
    fig.tight_layout();fig.savefig(FIG/'utility_distribution.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for path in (ROOT/'results').glob('*_history.json'):
        if any(q in path.stem for q in ['025','050','seed2']):continue
        history=pd.DataFrame(read(path));axes[0].plot(history.epoch,history.train_loss,label=path.stem.replace('_history',''));axes[1].plot(history.epoch,history.validation_selected_ap_delta,label=path.stem.replace('_history',''))
    axes[0].set(title='Training objective (different scales)',xlabel='Epoch',ylabel='Loss');axes[1].set(title='Validation selected-region AP gain',xlabel='Epoch',ylabel='Mean defined AP gain');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'training_curves.png');plt.close(fig)
    learning=[]
    for prefix in ['linear',winner]:
        for fraction,count in [('025',750),('050',1500),('100',3000)]:
            name=prefix if fraction=='100' else prefix+'_'+fraction;learning.append(dict(model=prefix,original_maps=count,validation_normalized_aubc=ev.aubc(val.to_dict('records'),name),validation_ap20=float(val[(val.method==name)&(val.budget==.2)].global_ap.iloc[0])))
    pd.DataFrame(learning).to_csv(ROOT/'results/learning_curves.csv',index=False);fig,ax=plt.subplots(figsize=(8,4))
    for name,d in pd.DataFrame(learning).groupby('model'):ax.plot(d.original_maps,d.validation_normalized_aubc,'o-',label=NAMES.get(name,name))
    ax.set(xlabel='Unique original training maps',ylabel='Validation normalized area under AP–budget curve',title='Nested original-map learning curve · same64validation maps');ax.legend();fig.savefig(FIG/'data_learning_curve.png');plt.close(fig)
    paired=rows[rows.budget==.2].pivot(index=['index','scenario'],columns='method',values='ap');meta=rows[(rows.method=='linear')&(rows.budget==.2)].set_index(['index','scenario']);opportunity=paired.oracle-meta.initial_ap;improvement=paired[winner]-meta.initial_ap;fig,ax=plt.subplots(figsize=(7,5));ax.scatter(opportunity,improvement,s=10,alpha=.4);ax.axhline(0,color='#888888');ax.set(xlabel='Realized retrospective oracle AP gain',ylabel='Realized hybrid AP gain',title='Opportunity versus realized gain · defined per-map AP');fig.savefig(FIG/'oracle_opportunity.png');plt.close(fig)
    delta=paired[winner]-paired.linear;cases=delta.dropna().sort_values();eligible=meta[(meta.current_fire_pixels>=16)&(meta.growth_pixels>=16)].index;vis=cases[cases.index.isin(eligible)];vis=vis if len(vis)>1 else cases;chosen=[vis.index[-1],vis.index[0]];fore=f.load_forecaster();loaded=load_model(winner);case_meta=[]
    for number,(index,j) in enumerate(chosen):
        state=ev.scene(int(index),'test',fore);feature=state['features'][j];linear=linear_score(feature,np.load(FINAL/'checkpoints/linear_utility.npz'));hybrid=scores(winner,state['frame'][j:j+1],feature[None],loaded=loaded)[0];correction=hybrid-linear;s=ev.scenario(int(index),int(j),'test');selected=[];forecast=[]
        for priority in [linear,hybrid]:
            ids=np.flatnonzero(state['valid'][j]);order=ids[np.argsort(-priority[ids],kind='stable')];reveal=p.reveal_mask(state['eligible'][j],order,.2,s['seed']+11);x=state['x'][j].copy();x[13,reveal]=state['current'][reveal]>0;x[14,reveal]=1;selected.append(reveal);forecast.append(f.predict(fore,x[None])[0])
        path=ROOT/'results'/f'case_{number+1}_{index}.npz';np.savez_compressed(path,index=index,scenario=j,linear_priority=linear.reshape(8,8),neural_correction=correction.reshape(8,8),hybrid_priority=hybrid.reshape(8,8),linear_selected=selected[0],hybrid_selected=selected[1],initial=state['prob'][j],linear_forecast=forecast[0],hybrid_forecast=forecast[1],current=state['current'],target=state['target'],valid_candidates=state['valid'][j].reshape(8,8),hidden=state['hidden'][j])
        fig,axes=plt.subplots(2,4,figsize=(14,8));valid=state['valid'][j];raw=[linear,correction,hybrid];titles=['Linear score','Neural correction (signed)','Final hybrid score']
        for ax,value,title in zip(axes[0,:3],raw,titles):
            if 'correction' in title:scale=max(float(abs(value[valid]).max()),1e-6);bounds=dict(vmin=-scale,vmax=scale)
            else:bounds=dict(vmin=float(min(linear[valid].min(),hybrid[valid].min())),vmax=float(max(linear[valid].max(),hybrid[valid].max())))
            im=ax.imshow(np.where(valid,value,np.nan).reshape(8,8),cmap='RdBu_r' if 'correction' in title else 'viridis',**bounds);ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.04)
        axes[0,3].imshow(state['target'],cmap=ListedColormap(['#8392a5','#152238','#fa8249']),vmin=-1,vmax=1);axes[0,3].set_title('Actual next-day fire')
        for ax,value,title in zip(axes[1,:3],[state['prob'][j],forecast[0],forecast[1]],['Initial forecast','Linear update','Hybrid update']):ax.imshow(value,cmap='inferno',vmin=0,vmax=1);ax.set_title(title)
        for ax,sel in zip(axes[1,1:3],selected):yy,xx=np.where(sel);ax.scatter(xx,yy,s=.2,c='#36d7c0',alpha=.6)
        difference=np.zeros((64,64));difference[selected[0]]=1;difference[selected[1]]=2;difference[selected[0]&selected[1]]=3;axes[1,3].imshow(difference,cmap=ListedColormap(['#142035','#f4a342','#36d7c0','#d8e5ef']),vmin=0,vmax=3);axes[1,3].set_title('Selected regions\nlinear orange / hybrid teal / both white',fontsize=9)
        for ax in axes.ravel():ax.set_xticks([]);ax.set_yticks([])
        title='Most favorable' if number==0 else 'Least favorable';filename='success' if number==0 else 'failure';fig.suptitle(f'{title} · held-out patch {index}, scenario {j} · hybrid − linear AP {delta.loc[(index,j)]:+.3f}\nPost-test illustration only; all cases remain in aggregate metrics',fontsize=13);fig.subplots_adjust(top=.88,hspace=.22,wspace=.25);fig.savefig(FIG/f'hybrid_{filename}.png');plt.close(fig);case_meta.append(dict(label=title,index=int(index),scenario=int(j),ap_difference=float(delta.loc[(index,j)]),arrays=str(path.relative_to(ROOT))))
    save(ROOT/'results/cases.json',case_meta)
    point=metrics[metrics.budget==.2].set_index('method');fig,ax=plt.subplots(figsize=(9,5));ax.scatter(eff.end_to_end_mean_ms,[point.loc[n,'global_ap'] for n in eff.method],s=50)
    for i,r in eff.iterrows():ax.annotate(NAMES.get(r.method,r.method),(r.end_to_end_mean_ms,point.loc[r.method,'global_ap']),xytext=(3,5+(i%3)*7),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Measured warm CPU end-to-end latency (ms)',ylabel='Fresh test global AP at20%budget',title='Measured cost versus forecasting quality');fig.savefig(FIG/'runtime_tradeoff.png');plt.close(fig)
    return learning

def verify():
    before=read(ROOT/'preservation.json');bad=[]
    for relative,entry in before.items():
        prefix,name=relative.split('/',1);path=(FINAL if prefix=='final' else f.PILOT)/name
        if not path.exists() or path.stat().st_size!=entry['bytes']:bad.append(relative)
        elif 'sha256' in entry and hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:bad.append(relative)
    assert not bad,bad[:10];split=read(ROOT/'data/splits.json');assert not set(split['test'])&set(split['forbidden_test']);test_files=list((ROOT/'results/evaluation/test').glob('*.json'));assert {int(q.stem) for q in test_files}==set(split['test'])
    assert (ROOT/'results/selection.json').stat().st_mtime<=min(q.stat().st_mtime for q in test_files)
    for path in test_files:
        rows=read(path)['rows']
        for j in range(3):
            for budget in BUDGETS:assert len({r['cost_pixels'] for r in rows if r['scenario']==j and r['budget']==budget})==1
        state=dict(np.load(ROOT/'data/scenarios/test'/path.with_suffix('.npz').name))
        for j in range(3):
            assert not state['x'][j,13][state['eligible'][j]].any()
            assert not state['x'][j,14][state['eligible'][j]].any()
    prior=read(FINAL/'data/splits.json');assert not set(prior['forecaster_train'])&set(split['nested_maps']['100'])
    a=arrays('eval');norm=np.load(ROOT/'data/norm_100.npz');features=np.array(a['features'][:2]);base=linear_score(features,norm);m=Correction().eval()
    with torch.inference_mode():output,delta=m(torch.from_numpy(np.array(a['input'][:2],np.float32)),torch.from_numpy(((features-norm['mean'])/norm['std']).astype(np.float32)),torch.from_numpy(base.astype(np.float32)))
    assert np.array_equal(output.numpy(),base.astype(np.float32)) and not delta.any()
    save(ROOT/'results/verification.json',dict(passed=True,preserved_files=len(before),untouched_test_maps=len(split['test']),exact_matched_costs=True,selection_precedes_test=True,zero_initialization_matches_linear=True,forecaster_sha256=hashlib.sha256((FINAL/'checkpoints/forecaster_best.pt').read_bytes()).hexdigest()))

def report(metrics,eff,intervals,learning):
    diag=read(ROOT/'results/diagnostics.json');selected=read(ROOT/'results/selection.json');winner=selected['primary_model'];primary=intervals['comparisons'][0];point=metrics[metrics.budget==.2].copy();point['strategy']=point.method.map(lambda x:NAMES.get(x,x));oracle=float(point[point.method=='oracle'].global_ap.iloc[0]);linear=float(point[point.method=='linear'].global_ap.iloc[0]);hybrid=float(point[point.method==winner].global_ap.iloc[0]);full_ap=float(metrics[metrics.method=='full'].global_ap.iloc[0]);frozen=read(ROOT/'results/hybrid_choice.json');counts=read(ROOT/'data/splits.json');history=read(ROOT/'results'/f'{winner}_training.json');features=pd.read_csv(ROOT/'results/feature_comparison.csv');curves=pd.DataFrame(learning);cost=eff.copy();cost['strategy']=cost.method.map(lambda x:NAMES.get(x,x));pairs=pd.DataFrame([dict(model=v['model'],comparator=v['comparator'],role=v['role'],AP_gain_pp=100*v['ap_difference'],CI_low_pp=100*v['paired_map_bootstrap_95ci'][0],CI_high_pp=100*v['paired_map_bootstrap_95ci'][1]) for v in intervals['comparisons']]);au=[]
    for name in list(point.method):au.append(dict(model=name,normalized_aubc=ev.aubc(metrics.to_dict('records'),name)))
    aucframe=pd.DataFrame(au);aucframe.to_csv(ROOT/'results/test_aubc.csv',index=False)
    target=linear;possible=metrics[(metrics.method==winner)&(metrics.global_ap>=target)];equivalent=float(possible.budget.min()) if len(possible) else None
    save(ROOT/'results/budget_equivalence.json',dict(target='Linear globalAP at20%recovery',target_ap=target,smallest_evaluated_hybrid_budget=equivalent,policy='Discrete point-estimate curve comparison only; no interpolation, guaranteed monotonicity or statistical equivalence claim.'))
    contrast=[]
    by_method=point.set_index('method')
    for a,b,label in [('spatial_rank','spatial','Ranking-only spatial versus original combined-loss spatial'),('hybrid_reg','linear','Regression neural correction versus linear'),('hybrid_rank','hybrid_reg','Hybrid ranking versus hybrid regression'),('mlp','linear','Feature-matched nonlinear MLP versus linear')]:contrast.append(dict(modification=label,ap_difference=float(by_method.loc[a,'global_ap']-by_method.loc[b,'global_ap'])))
    greatest=max(contrast,key=lambda v:v['ap_difference']);save(ROOT/'results/ablation_contrasts.json',dict(contrasts=contrast,largest_observed_point_contrast=greatest,policy='Post-evaluation interpretation; not model selection or a causal decomposition.'))
    learning_pivot=curves.pivot(index='original_maps',columns='model',values='validation_normalized_aubc');learning_pivot['hybrid_minus_matching_linear']=learning_pivot[winner]-learning_pivot.linear;learning_pivot.to_csv(ROOT/'results/learning_curve_gaps.csv')
    hscale=float(learning_pivot.loc[3000,winner]-learning_pivot.loc[750,winner]);lscale=float(learning_pivot.loc[3000,'linear']-learning_pivot.loc[750,'linear'])
    scaling_interpretation='Both models improve over750→3,000maps, but the linear anchor improves more; this does not support disproportionate neural data scaling.' if 0<hscale<lscale else 'The hybrid gains more over750→3,000maps than linear, but three single-seed nested points do not confirm a general neural scaling advantage.' if hscale>lscale else 'The observed nested curves do not establish a monotonic neural data-scaling advantage.'
    preferred='A positive primary advantage is supported by this map-bootstrap interval.' if primary['paired_map_bootstrap_95ci'][0]>0 else 'The primary interval includes zero; superiority over linear is not established.' if primary['paired_map_bootstrap_95ci'][1]>=0 else 'The primary interval is below zero; the hybrid is worse than linear in this evaluation.'
    memory=read(ROOT/'results/efficiency_metadata.json')['process_peak_rss_mib']
    validation_table=pd.DataFrame([dict(model=name,validation_normalized_aubc=value) for name,value in frozen['scores'].items()])
    ranking_ci=next(v for v in intervals['comparisons'] if v['model']=='hybrid_rank' and v['comparator']=='hybrid_reg')
    outcome_a='Evidence supports a hybrid-versus-linear gain at the primary budget (qualified Outcome A).' if primary['paired_map_bootstrap_95ci'][0]>0 else 'Outcome A is not established; linear remains a competitive practical choice under this experiment (a qualified Outcome D, not proof that no nonlinear relationship is learnable).'
    outcome_b='The hybrid-ranking contrast provides exploratory support for Outcome B.' if ranking_ci['paired_map_bootstrap_95ci'][0]>0 else 'Outcome B is not reliably established for the hybrid-ranking contrast.'
    text=f'''# FireScout Phase 2 — hybrid neural observation acquisition

## Measured conclusion

Validation selected **{winner}**, using normalized area under the global-AP versus observation-budget curve (0%, 5%, 10%, 20%, 30%) on the same64original strategy-validation maps. The fresh official test contains **{len(counts['test'])} original maps ×3visibility scenarios**. Primary20%recovery global AP is **{hybrid:.6f} hybrid versus {linear:.6f} existing linear**: **{100*primary['ap_difference']:+.3f} absolute percentage points**, 95%paired-map-bootstrap interval **[{100*primary['paired_map_bootstrap_95ci'][0]:+.3f}, {100*primary['paired_map_bootstrap_95ci'][1]:+.3f}]**. {preferred} No rigid2-point threshold was applied.

The objective was selected **among the two hybrids**, not by claiming the hybrid was the best of every validation control. Full selection evidence:

{md(validation_table,['model','validation_normalized_aubc'])}

## Reused evidence and data independence

Saved Phase1 results verify 6,000forecast-training maps, 3,000independent acquisition-supervision maps, 599previous final-test maps, ~153minutes CPU and ~2.3GBprocess-tree peak RSS. At20%, saved spatial AP0.285063, linear0.286660, uncertainty0.283147 and proximity0.280469. Those maps influenced this research direction and are diagnostic/development evidence only, not a fresh confirmatory set here. The frozen forecaster, cached370,359training candidate labels, all prior checkpoints and the existing dashboard are preserved. No data were downloaded and the forecaster was not retrained.

The Phase2 test excludes all POC/pilot/Phase1 used test IDs, exact hashes across known splits and all-unknown targets. This leaves {len(counts['test'])} eligible unused official test maps. Selection was frozen before their inference. Natural unknowns remain unknown. Splits/deduplication are map-based, not verified independent incidents; incident/date/geographic metadata are absent. Test eligibility is label-availability based, not performance based.

## 1. Why did linear previously outperform the spatial CNN?

The test point-estimate difference was small and its earlier exploratory interval crossed zero, so a universal causal explanation is unsupported. Measured representation and optimization differences offer plausible explanations. Linear receives explicit minimum/mean fire distances, local statistics and wind–centroid alignment. Original spatial CNN must learn several of these from pixels and pooled context. Its validation mean candidate Spearman correlation was {diag['validation_predictions']['spatial']['mean_candidate_spearman']:.4f}, versus {diag['validation_predictions']['linear']['mean_candidate_spearman']:.4f} for linear. Yet spatial's best validation top-candidate AP gain was higher ({diag['validation_predictions']['spatial']['mean_selected_ap_delta']:.5f} versus {diag['validation_predictions']['linear']['mean_selected_ap_delta']:.5f}); top-one utility selection does not guarantee best multi-block/global-AP acquisition.

The original CNN training loss decreased {diag['training_curve']['first_loss']:.4f}→{diag['training_curve']['last_loss']:.4f}, while validation selected AP peaked at epoch{diag['training_curve']['best_epoch']} then fell. This supports validation instability/overfitting more than a simple assertion of insufficient epochs. Nonzero score variance shows it was not an exactly constant predictor, although its median within-state variation was smaller than linear. These observations do not establish that a larger CNN or more epochs would improve downstream forecasts.

## 2. Was the comparison feature-matched?

No: it shared available environmental/observation information but not engineered representation. Phase2 hybrid receives both representations; the existing retrained pooled MLP already provides an exact engineered-feature nonlinear control and is reused rather than wastefully retrained.

{md(features,['feature','linear','original_spatial','hybrid'])}

Standardized linear coefficients are saved for diagnosis; correlated predictors and engineered geometry prevent a causal feature-importance interpretation.

## Architecture, supervision and controlled training

`hybrid_score = frozen_Ridge_score + CNN_correction`. The CNN reuses the original spatial encoder architecture from scratch, combines local/global spatial features with39standardized candidate features and the linear score, and emits64signed corrections. The final correction convolution is initialized exactly zero. Ridge is frozen. Three-fold original-map-grouped OOF Ridge predictions anchor training; all3mask variants stay in one fold. Each fold fits its own input normalization and coefficients; target units use the training-only scale defining the regression task. Validation/deployment use the full corresponding training-subset Ridge. The OOF/full discrepancy is measured in `results/oof_*.json`.

Regression uses Huber on combined linear+correction scores against the existing 0.7standardized AP-gain +0.3balanced-loss-gain target. Ranking uses vectorized sampled within-state pairs, weighted logistic loss, differences above0.05standardized units, and the **combined final score**. AP-undefined negative-only maps retain balanced-loss targets. Both hybrids penalize squared corrections with coefficient0.01. There is one preset regularizer and no search. Selected hybrid trainable parameters: {history['parameters']:,}; checkpoint epoch{history['best_epoch']}. Epoch0linear fallback is eligible, preventing claims of learned improvements if validation prefers no correction.

The original spatial model used Huber plus a smaller ranking term, not pure regression. Its new ranking-only control uses the same architecture, initialization seed, optimizer, input channels, data and batch8, but changes objective/pair sampling and has a bounded10-epoch/patience4schedule. The original early-stopped after14epochs with best9. Thus this is a close objective ablation, not perfect training-compute matching. No model is warm-started from a trained control for this comparison. Hybrid regression/ranking otherwise share architecture, data, initialization, regularizer and checkpoint criterion. The MLP is reused exactly from Phase1 (39→64→32→1,4,673parameters), with its original combined objective.

Acquisition training needs no new counterfactual predictions. New counterfactuals are computed once only for fresh test maps to support retrospective oracle/ranking diagnostics. Scenario inputs, targets and utility labels are kept separate in model calls. Fresh test predictions never enter training or selection.

## 3–5. Ranking, hybrid corrections and the most useful modification

All six requested controls and conventional strategies use the identical frozen forecaster, visibility masks, candidate regions and exact recovered-pixel budgets. The table below reports fresh-test20%globalAP; full/no-observation references and all four budgets are in the metrics CSV. Realized loss gains and acquired fire pixels are separate from surveyed area.

{md(point,['strategy','global_ap','ap_gain','mean_defined_map_ap','iou','new_fire_recall','mean_realized_loss_gain','mean_cost_pixels','mean_recovered_fire_pixels','mean_candidate_spearman','mean_selection_jaccard_linear'])}

Ablation differences are model-minus-comparator, in absolute AP percentage points:

{md(pairs,['model','comparator','role','AP_gain_pp','CI_low_pp','CI_high_pp'])}

Use these paired results to judge ranking versus the original CNN and hybrid ranking versus hybrid regression. Smaller regression error or better top-one utility alone is not evidence of better downstream acquisition. Secondary/ablation intervals are unadjusted for multiple comparisons and should not be presented as independent confirmatory discoveries. Full model point estimates, AUBC and curves are retained, including negative outcomes. A neural correction can change recommendations without improving them; mean selected-pixel Jaccard with linear quantifies that difference.

The largest observed point-estimate modification contrast is **{greatest['modification']}**, {100*greatest['ap_difference']:+.3f}AP percentage points. This is an exploratory description, not a causal proof or a new test-selected model. If the selected hybrid checkpoint is epoch0, the validated output is exactly the linear fallback and no effective neural correction benefit is demonstrated.

![Budget comparison](results/figures/budget_performance.png)

![Objective ablations](results/figures/ranking_ablation.png)

## 6. Does more original training data help?

Nested750/1,500/3,000original-map subsets use identical validation maps. Each subset fits its own statistics, Ridge and grouped OOF anchors; mask variants are never counted as independent maps. The hybrid architecture/objective is selected before this experiment. All three fractions have the same maximum10epoch schedule but can stop by validation patience or the780-second per-fit cap. Selected checkpoints and achieved epochs are recorded.

{md(curves,['model','original_maps','validation_normalized_aubc','validation_ap20'])}

These are actual downstream validation curves, not training regression loss. Three nested points and one seed per subset do not establish a general scaling law or a statistically reliable plateau. Non-monotonic curves must remain visible. The full-data chosen architecture also has an independently initialized second seed; its test comparison is shown above, not used to select the primary seed or replace a model after testing.

The hybrid-minus-matching-linear AUBC gaps at750/1,500/3,000maps are {learning_pivot['hybrid_minus_matching_linear'].tolist()}. Increasing hybrid performance can arise from a better Ridge anchor; only this matched gap addresses an additional neural contribution. The hybrid full-minus750-map AUBC change is {float(learning_pivot.loc[3000,winner]-learning_pivot.loc[750,winner]):+.6f}; the corresponding linear change is {float(learning_pivot.loc[3000,'linear']-learning_pivot.loc[750,'linear']):+.6f}. These measured three-point differences do not establish hypothetical gains beyond3,000maps.

{scaling_interpretation}

Normalized fresh-test AUBC (trapezoidal0–30%, divided by0.3):

{md(aucframe,['model','normalized_aubc'])}

The smallest evaluated hybrid recovery budget reaching the linear20%globalAP point estimate is {equivalent if equivalent is not None else 'none among the evaluated budgets'}. This discrete curve check alone does not establish statistically comparable quality with fewer observations; no interpolation or monotonicity assumption was imposed.

![Original-map learning curves](results/figures/data_learning_curve.png)

## 7. Is forecasting the bottleneck?

On the earlier inspected test, linear captured only {diag['oracle_opportunity']['fraction_oracle_gain_realized']:.1%} of the retrospective oracle gain over initial forecasting; oracle-minus-linear AP was {diag['oracle_opportunity']['oracle_minus_linear']:.5f}. On the fresh test the corresponding oracle/linear AP values are {oracle:.6f}/{linear:.6f}. This indicates selection headroom under the existing forecaster; it does **not** demonstrate that observable inputs contain enough information to learn oracle decisions. Many improvements are very small, losses are heavy-tailed, and region interactions differ from isolated labels.

Fresh-test full-information AP is {full_ap:.6f}; retrospective20%oracle minus full-information AP is {oracle-full_ap:+.6f}. Full information is not guaranteed to outperform selected partial information in an imperfect learned model. This diagnoses non-monotonic forecast behavior, not a physical benefit of missing data. A separate phase could study missingness calibration and forecast robustness, but no forecasting weights or cached training labels were changed here.

Training labels contain {diag['labels']['balanced_loss_gain']['positive']:,}positive, {diag['labels']['balanced_loss_gain']['negative']:,}negative and {diag['labels']['balanced_loss_gain']['near_zero']:,}near-zero balanced-loss gains (tolerance1e-6). AP labels have {diag['labels']['ap_gain']['near_zero']:,}near-zero candidates among {diag['labels']['ap_gain']['candidates']:,}defined candidates. The top1%of positive candidates account for {diag['labels']['balanced_loss_gain']['top1percent_positive_gain_mass_fraction']:.1%}of positive balanced-loss gain mass and {diag['labels']['ap_gain']['top1percent_positive_gain_mass_fraction']:.1%}of positive AP-gain mass. These tails and state-dependent scale make near-zero regression predictions plausible, not a demonstrated sole failure mechanism. No automatic forecaster retraining was undertaken; changing it would invalidate the cached teacher labels and deserves a separate phase.

## 8–9. Conventional comparisons and statistical reliability

The strongest conventional strategy at20%was selected on validation as **{selected['strongest_conventional']}**, before fresh test inference. Its hybrid comparison is in the paired table. All maps and deteriorations are included. Global pixelAP is primary, exact for float16-rounded scores; float32 macroAP omits only no-positive cases where AP is undefined. Negative-only cases remain in globalAP, costs, loss and confusion metrics. The bootstrap uses500paired original-map samples, with all3visibility scenarios together; event-level independence cannot be claimed. Primary hybrid-vs-linear at20%is fixed; secondary tests and subgroups are exploratory, without multiplicity correction.

`results/subgroups.csv` contains sample counts and hybrid-minus-linear macroAP across low/high missingness, fire size, obstruction pattern, no visible fire, disconnected current-fire components (4-connectivity), substantial growth and oracle opportunity. Fire-size32/growth16thresholds are fixed from the existing protocol; high/low opportunity threshold is fixed from acquisition-validation labels. Subgroup differences are not evidence of universal superiority. Successful and unsuccessful correction cases are shown, with an illustration-only minimum16current/growth-pixel filter where feasible; all small fires remain evaluated.

![Successful correction](results/figures/hybrid_success.png)

![Unsuccessful correction](results/figures/hybrid_failure.png)

## Computational cost

{md(cost,['strategy','parameters','historical_or_phase2_training_seconds','new_phase2_training','acquisition_only_mean_ms','acquisition_only_p95_ms','end_to_end_mean_ms','samples'])}

Timing includes each strategy's actual required engineered-feature construction, shared initial forecast and updated forecast; the full pipeline is measured directly, not inferred by counting calls. Twelvevalidation maps, randomized method order, one discarded warm-up and two measured repetitions provide24samples/method. No real observation-collection latency is modeled. Memory is sampled process RSS, not a causal per-model allocation; runtime metadata records exact measurements. Shared forecaster/old checkpoints require no Phase2 fitting. Hybrid adds engineered-feature work to CNN work; parameter count alone does not predict latency. All runs use CPU/fourTorch threads; no GPU speedup is measured or claimed.

The benchmark process RSS peak was {memory:.1f}MiB, including loaded comparison models and data. Training process-tree memory and overall invocation duration are recorded by the independent pipeline in `results/runtime.json` and appended below after completion.

## 10–12. Resources, presentation claims and limitations

Additional data or GPU time are hypotheses, not measured improvements. The nested downstream curves, validation histories and second full-data seed are the relevant evidence. GPU hardware would plausibly accelerate convolution, but it cannot be assumed to resolve label observability, per-map/globalAP mismatch, teacher noise, overfitting or multi-region interaction errors. More independent incident-diverse data are preferable to more masks of the same maps.

Presentation claim: **we tested whether linear utility and spatial neural corrections complement one another, using grouped OOF anchors, controlled objectives, untouched maps and measured downstream forecasts/compute.** Present the primary interval and all controls, not only the best example or regression loss. {preferred} The linear model remains a strong benchmark; no positive outcome is forced.

Supported outcome interpretation: {outcome_a} {outcome_b} Outcome C (data-limited neural scaling) is at most a hypothesis from three nested validation points and must be assessed using the matched-linear gaps; greater future-data or GPU gains are not demonstrated. Any superiority statement remains limited to the reported comparator/budget/metric, not all methods or scenarios.

Disclose the199-map-scale holdout, lack of incident/geographic independence verification, reuse of previously inspected validation data, one seed per learning-curve subset, two full-data seeds only for the chosen hybrid, unequal achieved early-stopping epochs, synthetic visibility and simulated exact-pixel surveys, single-region teacher labels versus multi-block deployment, AP target/global-metric mismatch, float16histogram ties, and the oracle's privileged/non-optimal nature. “Regret” is the signed AP difference from a retrospective single-region ranking, not regret to an optimal joint acquisition policy. AUBC is trapezoidal over0/5/10/20/30%and divided by0.3; it is not full0–100%area. Budget-equivalence claims require curve support and do not imply real survey-time savings.

## Deliverables and preservation

Code/checkpoints/splits/logs are confined to `firescout_phase2`. The prior final/pilot files are inventoried and verified unchanged, excluding interpreter caches. `results/verification.json` checks preservation, untouched IDs, selection timestamp, equal costs and exact zero-correction initialization. `results/learning_curves.csv`, `test_aubc.csv`, `per_scenario_metrics.csv`, `subgroups.csv`, confidence intervals and raw efficiency samples preserve underlying numerical evidence. Representative priority/correction/selection/forecast arrays are saved as NPZ for later dashboard integration. The existing dashboard was intentionally not rebuilt or changed during Phase2.

Exact execution/resume instructions are in `README.md`; `STATUS.md` and `current_job.json` record recoverable progress. No third-party pretrained model was downloaded. U-Net/CNN/Ridge/Huber/pairwise ranking/active acquisition are established methods; the contribution is this original hybrid implementation and its controlled wildfire-observation study.
'''
    (ROOT/'PHASE2_REPORT.md').write_text(text,encoding='utf8')

def main():
    if (ROOT/'results/analysis_complete.json').exists():return
    status('statistics and reporting');intervals=statistics();eff=benchmark();metrics=pd.read_csv(ROOT/'results/test_metrics.csv')
    oracle={float(r.budget):float(r.global_ap) for _,r in metrics[metrics.method=='oracle'].iterrows()}
    metrics['signed_ap_regret_vs_retrospective_oracle']=[oracle.get(float(r.budget),np.nan)-r.global_ap for _,r in metrics.iterrows()];metrics.to_csv(ROOT/'results/test_metrics.csv',index=False)
    learning=plots_and_cases(metrics,eff);verify();report(metrics,eff,intervals,learning);save(ROOT/'results/analysis_complete.json',dict(complete=True,primary=intervals['comparisons'][0],fresh_test_maps=len(read(ROOT/'data/splits.json')['test'])));print('Phase2 actual results/report/figures/verification complete',flush=True)
if __name__=='__main__':main()

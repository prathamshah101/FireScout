"""Necessary scenario-conditioned inference, cached-metric reuse, grouped statistics."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *

def recover():
    if (ROOT/'results/recovery.json').exists():return
    save(ROOT/'results/checkpoint_fingerprints_before.json',fingerprint());complete=read(P2/'results/complete.json');verification=read(P2/'results/verification.json');metrics=pd.read_csv(P2/'results/test_metrics.csv')
    expected=dict(none=.226178,random=.242363,proximity=.256640,linear=.263072,uncertainty=.263734,spatial=.264399,hybrid_rank=.260639,full=.287072,oracle=.304372);actual={}
    for name,value in expected.items():
        row=metrics[(metrics.method==name)&((metrics.budget==.2) if name not in ['none','full'] else True)].iloc[0];actual[name]=float(row.global_ap);assert abs(actual[name]-value)<1e-6,(name,actual[name])
    for source in [FINAL/'dashboard/app.py',FINAL/'engine.py']:
        destination=ROOT/'backups'/source.name;destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():destination.write_bytes(source.read_bytes())
    rows=cached_rows();primary=rows[rows.budget==.2];assert primary['index'].nunique()==199
    save(ROOT/'results/recovery.json',dict(phase2_complete=complete,previous_verification=verification,verified_global_ap=actual,original_maps=199,scenarios=597,unfinished_previous_work='Computational and report stages were complete; no training/evaluation restart required. Final user-facing review was interrupted.',new_inference_justification='Existing per-map score histograms combine3visibility variants. They cannot recover global AP inside scenario-specific visibility/size intersections. Reconstruct only5principal methods at20%, cache predictions; reuse all other budgets and supplementary metrics.'))

def reconstruct():
    if (ROOT/'results/reconstruction.json').exists():return
    start=time.perf_counter();stage('scenario-specific probabilities');models={n:q.load_model(n) for n in ['linear','spatial']};fore=f.load_forecaster();raw=cached_rows();raw=raw[raw.budget==.2].set_index(['index','scenario','method']);catalog=[];max_ap_error=0
    directory=ROOT/'cache';directory.mkdir(exist_ok=True);ids=read(P2/'data/splits.json')['test']
    for number,index in enumerate(ids):
        deadline();path=directory/f'{index:05d}.npz';old=np.load(P2/'data/scenarios/test'/f'{index:05d}.npz');current=old['current'];target=old['target'];hidden=old['hidden'];eligible=old['eligible'];x=old['x'];prob=old['prob'];features=old['features'];valid=old['valid'];frame=old['frame']
        if not path.exists():
            learned={n:q.scores(n,frame,features,loaded=models[n]) for n in models};matrices=[];selections=[];priorities=[]
            for j in range(3):
                s=ev.scenario(index,j,'test');state=dict(valid=valid,features=features)
                for name in METHODS:
                    order,values=ev.ranking(name,learned[name][j] if name in learned else None,state,j,s['seed']);selected=p.reveal_mask(eligible[j],order,.2,s['seed']+11);changed=x[j].copy();changed[13,selected]=current[selected]>0;changed[14,selected]=1;matrices.append(changed);selections.append(selected);priorities.append(np.where(valid[j],values,np.nan))
            updated=f.predict(fore,np.stack(matrices)).reshape(3,len(METHODS),64,64)
            temp=path.with_suffix('.tmp')
            with temp.open('wb') as stream:np.savez_compressed(stream,probability=updated,selected=np.stack(selections).reshape(3,len(METHODS),64,64),priority=np.stack(priorities).reshape(3,len(METHODS),64))
            temp.replace(path)
        data=np.load(path)
        for j in range(3):
            n=int((current>0).sum());v=int(((current>0)&~hidden[j]).sum());s=ev.scenario(index,j,'test');cat=dict(case_id=f'{index:04d}_{j}',index=index,scenario=j,split='test',pattern=s['kind'],seed=s['seed'],hidden_fraction=s['fraction'],geographical_missingness=float(hidden[j].mean()),original_fire_count=n,visible_fire_count=v,hidden_fire_count=n-v,initial_fire_visibility=v/n if n else None,visibility=visibility(n,v),fire_size=size(n),recoverable_missing_pixels=int(eligible[j].sum()),initial_ap=p.ap(target,prob[j]),budget=.2)
            catalog.append(cat)
            for k,name in enumerate(METHODS):
                saved=raw.loc[(index,j,name)];actual=p.ap(target,data['probability'][j,k]);error=abs(actual-saved.ap) if actual is not None else 0;max_ap_error=max(max_ap_error,error);selected=data['selected'][j,k]
                assert int(selected.sum())==int(saved.cost_pixels);assert int((selected&(current>0)).sum())==int(saved.recovered_fire_pixels);assert not (selected&~eligible[j]).any()
        data.close();old.close()
        if (number+1)%40==0:stage('scenario-specific probabilities',completed_maps=number+1,total_maps=len(ids),elapsed_seconds=time.perf_counter()-start)
    pd.DataFrame(catalog).to_csv(ROOT/'results/scenario_catalog.csv',index=False);save(ROOT/'results/scenario_catalog.json',catalog)
    save(ROOT/'results/reconstruction.json',dict(seconds=time.perf_counter()-start,maps=len(ids),scenarios=len(catalog),max_float32_per_scenario_ap_difference_from_saved=max_ap_error,policy='Same weights, normalization, masks, priorities, budget and labels. Different inference batching may change floating-point ties; original saved macro metrics retained; new float16 pooled subgroup metrics are explicitly reconstructed. No old labels or other budgets regenerated.'))

def statistics():
    if (ROOT/'results/statistics.json').exists():return
    stage('visibility/size statistics');catalog=pd.read_csv(ROOT/'results/scenario_catalog.csv');saved=cached_rows();rows=saved[saved.budget==.2].copy();meta=catalog.set_index(['index','scenario']);rows=rows.join(meta[['visibility','fire_size','original_fire_count','visible_fire_count','hidden_fire_count','initial_fire_visibility','geographical_missingness']],on=['index','scenario']);rows['recovered_fire_count']=rows.recovered_fire_pixels;rows['hidden_fire_recovery_rate']=rows.recovered_fire_count/rows.hidden_fire_count.replace(0,np.nan);rows.to_csv(ROOT/'results/individual_scenarios.csv',index=False)
    histograms=[]
    for cat in catalog.itertuples():
        with np.load(P2/'data/scenarios/test'/f'{cat.index:05d}.npz') as old, np.load(ROOT/'cache'/f'{cat.index:05d}.npz') as new:
            y=old['target'];prob=[old['prob'][cat.scenario]]+list(new['probability'][cat.scenario]);histograms.append(np.stack([hist(y,z) for z in prob]))
    hh=np.stack(histograms);names=['none']+METHODS;np.save(ROOT/'cache/scenario_histograms.npy',hh)
    table=[];contrasts=[];rng=np.random.default_rng(51222026)
    groups=[('overall','All',np.ones(len(catalog),bool))]+[('visibility',v,(catalog.visibility==v).values) for v in VIS]+[('size',v,(catalog.fire_size==v).values) for v in SIZE]+[('joint',sz+' | '+v,((catalog.fire_size==sz)&(catalog.visibility==v)).values) for sz in SIZE for v in VIS]
    for dimension,label,mask in groups:
        deadline();ix=np.flatnonzero(mask)
        if not len(ix):continue
        cm=catalog.iloc[ix];maps=np.array(sorted(cm['index'].unique()));n=len(maps);map_lookup={i:k for k,i in enumerate(maps)};lookup=np.array([map_lookup[i] for i in cm['index']]);weights=np.stack([np.bincount(a,minlength=n) for a in rng.integers(0,n,size=(REPS,n))]).astype(np.float32) if n>=5 else None
        boot={};point={};support=hh[ix].sum(axis=(0,1,2))>0
        for k,name in enumerate(names):
            h=hh[ix,k][:,:,support];pos=h[:,0].sum(0);neg=h[:,1].sum(0);point[name]=float(ap_hist(pos,neg))
            if weights is not None:
                by_map=np.zeros((n,2,int(support.sum())),np.float32);np.add.at(by_map,lookup,h);boot[name]=ap_hist(weights@by_map[:,0],weights@by_map[:,1])
        keys=list(zip(cm['index'],cm.scenario));initial=saved[saved.method=='none'].set_index(['index','scenario']).loc[keys];initial_conf=np.array([json.loads(v) for v in initial.confusion]).sum(0).tolist();initial_iou=p.ratios(initial_conf)['iou']
        for name in METHODS:
            d=rows[rows.method==name].set_index(['index','scenario']).loc[keys];delta=d.ap_gain.to_numpy(float);defined=np.isfinite(delta);conf=np.array([json.loads(v) for v in d.confusion]).sum(0).tolist();growth=np.array([json.loads(v) for v in d.new_confusion]).sum(0).tolist();ci=np.nanquantile(boot[name]-boot['none'],[.025,.975]) if name in boot else [np.nan,np.nan];macro=[np.nan,np.nan];recovery_ci=[np.nan,np.nan]
            if weights is not None:
                numerator=np.bincount(lookup,weights=np.nan_to_num(delta),minlength=n);denominator=np.bincount(lookup,weights=defined.astype(float),minlength=n);means=np.divide(weights@numerator,weights@denominator,out=np.full(REPS,np.nan),where=(weights@denominator)>0);macro=np.nanquantile(means,[.025,.975])
                discovered=np.bincount(lookup,weights=d.recovered_fire_count,minlength=n);hidden=np.bincount(lookup,weights=d.hidden_fire_count,minlength=n);rates=np.divide(weights@discovered,weights@hidden,out=np.full(REPS,np.nan),where=(weights@hidden)>0)
                if np.isfinite(rates).any():recovery_ci=np.nanquantile(rates,[.025,.975])
            row=dict(dimension=dimension,group=label,method=name,scenarios=len(ix),original_maps=n,ap_defined_scenarios=int(defined.sum()),sparse=n<10 or len(ix)<20,fire_count_min=int(cm.original_fire_count.min()),fire_count_q25=float(cm.original_fire_count.quantile(.25)),fire_count_median=float(cm.original_fire_count.median()),fire_count_q75=float(cm.original_fire_count.quantile(.75)),fire_count_max=int(cm.original_fire_count.max()),mean_geographical_missingness=float(cm.geographical_missingness.mean()),initial_global_ap=point['none'],updated_global_ap=point[name],global_ap_gain_pp=100*(point[name]-point['none']),relative_global_ap_gain=(point[name]-point['none'])/point['none'] if point['none'] else None,global_gain_ci_low_pp=100*ci[0],global_gain_ci_high_pp=100*ci[1],mean_individual_ap_gain_pp=float(np.nanmean(delta)*100) if defined.any() else None,median_individual_ap_gain_pp=float(np.nanmedian(delta)*100) if defined.any() else None,macro_gain_ci_low_pp=100*macro[0],macro_gain_ci_high_pp=100*macro[1],iou_gain=(p.ratios(conf)['iou']-initial_iou) if initial_iou is not None else None,new_fire_recall=p.ratios(growth)['recall'],mean_recovered_fire_count=float(d.recovered_fire_count.mean()),hidden_fire_recovery_rate=float(d.recovered_fire_count.sum()/d.hidden_fire_count.sum()) if d.hidden_fire_count.sum()>0 else None,recovery_ci_low=recovery_ci[0],recovery_ci_high=recovery_ci[1],probability_any_fire_recovered=float((d.recovered_fire_count>0).mean()),improved_count=int((delta>TOL).sum()),deteriorated_count=int((delta< -TOL).sum()),unchanged_count=int((abs(delta)<=TOL).sum()),improved_percent=float(100*(delta>TOL).sum()/defined.sum()) if defined.any() else None,deteriorated_percent=float(100*(delta< -TOL).sum()/defined.sum()) if defined.any() else None,unchanged_percent=float(100*(abs(delta)<=TOL).sum()/defined.sum()) if defined.any() else None)
            table.append(row)
        for other in ['none','random','uncertainty','linear']:
            ci=np.nanquantile(boot['spatial']-boot[other],[.025,.975]) if 'spatial' in boot else [np.nan,np.nan];contrasts.append(dict(dimension=dimension,group=label,comparator=other,scenarios=len(ix),original_maps=n,sparse=n<10 or len(ix)<20,spatial_ap_difference_pp=100*(point['spatial']-point[other]),ci_low_pp=100*ci[0],ci_high_pp=100*ci[1]))
    table=pd.DataFrame(table);table.to_csv(ROOT/'results/subgroup_metrics.csv',index=False);pd.DataFrame(contrasts).to_csv(ROOT/'results/paired_contrasts.csv',index=False)
    for dimension,name in [('visibility','visibility_metrics'),('size','fire_size_metrics'),('joint','joint_metrics'),('overall','aggregate_metrics')]:table[table.dimension==dimension].to_csv(ROOT/'results'/f'{name}.csv',index=False)
    rows[rows.visibility=='0%'].to_csv(ROOT/'results/completely_hidden_scenarios.csv',index=False)
    save(ROOT/'results/statistics.json',dict(complete=True,bootstrap_replicates=REPS,unit='Original map with all matching variants clustered',unchanged_ap_tolerance=TOL,probability_precision='Pooled AP exact for reconstructed float16 probabilities; saved float32 per-scenario AP retained.',sparse_definition='Fewer than10original maps or20scenarios; no heatmap interpolation. CIs omitted with<5maps. All subgroup analyses retrospective/exploratory, without multiplicity correction.',global_vs_previous={n:float(table[(table.dimension=='overall')&(table.method==n)].updated_global_ap.iloc[0]-read(ROOT/'results/recovery.json')['verified_global_ap'][n]) for n in METHODS}))

if __name__=='__main__':recover();reconstruct();statistics()

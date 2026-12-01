"""Matched downstream forecasts with reusable scenario/output caches and fresh final test."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from phase2 import *
from scipy.stats import spearmanr
from scipy.ndimage import label
import importlib.util
spec=importlib.util.spec_from_file_location('firescout_phase1_statistics',f.PILOT/'evaluate.py');oldstats=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldstats)
import pandas as pd

CONVENTIONAL=['random','proximity','risk','uncertainty','combined'];MODELS=['linear','spatial','mlp','spatial_rank','hybrid_reg','hybrid_rank']

def scenario(index,j,split):
    # Same final protocol and masks; test IDs alone are new.
    s=p.scenario(index,j,split);s['seed']+=50000000;return s

def scene(index,split,model):
    directory=ROOT/'data/scenarios'/split;directory.mkdir(parents=True,exist_ok=True);path=directory/f'{index:05d}.npz'
    if path.exists():return dict(np.load(path))
    data=f.FinalData('eval' if split=='validation' else 'test');current=np.asarray(data.current[index]);target=np.asarray(data.target[index]);items=[]
    for j in range(3):
        s=scenario(index,j,'eval' if split=='validation' else 'test');h=p.obstruction(s['kind'],s['fraction'],s['seed']);eligible=h&(current>=0);x=data.input([index],h[None]);prob=f.predict(model,x)[0];feat,ids=p.candidate_features(x[0,:11],x[0,13],x[0,14]>0,prob,eligible,np.asarray(data.env[index,1])) if eligible.any() else (np.empty((0,39),np.float32),np.array([],int))
        features=np.zeros((64,39),np.float32);features[ids]=feat;valid=np.zeros(64,bool);valid[ids]=True;ap=np.full(64,np.nan,np.float32);utility=np.full(64,np.nan,np.float32)
        if split=='test' and len(ids):
            # Necessary new counterfactuals only for previously untouched maps; cached once.
            changed=np.repeat(x,len(ids),axis=0)
            for k,b in enumerate(ids):
                yy,xx=divmod(int(b),8);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));known=current[sl]>=0;changed[k,13][sl]=np.where(known,current[sl]>0,0);changed[k,14][sl]=known
            q=f.predict(model,changed);utility[ids]=p.balanced_loss(target,prob)-p.balanced_loss(target,q);base=p.ap(target,prob)
            if base is not None:ap[ids]=[p.ap(target,value)-base for value in q]
        items.append(dict(x=x[0],prob=prob,features=features,valid=valid,hidden=h,eligible=eligible,frame=f.spatial_input(x[0],prob,eligible).astype(np.float16),ap_delta=ap,utility=utility))
    result={key:np.stack([v[key] for v in items]) for key in items[0]};result.update(current=current,target=target,full=f.predict(model,data.input([index],np.zeros((1,64,64),bool)))[0])
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as handle:np.savez_compressed(handle,**result)
    temp.replace(path);return result

def ranking(method,score,state,j,seed):
    valid=state['valid'][j];ids=np.flatnonzero(valid);features=state['features'][j];slot=p.FEATURE_NAMES.index
    if method=='random':values=np.random.default_rng(seed).random(64)
    elif method=='proximity':values=-features[:,slot('distance_min')] if features[ids[0],slot('global_fire')]>0 else features[:,slot('risk')]
    elif method=='risk':values=features[:,slot('risk')]
    elif method=='uncertainty':values=features[:,slot('entropy')]
    elif method=='combined':
        a=features[:,slot('risk')];b=features[:,slot('entropy')];norm=lambda z:(z-z[ids].min())/max(float(np.ptp(z[ids])),1e-8);values=.5*norm(a)+.5*norm(b)
    elif method=='oracle':values=np.where(np.isfinite(state['ap_delta'][j]),state['ap_delta'][j],state['utility'][j])
    else:values=score
    return ids[np.argsort(-values[ids],kind='stable')],values

def phase(indices,split,models,oracles=False):
    directory=ROOT/'results/evaluation'/split;directory.mkdir(parents=True,exist_ok=True);model=f.load_forecaster();loaded={name:load_model(name) for name in models};methods=CONVENTIONAL+models+(['oracle'] if oracles else []);start=time.perf_counter();new=0
    for index in indices:
        deadline();path=directory/f'{index:05d}.json';npz=path.with_suffix('.npz');cached=read(path) if path.exists() and npz.exists() else dict(rows=[],groups=[])
        done={r['method'] for r in cached['rows']};needed=[name for name in methods if name not in done]
        if not needed:continue
        state=scene(index,split,model);hists={}
        if cached['groups']:
            old=np.load(npz);stored=list(old['groups']) if 'groups' in old else cached['groups'];positive=old['positive'];negative=old['negative'];hists={key:[positive[stored.index(key)],negative[stored.index(key)]] for key in cached['groups']}
            old.close()
        outputs={name:scores(name,state['frame'],state['features'],loaded=loaded[name]) for name in models if name in needed};y=state['target'];current=state['current'];threshold=read(FINAL/'results/calibration.json')['threshold']
        for j in range(3):
            s=scenario(index,j,'eval' if split=='validation' else 'test');matrix=[];meta=[];eligible=state['eligible'][j];initial=state['prob'][j];initial_ap=p.ap(y,initial);initial_loss=float(p.balanced_loss(y,initial));prior=linear_score(state['features'][j],np.load(FINAL/'checkpoints/linear_utility.npz'));ids=np.flatnonzero(state['valid'][j]);linear_order=ids[np.argsort(-prior[ids],kind='stable')]
            if len(ids):
                for name in needed:
                    order,values=ranking(name,outputs[name][j] if name in outputs else None,state,j,s['seed']);valid=state['valid'][j]&np.isfinite(state['ap_delta'][j]);corr=None
                    if valid.sum()>2 and np.ptp(state['ap_delta'][j,valid])>1e-8 and np.ptp(values[valid])>1e-8:corr=float(spearmanr(values[valid],state['ap_delta'][j,valid]).statistic)
                    for budget in BUDGETS:
                        selected=p.reveal_mask(eligible,order,budget,s['seed']+11);linear_selected=p.reveal_mask(eligible,linear_order,budget,s['seed']+11);x=state['x'][j].copy();x[13,selected]=current[selected]>0;x[14,selected]=1;matrix.append(x);union=(selected|linear_selected).sum()
                        meta.append(dict(method=name,budget=budget,cost_pixels=int(selected.sum()),map_cost_fraction=float(selected.mean()),recovered_fire_pixels=int((selected&(current>0)).sum()),selection_jaccard_linear=float((selected&linear_selected).sum()/max(union,1)),candidate_spearman=corr))
            else:
                for name in needed:
                    for budget in BUDGETS:matrix.append(state['x'][j]);meta.append(dict(method=name,budget=budget,cost_pixels=0,map_cost_fraction=0.,recovered_fire_pixels=0,selection_jaccard_linear=1.,candidate_spearman=None))
            # Identical recovered observations must produce identical outputs for every
            # method; avoid duplicate forwards and batch-size-dependent numerical ties.
            unique=[];lookup={};inverse=[]
            for x in matrix:
                signature=x[13:15].tobytes()
                if signature not in lookup:lookup[signature]=len(unique);unique.append(x)
                inverse.append(lookup[signature])
            q=f.predict(model,np.stack(unique))[inverse] if unique else []
            predictions=[(v,prob) for v,prob in zip(meta,q)]
            if 'none' not in done:predictions += [(dict(method='none',budget=0.,cost_pixels=0,map_cost_fraction=0.,recovered_fire_pixels=0,selection_jaccard_linear=None,candidate_spearman=None),initial),(dict(method='full',budget=1.,cost_pixels=int(eligible.sum()),map_cost_fraction=float(eligible.mean()),recovered_fire_pixels=int((eligible&(current>0)).sum()),selection_jaccard_linear=None,candidate_spearman=None),state['full'])]
            for metadata,prob in predictions:
                key=f'{metadata["method"]}@{metadata["budget"]:.2f}';hists.setdefault(key,[np.zeros(15361,np.uint16),np.zeros(15361,np.uint16)]);valid_y=y>=0;bits=prob[valid_y].clip(0,1).astype(np.float16).view(np.uint16);positive=y[valid_y]>0
                for side,subset in enumerate([positive,~positive]):hists[key][side]+=np.bincount(bits[subset],minlength=15361).astype(np.uint16)
                row=oldstats.metric(y,prob,current,state['hidden'][j],threshold);op=state['ap_delta'][j];opportunity=float(np.nanmax(op)) if np.isfinite(op).any() else None
                row.update(metadata,index=int(index),scenario=j,kind=s['kind'],hidden_fraction=s['fraction'],initial_ap=initial_ap,ap_gain=row['ap']-initial_ap if initial_ap is not None else None,realized_loss_gain=initial_loss-row['loss'],missing_recoverable=int(eligible.sum()),current_fire_pixels=int((current>0).sum()),growth_pixels=int(((y>0)&(current==0)).sum()),visible_fire_pixels=int(((current>0)&~state['hidden'][j]).sum()),fire_components=int(label(current>0)[1]),oracle_single_region_opportunity=opportunity);cached['rows'].append(row)
        keys=sorted(hists);temporary=npz.with_suffix('.tmp')
        with temporary.open('wb') as handle:np.savez_compressed(handle,positive=np.stack([hists[k][0] for k in keys]),negative=np.stack([hists[k][1] for k in keys]),groups=np.asarray(keys))
        temporary.replace(npz);cached['groups']=keys;save(path,cached);new+=1
        if new%16==0:status('downstream evaluation',split=split,new_maps=new,total_maps=len(indices),seconds_per_new_map=(time.perf_counter()-start)/new);print(split,new,'maps',round(time.perf_counter()-start,1),'seconds',flush=True)
    return aggregate(directory)

def aggregate(directory):
    rows=[];hist={};files=sorted(directory.glob('*.json'))
    for path in files:
        obj=read(path);rows.extend(obj['rows']);h=np.load(path.with_suffix('.npz'));positive=h['positive'];negative=h['negative'];h.close()
        for i,key in enumerate(obj['groups']):
            hist.setdefault(key,[np.zeros(15361,np.int64),np.zeros(15361,np.int64)])
            hist[key][0]+=positive[i];hist[key][1]+=negative[i]
    output=[];frame=pd.DataFrame(rows);base=oldstats.histogram_ap(*hist['none@0.00'])
    for key,pair in hist.items():
        name,budget=key.split('@');budget=float(budget);d=frame[(frame.method==name)&(frame.budget==budget)];conf=np.array(d.confusion.tolist()).sum(0).tolist();growth=np.array(d.new_confusion.tolist()).sum(0).tolist()
        output.append(dict(method=name,budget=budget,global_ap=oldstats.histogram_ap(*pair),ap_gain=oldstats.histogram_ap(*pair)-base,mean_defined_map_ap=float(d.ap.mean()) if d.ap.notna().any() else None,mean_defined_map_ap_gain=float(d.ap_gain.mean()) if d.ap_gain.notna().any() else None,mean_realized_loss_gain=float(d.realized_loss_gain.mean()),mean_cost_pixels=float(d.cost_pixels.mean()),mean_map_cost_fraction=float(d.map_cost_fraction.mean()),mean_recovered_fire_pixels=float(d.recovered_fire_pixels.mean()),mean_selection_jaccard_linear=float(d.selection_jaccard_linear.mean()) if d.selection_jaccard_linear.notna().any() else None,mean_candidate_spearman=float(d.candidate_spearman.mean()) if d.candidate_spearman.notna().any() else None,**p.ratios(conf),new_fire_recall=p.ratios(growth)['recall'],maps=len(files),scenarios=len(d),ap_defined_scenarios=int(d.ap.notna().sum()),ranking_defined_scenarios=int(d.candidate_spearman.notna().sum())))
    summary=dict(rows=output,original_maps=len(files),probability_policy='Global AP exact for float16-rounded scores; macro AP float32; negative-only maps retained in global metrics. Maps cluster all3variants.')
    pd.DataFrame(output).to_csv(ROOT/'results'/f'{directory.name}_metrics.csv',index=False);save(ROOT/'results'/f'{directory.name}_aggregate.json',summary)
    return summary

def aubc(rows,name):
    values=sorted([(r['budget'],r['global_ap']) for r in rows if r['method']==name and r['budget'] in BUDGETS]);base=next(r['global_ap'] for r in rows if r['method']=='none');x=[0]+[v[0] for v in values];y=[base]+[v[1] for v in values]
    return float(np.trapz(y,x)/.3)

def main(mode):
    split=read(ROOT/'data/splits.json')
    if mode=='select':
        summary=phase(split['validation'],'validation',MODELS);choice=max(['hybrid_reg','hybrid_rank'],key=lambda n:aubc(summary['rows'],n));save(ROOT/'results/hybrid_choice.json',dict(name=choice,objective='regression' if choice=='hybrid_reg' else 'ranking',criterion='Largest validation global-AP area under0/5/10/20/30%budget curve, divided by0.3; fixed64original maps.',scores={n:aubc(summary['rows'],n) for n in MODELS}))
    elif mode=='validation':
        choice=read(ROOT/'results/hybrid_choice.json')['name'];extras=['linear_025','linear_050',choice+'_025',choice+'_050',choice+'_seed2'];summary=phase(split['validation'],'validation',MODELS+extras);at20={r['method']:r['global_ap'] for r in summary['rows'] if r['budget']==.2};strong=max(CONVENTIONAL,key=at20.get);v=arrays('eval');op=np.nanmax(v['ap_delta'],axis=1);threshold=float(np.nanmedian(op))
        save(ROOT/'results/selection.json',dict(primary_model=choice,primary_budget=.2,primary_comparator='linear',strongest_conventional=strong,primary_seed=20261130,replication_seed=20261201,models=MODELS+[choice+'_seed2'],learning_curve_models=extras[:4]+[choice,'linear'],validation_aubc={n:aubc(summary['rows'],n) for n in MODELS+extras},oracle_opportunity_threshold=threshold,selected_before_fresh_test=True,policy='Fixed primary20%budget. Best hybrid objective selected by validation AUBC before subset/seed experiments; no fresh-test choice. All six controls retained.'))
    elif mode=='test':
        selected=read(ROOT/'results/selection.json');summary=phase(split['test'],'test',selected['models'],True);save(ROOT/'results/test_summary.json',summary)

if __name__=='__main__':main(sys.argv[1])

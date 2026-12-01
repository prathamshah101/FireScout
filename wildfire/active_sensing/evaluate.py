"""Matched-cost acquisition, validation-frozen selection and map-cluster confidence intervals."""
from common import *
from acquisition import load_utility
import csv
BUDGETS=[.05,.1,.2];BINS=15361

def histogram_ap(pos,neg):
    tp=np.cumsum(pos[::-1],dtype=np.float64);fp=np.cumsum(neg[::-1],dtype=np.float64)
    return float(np.sum(np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)*pos[::-1])/pos.sum()) if pos.sum() else None

def metric(y,p,current,hidden,threshold):
    valid=y>=0;growth=valid&(current==0)
    return dict(ap=ap(y,p),loss=float(balanced_loss(y,p)),confusion=confusion(y,p,valid,threshold),
        new_confusion=confusion(y,p,growth,threshold),obscured_confusion=confusion(y,p,valid&hidden,threshold),visible_confusion=confusion(y,p,valid&~hidden,threshold),
        brier_sum=float(np.sum((p[valid]-(y[valid]>0))**2)),valid_pixels=int(valid.sum()))

def rankings(c,utility,linear,combined_weight=.5):
    f=c['features'];risk=f[:,FEATURE_NAMES.index('risk')];entropy=f[:,FEATURE_NAMES.index('entropy')]
    def norm(a):return (a-a.min())/max(float(np.ptp(a)),1e-8)
    proximity=-f[:,FEATURE_NAMES.index('distance_min')] if f[0,FEATURE_NAMES.index('global_fire')]>0 else risk
    scores=dict(proximity=proximity,risk=risk,uncertainty=entropy,combined=(1-combined_weight)*norm(risk)+combined_weight*norm(entropy),
        learned=utility(f),linear=linear(f),oracle_loss=c['utility'],oracle_ap=np.where(np.isfinite(c['delta_ap']),c['delta_ap'],c['utility']))
    if hasattr(utility,'secondary'):scores['learned_seed2']=utility.secondary(f)
    orders={k:c['blocks'][np.argsort(-v,kind='stable')] for k,v in scores.items()}
    for seed in range(3):orders['random'+str(seed)]=np.random.default_rng(c['scenario']['seed']+seed*5009).permutation(c['blocks'])
    return orders

def model_functions():
    utility=load_utility();c=np.load(HERE/'linear_utility.npz')
    if (HERE/'utility_seed2_best.pt').exists():utility.secondary=load_utility('utility_seed2')
    def linear(f):return ((f-c['mean'])/c['std'])@c['coef']+c['intercept']
    return utility,linear

def phase(split,indices,phase_name,combined_weight=.5):
    root=HERE/'evaluation'/phase_name;root.mkdir(parents=True,exist_ok=True)
    data=Data(split);model=load_forecaster();utility,linear=model_functions();threshold=read(HERE/'calibration.json')['threshold'];start=time.perf_counter();new=0
    for index in indices:
        dest=root/f'{index:05d}.json'
        if dest.exists() and dest.with_suffix('.npz').exists():continue
        budget();current=np.asarray(data.current[index]);y=np.asarray(data.target[index]);references=predict(model,data.input([index,index],np.stack([np.zeros((64,64),bool),np.ones((64,64),bool)])));full,outage=references
        records=[];hist={};regional=[]
        for j in range(3):
            s=scenario(index,j,split);c=candidates(model,data,index,s);orders=rankings(c,utility,linear,combined_weight)
            distance=c['features'][:,FEATURE_NAMES.index('distance_min')]*91
            categories=np.where(distance<8,'near',np.where(distance>=24,'far','intermediate')).astype('U24')
            if c['features'][0,FEATURE_NAMES.index('global_fire')]==0:categories[:]='no_visible_fire'
            for category in np.unique(categories):
                mask=categories==category;delta=c['delta_ap'][mask];finite=np.isfinite(delta)
                regional.append(dict(index=int(index),scenario=j,region=str(category),candidates=int(mask.sum()),
                    mean_utility=float(c['utility'][mask].mean()),positive_fraction=float((c['utility'][mask]>1e-6).mean()),
                    mean_ap_change=float(delta[finite].mean()) if finite.any() else None,ap_defined=int(finite.sum())))
            if phase_name=='validation' and j==0 and index in indices[:8]:
                path=HERE/'score_precision_check.json';checks=read(path) if path.exists() else []
                exact=ap(y,c['prob']);rounded=ap(y,c['prob'].astype(np.float16).astype(np.float32))
                if not any(r['index']==index for r in checks):
                    checks.append(dict(index=index,float32_ap=exact,float16_ap=rounded,absolute_error=abs(exact-rounded) if exact is not None else None));save(path,checks)
            matrices=[];metadata=[]
            for name,order in orders.items():
                for fraction in BUDGETS:
                    chosen=reveal_mask(c['recoverable'],order,fraction,s['seed']+11)
                    x=c['x'][0].copy();x[11,chosen]=(current[chosen]>0);x[12,chosen]=1
                    matrices.append(x);metadata.append((name,fraction,int(chosen.sum())))
            updated=predict(model,np.stack(matrices))
            predictions=[('none',0,0,c['prob']),('full',1,int(c['recoverable'].sum()),full),('outage',0,0,outage)]+[(name,fraction,cost,p) for (name,fraction,cost),p in zip(metadata,updated)]
            if phase_name=='test' and read(HERE/'selection.json').get('include_sequential',False):
                fraction=read(HERE/'selection.json')['primary_budget'];goal=int(round(c['recoverable'].sum()*fraction));selected=np.zeros((64,64),bool);x=c['x'][0].copy();p=c['prob'].copy()
                while selected.sum()<goal:
                    eligible=c['recoverable']&~selected
                    features,blocks=candidate_features(x[:11],x[11],x[12]>0,p,eligible,np.asarray(data.env[index,1]));order=blocks[np.argsort(-utility(features))]
                    block=int(order[0]);yy,xx=divmod(block,8);take=min(goal-int(selected.sum()),int(eligible[yy*8:yy*8+8,xx*8:xx*8+8].sum()))
                    revealed=reveal_mask(eligible,order,take/eligible.sum(),s['seed']+11);selected|=revealed;x[11,revealed]=current[revealed]>0;x[12,revealed]=1;p=predict(model,x[None])[0]
                predictions.append(('learned_sequential',fraction,int(selected.sum()),p))
            for name,fraction,cost,p in predictions:
                key=f'{name}@{fraction:.2f}';hist.setdefault(key,[np.zeros(BINS,np.uint16),np.zeros(BINS,np.uint16)])
                valid=y>=0;bits=np.clip(p[valid],0,1).astype(np.float16).view(np.uint16);positive=y[valid]>0
                hist[key][0]+=np.bincount(bits[positive],minlength=BINS).astype(np.uint16);hist[key][1]+=np.bincount(bits[~positive],minlength=BINS).astype(np.uint16)
                row=metric(y,p,current,c['hidden'],threshold)
                row.update(index=int(index),scenario=j,kind=s['kind'],hidden_fraction=s['fraction'],known_fire_hidden_fraction=float(((current>0)&c['hidden']).sum()/max((current>0).sum(),1)),
                    current_fire_pixels=int((current>0).sum()),growth_pixels=int(((y>0)&(current==0)).sum()),visible_fire_pixels=int(((current>0)&~c['hidden']).sum()),
                    method=name,budget=fraction,cost_pixels=cost,missing_recoverable=int(c['recoverable'].sum()),map_cost_fraction=cost/4096)
                records.append(row)
        keys=sorted(hist);temp=dest.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,positive=np.stack([hist[k][0] for k in keys]),negative=np.stack([hist[k][1] for k in keys]))
        temp.replace(dest.with_suffix('.npz'));save(dest,dict(index=index,rows=records,groups=keys,regional_candidate_diagnostics=regional));new+=1
        if new%25==0:print('Acquisition evaluation',phase_name,new,'new maps',round(time.perf_counter()-start,1),'seconds',flush=True)
    summary=aggregate_phase(root)
    save(HERE/(phase_name+'_summary.json'),summary)
    print('Evaluation completed',phase_name,summary['maps'],'maps',flush=True);return summary

def aggregate_phase(root):
    all_rows=[];hist={};maps=0
    for path in sorted(root.glob('*.json')):
        if not path.with_suffix('.npz').exists():continue
        record=read(path);maps+=1;all_rows.extend(record['rows']);h=np.load(path.with_suffix('.npz'))
        for i,key in enumerate(record['groups']):
            if key not in hist:hist[key]=[np.zeros(BINS,np.int64),np.zeros(BINS,np.int64)]
            hist[key][0]+=h['positive'][i];hist[key][1]+=h['negative'][i]
    summary={}
    initial={(r['index'],r['scenario']):r for r in all_rows if r['method']=='none'}
    for key,(positive,negative) in hist.items():
        name,frac=key.split('@');fraction=float(frac);rows=[r for r in all_rows if r['method']==name and r['budget']==fraction]
        base=[initial[(r['index'],r['scenario'])] for r in rows]
        differences=[r['ap']-b['ap'] for r,b in zip(rows,base) if r['ap'] is not None]
        counts=lambda k:np.sum([r[k] for r in rows],axis=0).tolist()
        summary[key]=dict(method=name,budget=fraction,pixel_ap_float16=histogram_ap(positive,negative),
            mean_map_ap=float(np.mean([r['ap'] for r in rows if r['ap'] is not None])) if differences else None,
            mean_map_ap_improvement=float(np.mean(differences)) if differences else None,
            ap_defined_scenarios=len(differences),scenarios=len(rows),loss=float(np.mean([r['loss'] for r in rows])),
            fraction_ap_improves=float(np.mean(np.array(differences)>1e-8)) if differences else None,
            fraction_ap_worsens=float(np.mean(np.array(differences)< -1e-8)) if differences else None,
            mean_cost_pixels=float(np.mean([r['cost_pixels'] for r in rows])),mean_map_cost_fraction=float(np.mean([r['map_cost_fraction'] for r in rows])),
            **ratios(counts('confusion')),new_fire=ratios(counts('new_confusion')),obscured=ratios(counts('obscured_confusion')),visible=ratios(counts('visible_confusion')),
            brier=float(sum(r['brier_sum'] for r in rows)/sum(r['valid_pixels'] for r in rows)))
    base=summary['none@0.00']['pixel_ap_float16']
    for v in summary.values():
        v['pixel_ap_improvement']=v['pixel_ap_float16']-base
        v['pixel_ap_relative_improvement']=v['pixel_ap_improvement']/base if base else None
        v['ap_gain_per_map_fraction']=v['pixel_ap_improvement']/v['mean_map_cost_fraction'] if v['mean_map_cost_fraction'] else None
    save(root/'all_rows.json',all_rows) if False else None
    return dict(maps=maps,groups=summary,metric_policy='Global pixel AP is exact for float16-rounded probability scores, accumulated with score histograms. Per-map AP uses float32; undefined no-positive map AP omitted only from macro AP and its CI. Negative-only maps remain in global AP, loss, costs and confusion metrics. All3scenarios per original map retained in resampling.')

def select():
    if (HERE/'selection.json').exists():return read(HERE/'selection.json')
    summary=read(HERE/'validation_summary.json')['groups']
    candidates=[]
    for b in BUDGETS:
        strong=max(['proximity','risk','uncertainty','combined'],key=lambda name:summary[f'{name}@{b:.2f}']['pixel_ap_float16'])
        advantage=summary[f'learned@{b:.2f}']['pixel_ap_float16']-summary[f'{strong}@{b:.2f}']['pixel_ap_float16']
        candidates.append((advantage,b,strong))
    advantage,primary,strongest=max(candidates)
    combination=max([('risk',0.),('combined',.5),('uncertainty',1.)],key=lambda z:summary[f'{z[0]}@{primary:.2f}']['pixel_ap_float16'])
    # Validation summary's combined=.5; extrema already evaluated as risk/uncertainty.
    if strongest=='combined':strongest='combined'
    result=dict(primary_budget=primary,strongest_heuristic=strongest,combined_weight=combination[1],
        include_sequential=advantage>0,
        primary_comparison='Global pixel AP: learned vs validation-selected strongest conventional heuristic at validation-selected budget; paired bootstrap clusters original maps, retaining all obstruction variants. Secondary macro-AP CI also reported.',
        selection_candidates=[dict(advantage=a,budget=b,strongest=h) for a,b,h in candidates],
        note='Frozen before any test predictions. Primary budget selected for validation advantage, not tuned on test. Combined weight uses validation only.')
    save(HERE/'selection.json',result);print('Frozen strategy selection',result,flush=True);return result

def confidence_intervals():
    selection=read(HERE/'selection.json');fraction=selection['primary_budget'];strongest=selection['strongest_heuristic'];rows=[]
    for path in (HERE/'evaluation/test').glob('*.json'):rows.extend(read(path)['rows'])
    pairs={};strata={}
    for row in rows:
        if row['budget']!=fraction or row['method'] not in ['learned',strongest,'random0','random1','random2','oracle_ap','linear']:continue
        pairs.setdefault((row['index'],row['scenario']),{})[row['method']]=row
    by_map={};comparisons={}
    for (index,scenario_id),values in pairs.items():
        if 'learned' not in values or values['learned']['ap'] is None:continue
        for name in [strongest,'random0','random1','random2','oracle_ap','linear']:
            if name not in values:continue
            delta=values['learned']['ap']-values[name]['ap'];comparisons.setdefault(name,{}).setdefault(index,[]).append(delta)
        learned=values['learned'];base=values[strongest]
        for group in ['small_fire' if learned['current_fire_pixels']<32 else 'large_fire',
                      'limited_growth' if learned['growth_pixels']<16 else 'substantial_growth',
                      'no_visible_fire' if learned['visible_fire_pixels']==0 else 'visible_fire',
                      learned['kind'],f"missing_{learned['hidden_fraction']}"]:
            strata.setdefault(group,[]).append(learned['ap']-base['ap'])
    rng=np.random.default_rng(5122);out={}
    for name,maps in comparisons.items():
        delta=np.array([np.mean(v) for v in maps.values()]);bootstrap=np.mean(delta[rng.integers(0,len(delta),size=(2000,len(delta)))],axis=1)
        out[name]=dict(mean_map_ap_difference=float(delta.mean()),paired_map_bootstrap_95ci=np.quantile(bootstrap,[.025,.975]).tolist(),original_maps=len(delta),bootstrap_replicates=2000)
    # Primary global pixel-AP CI: resample whole maps, carrying all3visibility variants.
    files=sorted((HERE/'evaluation/test').glob('*.json'));n=len(files);matrices={k:[[],[]] for k in ['learned',strongest]}
    for path in files:
        metadata=read(path);h=np.load(path.with_suffix('.npz'))
        for name in matrices:
            i=metadata['groups'].index(f'{name}@{fraction:.2f}')
            matrices[name][0].append(h['positive'][i].astype(np.float32));matrices[name][1].append(h['negative'][i].astype(np.float32))
    sampled=rng.integers(0,n,size=(500,n));weights=np.stack([np.bincount(ids,minlength=n) for ids in sampled]).astype(np.float32)
    boot={}
    for name,(pos,neg) in matrices.items():
        positive=weights@np.stack(pos);negative=weights@np.stack(neg)
        boot[name]=np.array([histogram_ap(p,q) for p,q in zip(positive,negative)])
    diff=boot['learned']-boot[strongest];point=read(HERE/'test_summary.json')['groups']
    global_ci=dict(pixel_ap_difference=point[f'learned@{fraction:.2f}']['pixel_ap_float16']-point[f'{strongest}@{fraction:.2f}']['pixel_ap_float16'],
        paired_map_bootstrap_95ci=np.quantile(diff,[.025,.975]).tolist(),original_maps=n,replicates=500,negative_only_maps_included=True)
    save(HERE/'confidence_intervals.json',dict(primary_budget=fraction,strongest=strongest,primary_global_pixel_ap=global_ci,comparisons=out,
        strata={k:dict(scenarios=len(v),mean_map_ap_advantage=float(np.mean(v))) for k,v in strata.items()},
        limitations='Clusters are original dataset maps, not verified independent incidents. All observation variants of each map remain together. AP-undefined negative-only maps excluded from macro-AP CI, retained in global pixel metrics.'))

def export():
    summary=read(HERE/'test_summary.json');rows=[]
    for key,v in summary['groups'].items():
        row={k:val for k,val in v.items() if not isinstance(val,dict)}
        row.update(new_fire_iou=v['new_fire']['iou'],new_fire_precision=v['new_fire']['precision'],new_fire_recall=v['new_fire']['recall'],obscured_iou=v['obscured']['iou'],visible_iou=v['visible']['iou']);rows.append(row)
    with (HERE/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def front_stress():
    if (HERE/'front_stress.json').exists():return
    data=Data('test');model=load_forecaster();utility=load_utility();fraction=read(HERE/'selection.json')['primary_budget'];rows=[]
    for index in read(HERE/'splits.json')['test'][:24]:
        budget();current=np.asarray(data.current[index]);y=np.asarray(data.target[index]);full=predict(model,data.input([index],np.zeros((1,64,64),bool)))[0]
        for hidden_fraction in [.25,.5,.75]:
            seed=7182+index*71+int(hidden_fraction*100);h=obstruction('front',hidden_fraction,seed,current);recoverable=h&(current>=0);x=data.input([index],h[None]);p=predict(model,x)[0]
            f,blocks=candidate_features(x[0,:11],x[0,11],x[0,12]>0,p,recoverable,np.asarray(data.env[index,1]));order=blocks[np.argsort(-utility(f))]
            selected=reveal_mask(recoverable,order,fraction,seed+11);x[0,11,selected]=current[selected]>0;x[0,12,selected]=1;q=predict(model,x)[0]
            a=ap(y,p);b=ap(y,q);rows.append(dict(index=index,hidden_fraction=hidden_fraction,initial_ap=a,updated_ap=b,full_ap=ap(y,full),
                ap_gain=b-a if a is not None else None,balanced_loss_gain=float(balanced_loss(y,p)-balanced_loss(y,q)),revealed_pixels=int(selected.sum()),
                originally_active_fire_hidden_fraction=float(((current>0)&h).sum()/max((current>0).sum(),1)),front_fallback_to_independent_cloud=not bool((current>0).any())))
    valid=[r['ap_gain'] for r in rows if r['ap_gain'] is not None]
    save(HERE/'front_stress.json',dict(original_maps=24,scenarios=len(rows),mean_defined_map_ap_gain=float(np.mean(valid)),rows=rows,
        warning='Separate fire-targeted stress test. Mask shape depends on original hidden fire boundaries and can leak spatial clues. Not used for training, selection or primary test results. No physical cloud truth claimed.'))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['validation','test','stress']);args=parser.parse_args();manifest=read(HERE/'splits.json')
    if args.stage=='validation':phase('eval',manifest['strategy_validation'],'validation');select()
    elif args.stage=='test':
        config=read(HERE/'selection.json');phase('test',manifest['test'],'test',config['combined_weight']);confidence_intervals();export()
    else:front_stress()

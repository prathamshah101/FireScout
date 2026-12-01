"""Validation-frozen comparisons on fresh original maps, reusing audited pilot statistics."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from final_core import *
from generate_labels import scenario
import evaluate as stats
from acquisition import load_utility as pilot_utility
stats.HERE=ROOT/'results'  # only the imported statistics module; pilot source/data remain untouched.

def rankers():
    spatial=load_spatial();pooled=p.UtilityNet();ck=torch.load(ROOT/'checkpoints/pooled_best.pt',weights_only=False);pooled.load_state_dict(ck['model']);pooled.eval();linear=np.load(ROOT/'checkpoints/linear_utility.npz');pilot=pilot_utility()
    def pooled_score(features):
        with torch.inference_mode():return pooled(torch.from_numpy((features-ck['mean'])/ck['std'])).numpy()
    def linear_score(features):return ((features-linear['mean'])/linear['std'])@linear['coef']+linear['intercept']
    def spatial_score(frame):
        with torch.inference_mode():return spatial(torch.from_numpy(frame.astype(np.float16).astype(np.float32))[None])[0].numpy().ravel()
    return dict(spatial=spatial_score,pooled=pooled_score,linear=linear_score,pilot=pilot)

def candidate_state(model,data,index,j,split):
    s=scenario(index,j,split);current=np.asarray(data.current[index]);y=np.asarray(data.target[index]);h=p.obstruction(s['kind'],s['fraction'],s['seed']);eligible=h&(current>=0);x=data.input([index],h[None]);prob=predict(model,x)[0]
    feature,ids=p.candidate_features(x[0,:11],x[0,13],x[0,14]>0,prob,eligible,np.asarray(data.env[index,1])) if eligible.any() else (np.empty((0,len(p.FEATURE_NAMES)),np.float32),np.array([],int))
    changed=np.repeat(x,len(ids),axis=0)
    for k,block in enumerate(ids):
        yy,xx=divmod(int(block),8);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));known=current[sl]>=0;changed[k,13][sl]=np.where(known,current[sl]>0,0);changed[k,14][sl]=known
    after=predict(model,changed) if len(ids) else np.empty((0,64,64),np.float32)
    loss=p.balanced_loss(y,prob)-p.balanced_loss(y,after) if len(ids) else np.empty(0)
    before=p.ap(y,prob);ap_gain=np.array([p.ap(y,q)-before for q in after]) if before is not None else np.full(len(ids),np.nan)
    return dict(scenario=s,current=current,target=y,hidden=h,eligible=eligible,x=x,prob=prob,features=feature,blocks=ids,loss_gain=loss,ap_gain=ap_gain)

def orders(state,r,old_data,index,combined_weight=.5):
    f=state['features'];ids=state['blocks'];slot=p.FEATURE_NAMES.index
    if not len(ids):return {k:[] for k in ['random0','random1','random2','proximity','risk','uncertainty','combined','linear','pilot_neural','pooled','learned','oracle_loss','oracle_ap']}
    risk=f[:,slot('risk')];entropy=f[:,slot('entropy')];norm=lambda x:(x-x.min())/max(float(np.ptp(x)),1e-8)
    old_features,_=p.candidate_features(old_data.environmental([index])[0],state['x'][0,13],state['x'][0,14]>0,state['prob'],state['eligible'],np.asarray(old_data.env[index,1]))
    frame=spatial_input(state['x'][0],state['prob'],state['eligible']);spatial=r['spatial'](frame)[ids]
    scores=dict(proximity=-f[:,slot('distance_min')] if f[0,slot('global_fire')]>0 else risk,risk=risk,uncertainty=entropy,
        combined=(1-combined_weight)*norm(risk)+combined_weight*norm(entropy),linear=r['linear'](f),pilot_neural=r['pilot'](old_features),pooled=r['pooled'](f),learned=spatial,
        oracle_loss=state['loss_gain'],oracle_ap=np.where(np.isfinite(state['ap_gain']),state['ap_gain'],state['loss_gain']))
    result={name:ids[np.argsort(-score,kind='stable')] for name,score in scores.items()}
    for seed in range(3):result['random'+str(seed)]=np.random.default_rng(state['scenario']['seed']+seed*5009).permutation(ids)
    return result

def phase(split,indices,name,combined_weight=.5):
    root=ROOT/'results/evaluation'/name;root.mkdir(parents=True,exist_ok=True);data=FinalData(split);old_data=p.Data(split);model=load_forecaster();r=rankers();threshold=read(ROOT/'results/calibration.json')['threshold'];start=time.perf_counter();new=0
    for index in indices:
        path=root/f'{index:05d}.json'
        if path.exists() and path.with_suffix('.npz').exists():continue
        deadline();current=np.asarray(data.current[index]);y=np.asarray(data.target[index]);refs=predict(model,data.input([index,index],np.stack([np.zeros((64,64),bool),np.ones((64,64),bool)])));full,outage=refs
        hist={};rows=[]
        for j in range(3):
            state=candidate_state(model,data,index,j,split);rank=orders(state,r,old_data,index,combined_weight);matrices=[];metadata=[]
            for strategy,order in rank.items():
                for fraction in [.05,.1,.2]:
                    selected=p.reveal_mask(state['eligible'],order,fraction,state['scenario']['seed']+11);x=state['x'][0].copy();x[13,selected]=current[selected]>0;x[14,selected]=1;matrices.append(x);metadata.append((strategy,fraction,int(selected.sum())))
            updated=predict(model,np.stack(matrices));predictions=[('none',0.,0,state['prob']),('full',1.,int(state['eligible'].sum()),full),('outage',0.,0,outage)]+[(n,b,c,q) for (n,b,c),q in zip(metadata,updated)]
            for strategy,fraction,cost,prob in predictions:
                key=f'{strategy}@{fraction:.2f}';hist.setdefault(key,[np.zeros(stats.BINS,np.uint16),np.zeros(stats.BINS,np.uint16)]);valid=y>=0;bits=np.clip(prob[valid],0,1).astype(np.float16).view(np.uint16);positive=y[valid]>0
                hist[key][0]+=np.bincount(bits[positive],minlength=stats.BINS).astype(np.uint16);hist[key][1]+=np.bincount(bits[~positive],minlength=stats.BINS).astype(np.uint16)
                row=stats.metric(y,prob,current,state['hidden'],threshold);row.update(index=int(index),scenario=j,kind=state['scenario']['kind'],hidden_fraction=state['scenario']['fraction'],
                    known_fire_hidden_fraction=float(((current>0)&state['hidden']).sum()/max((current>0).sum(),1)),current_fire_pixels=int((current>0).sum()),growth_pixels=int(((y>0)&(current==0)).sum()),visible_fire_pixels=int(((current>0)&~state['hidden']).sum()),
                    method=strategy,budget=fraction,cost_pixels=cost,missing_recoverable=int(state['eligible'].sum()),map_cost_fraction=cost/4096);rows.append(row)
        keys=sorted(hist);tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,positive=np.stack([hist[k][0] for k in keys]),negative=np.stack([hist[k][1] for k in keys]))
        tmp.replace(path.with_suffix('.npz'));save(path,dict(index=index,rows=rows,groups=keys));new+=1
        if new%25==0:
            print('Final evaluation',name,new,'new maps',round(time.perf_counter()-start,1),'seconds',flush=True);update_status('final evaluation',f'{name}: {len(list(root.glob("*.json")))}/{len(indices)}maps cached',seconds_per_map=(time.perf_counter()-start)/new)
    summary=stats.aggregate_phase(root);save(ROOT/'results'/(name+'_summary.json'),summary);return summary

def select():
    path=ROOT/'results/selection.json'
    if path.exists():return read(path)
    groups=read(ROOT/'results/validation_summary.json')['groups'];choices=[]
    for b in [.05,.1,.2]:
        strong=max(['proximity','risk','uncertainty','combined'],key=lambda n:groups[f'{n}@{b:.2f}']['pixel_ap_float16']);gain=groups[f'learned@{b:.2f}']['pixel_ap_float16']-groups[f'{strong}@{b:.2f}']['pixel_ap_float16'];choices.append((gain,b,strong))
    gain,b,strong=max(choices);combination=max([('risk',0.),('combined',.5),('uncertainty',1.)],key=lambda z:groups[f'{z[0]}@{b:.2f}']['pixel_ap_float16'])
    config=dict(primary_budget=b,strongest_heuristic=strong,combined_weight=combination[1],validation_advantage=gain,primary_comparison='Shared final forecaster; spatial acquisition vs validation-selected strongest conventional strategy; paired original-map global-AP bootstrap',
        selected_before_final_test=True,candidates=[dict(validation_advantage=g,budget=q,strongest=s) for g,q,s in choices],planning='static region rankings; exact recovered-pixel budgets; no test tuning')
    save(path,config);print('Frozen final protocol',config,flush=True);return config

def main():
    if (ROOT/'results/final_summary.json').exists():print('Final evaluation already complete.',flush=True);return
    manifest=read(ROOT/'data/splits.json')
    if not (ROOT/'results/selection.json').exists():phase('eval',manifest['strategy_validation'],'validation');select()
    config=read(ROOT/'results/selection.json');phase('test',manifest['test'],'test',config['combined_weight']);deadline();stats.confidence_intervals();stats.export()
    save(ROOT/'results/final_summary.json',dict(test=read(ROOT/'results/test_summary.json'),confidence_intervals=read(ROOT/'results/confidence_intervals.json'),selection=config,fresh_test_maps=len(manifest['test']),pilot_frozen_transfer='pilot_neural',matched_data_pooled_control='pooled',primary_spatial_model='learned'))
    save(ROOT/'dashboard_bundle.json',dict(ready=True,model='final spatial',test_results_pending=False,forecaster='checkpoints/forecaster_best.pt',acquisition='checkpoints/spatial_best.pt'))
if __name__=='__main__':main()

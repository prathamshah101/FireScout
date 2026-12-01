"""Measured additional acquisition work versus shared forecasting; randomized warm timing order."""
from pathlib import Path
import sys,time,csv,threading,psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from final_core import *
from evaluate_final import rankers
from generate_labels import scenario

def priority(strategy,index,x,prob,eligible,data,old_data,r,seed,combined):
    ids=np.array([b for b in range(64) if eligible[(b//8)*8:(b//8)*8+8,(b%8)*8:(b%8)*8+8].any()],int)
    if not len(ids):return ids
    entropy=-(prob*np.log2(np.clip(prob,1e-8,1))+(1-prob)*np.log2(np.clip(1-prob,1e-8,1)))
    if strategy in ['risk','uncertainty','combined','random0','proximity']:
        risk=[];uncert=[];dist=[];visible=(x[13]>0)&(x[14]>0);distance=distance_transform_edt(~visible) if visible.any() else np.full((64,64),91.)
        for block in ids:
            yy,xx=divmod(int(block),8);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));h=eligible[sl];risk.append(prob[sl][h].mean());uncert.append(entropy[sl][h].mean());dist.append(distance[sl][h].min())
        risk=np.array(risk);uncert=np.array(uncert)
        if strategy=='risk':score=risk
        elif strategy=='uncertainty':score=uncert
        elif strategy=='proximity':score=-np.array(dist) if visible.any() else risk
        elif strategy=='random0':score=np.random.default_rng(seed).random(len(ids))
        else:
            norm=lambda z:(z-z.min())/max(float(np.ptp(z)),1e-8);score=(1-combined)*norm(risk)+combined*norm(uncert)
    elif strategy=='learned':score=r['spatial'](spatial_input(x,prob,eligible))[ids]
    else:
        environment=old_data.environmental([index])[0] if strategy=='pilot_neural' else x[:11]
        features,ids=p.candidate_features(environment,x[13],x[14]>0,prob,eligible,np.asarray(data.env[index,1]));score=r['pilot'](features) if strategy=='pilot_neural' else r[strategy](features)
    return ids[np.argsort(-score,kind='stable')]

def main():
    if (ROOT/'results/efficiency.csv').exists():return
    deadline();start=time.perf_counter();model=load_forecaster();r=rankers();load_seconds=time.perf_counter()-start;data=FinalData('eval');old_data=p.Data('eval');configuration=read(ROOT/'results/selection.json');fraction=configuration['primary_budget'];methods=['random0','proximity','risk','uncertainty','combined','linear','pilot_neural','pooled','learned'];records=[];process=psutil.Process();peak=[0.];stop=threading.Event()
    def monitor():
        while not stop.wait(.02):peak[0]=max(peak[0],process.memory_info().rss/2**20)
    worker=threading.Thread(target=monitor,daemon=True);worker.start();ids=read(ROOT/'data/splits.json')['strategy_validation'][:24];rng=np.random.default_rng(30112026)
    try:
        for rep in range(3):
            for index in ids:
                deadline();s=scenario(index,1,'eval');current=np.asarray(data.current[index]);hidden=p.obstruction(s['kind'],s['fraction'],s['seed']);eligible=hidden&(current>=0)
                for strategy in rng.permutation(methods):
                    begin=time.perf_counter();x=data.input([index],hidden[None]);preprocessing=time.perf_counter()-begin;t=time.perf_counter();prob=predict(model,x)[0];shared=time.perf_counter()-t
                    t=time.perf_counter();order=priority(strategy,index,x[0],prob,eligible,data,old_data,r,s['seed']+99,configuration['combined_weight']);selected=p.reveal_mask(eligible,order,fraction,s['seed']+11);acquisition=time.perf_counter()-t
                    x[0,13,selected]=current[selected]>0;x[0,14,selected]=1;t=time.perf_counter();after=predict(model,x)[0];update=time.perf_counter()-t;total=time.perf_counter()-begin
                    records.append(dict(strategy=str(strategy),repetition=rep,index=index,input_preprocess_seconds=preprocessing,shared_forecast_seconds=shared,acquisition_only_seconds=acquisition,forecast_update_seconds=update,end_to_end_seconds=total,observed_pixels=int(selected.sum())))
    finally:stop.set();worker.join()
    with (ROOT/'results/efficiency_samples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    train=read(ROOT/'results/acquisition_training.json');summary=read(ROOT/'results/test_summary.json')['groups'];base=summary['none@0.00']['pixel_ap_float16'];rows=[]
    paths=dict(linear=ROOT/'checkpoints/linear_utility.npz',pilot_neural=PILOT/'utility_best.pt',pooled=ROOT/'checkpoints/pooled_best.pt',learned=ROOT/'checkpoints/spatial_best.pt')
    params=dict(linear=train['linear']['parameters'],pilot_neural=4673,pooled=train['pooled']['parameters'],learned=train['spatial']['parameters'])
    for method in methods:
        rr=[v for v in records if v['strategy']==method and v['repetition']>0];group=summary[f'{method}@{fraction:.2f}'];additional=train['spatial']['seconds'] if method=='learned' else train['pooled']['seconds'] if method=='pooled' else train['linear']['seconds'] if method=='linear' else 0.
        rows.append(dict(method=method,additional_parameters=params.get(method,0),checkpoint_bytes=paths[method].stat().st_size if method in paths else 0,
            acquisition_training_seconds=additional,historical_pilot_training_seconds=read(PILOT/'utility_training.json')['seconds'] if method=='pilot_neural' else 0.,acquisition_only_mean_ms=float(np.mean([v['acquisition_only_seconds'] for v in rr])*1000),acquisition_only_median_ms=float(np.median([v['acquisition_only_seconds'] for v in rr])*1000),acquisition_only_p95_ms=float(np.quantile([v['acquisition_only_seconds'] for v in rr],.95)*1000),
            shared_forecast_mean_ms=float(np.mean([v['shared_forecast_seconds'] for v in rr])*1000),input_preprocess_mean_ms=float(np.mean([v['input_preprocess_seconds'] for v in rr])*1000),forecast_update_mean_ms=float(np.mean([v['forecast_update_seconds'] for v in rr])*1000),end_to_end_mean_ms=float(np.mean([v['end_to_end_seconds'] for v in rr])*1000),
            test_pixel_ap=group['pixel_ap_float16'],test_ap_improvement=group['pixel_ap_float16']-base,ap_gain_per_recovered_map_percent=(group['pixel_ap_float16']-base)/(100*group['mean_map_cost_fraction']),
            validation_benchmark_cases=len(ids),measured_samples=len(rr),shared_forecaster_parameters=sum(q.numel() for q in model.parameters())))
    with (ROOT/'results/efficiency.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(ROOT/'results/efficiency_metadata.json',dict(total_seconds=time.perf_counter()-start,model_load_seconds=load_seconds,sampled_peak_process_rss_mib=peak[0],
        timing='Actual complete warm data->initial forecast->selection->simulated reveal->updated forecast. Additional acquisition computes its own needed features, not a shared feature cache. Random method order; first repetition discarded; two measured repetitions across24validation maps.',
        no_real_sensing_latency=True,parameter_and_checkpoint_scope='Additional acquisition only; forecaster common to all',teacher_label_generation_seconds=read(ROOT/'results/label_generation.json')['seconds'],model_startup_excluded_from_warm_samples=True))
    print('Actual compute efficiency benchmark complete',flush=True)
if __name__=='__main__':main()

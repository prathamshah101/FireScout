"""Cheap read-only diagnosis, immutable provenance and untouched-map reservation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from phase2 import *
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

def main():
    if (ROOT/'results/diagnostics.json').exists():return
    status('diagnosis');start=time.perf_counter();manifest=read(FINAL/'data/splits.json');pilot=f.PILOT
    preserved={}
    for root,label in [(FINAL,'final'),(pilot,'pilot')]:
        for path in root.rglob('*'):
            if path.is_file() and '__pycache__' not in str(path):
                rel=str(path.relative_to(root));entry=dict(bytes=path.stat().st_size)
                if path.suffix in ['.py','.pt','.md','.csv','.json'] and path.stat().st_size<3_000_000:entry['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                preserved[f'{label}/{rel}']=entry
    save(ROOT/'preservation.json',preserved)
    test_hash=read(pilot/'data/test_sample_audit.json')['full_hashes'];seen=set(read(FINAL/'data/source_manifest.json')['hashes'])|set(read(pilot/'data/eval_sample_audit.json')['full_hashes'])
    forbidden=set(manifest['forbidden_pilot_test_indices'])|set(manifest['test']);seen|={test_hash[i] for i in forbidden};data=f.FinalData('test');fresh=[]
    for i,h in enumerate(test_hash):
        if i in forbidden or h in seen:continue
        if not (data.target[i]>=0).any() or not (data.current[i]>=0).any():continue
        fresh.append(i);seen.add(h)
    rng=np.random.default_rng(20261201);rng.shuffle(fresh)
    assert len(fresh)>=50,'Insufficient untouched maps: stop and design grouped alternative.'
    train_ids=np.array(manifest['acquisition_train']);rng.shuffle(train_ids)
    split=dict(test=fresh,validation=manifest['strategy_validation'][:64],validation_policy='Fixed first64 original strategy-validation maps, selected without inspecting prediction quality; same cohort at every training size.',nested_maps={'025':train_ids[:750].tolist(),'050':train_ids[:1500].tolist(),'100':train_ids.tolist()},forbidden_test=sorted(forbidden),test_policy='Unused official test IDs; exclude all previously inspected POC/pilot/Phase1 test IDs and exact hashes across cached splits. No incident metadata; map independence only.')
    save(ROOT/'data/splits.json',split)
    a=arrays('train');v=arrays('eval');elig=np.asarray(a['eligible']);u=np.asarray(a['utility']);ap=np.asarray(a['ap_delta']);scale=read(FINAL/'results/train_label_summary.json');hybrid,_=targets(a,scale)
    summaries={}
    for name,values in [('balanced_loss_gain',u),('ap_gain',ap)]:
        good=elig&np.isfinite(values);flat=values[good];std=np.nanstd(np.where(good,values,np.nan),axis=1);pos=flat[flat>1e-6];top=max(1,int(len(pos)*.01))
        summaries[name]=dict(candidates=int(len(flat)),positive=int((flat>1e-6).sum()),negative=int((flat< -1e-6).sum()),near_zero=int((abs(flat)<=1e-6).sum()),quantiles=np.quantile(flat,[0,.01,.25,.5,.75,.99,1]).tolist(),within_state_std_quantiles=np.nanquantile(std,[.1,.5,.9]).tolist(),top1percent_positive_gain_mass_fraction=float(np.sort(pos)[-top:].sum()/pos.sum()))
    # Linear interpretability is association, not causal environmental importance.
    norm=np.load(FINAL/'checkpoints/linear_utility.npz');coeff=sorted(zip(p.FEATURE_NAMES,norm['coef']),key=lambda z:abs(z[1]),reverse=True)
    val_ids=np.arange(len(v['eligible']));feature=np.array(v['features']);cube=np.array(v['input'],np.float32);truth=np.array(v['ap_delta']);mask=np.array(v['eligible']);prediction={}
    for name in ['linear','spatial','mlp']:
        pieces=[];load=load_model(name)
        for offset in range(0,len(cube),16):pieces.append(scores(name,cube[offset:offset+16],feature[offset:offset+16],loaded=load))
        score=np.concatenate(pieces);deviation=np.std(np.where(mask,score,np.nan),axis=1) if False else np.nanstd(np.where(mask,score,np.nan),axis=1);corr=[];selected=[]
        for j in range(len(score)):
            good=mask[j]&np.isfinite(truth[j])
            if good.sum()>2 and np.ptp(truth[j,good])>1e-8 and np.ptp(score[j,good])>1e-8:corr.append(float(spearmanr(score[j,good],truth[j,good]).statistic))
            k=np.argmax(np.where(mask[j],score[j],-1e30));selected.append(truth[j,k])
        prediction[name]=dict(mean_candidate_spearman=float(np.mean(corr)),defined_states=len(corr),within_state_prediction_std_quantiles=np.nanquantile(deviation,[.1,.5,.9]).tolist(),mean_selected_ap_delta=float(np.nanmean(selected)))
    rows=[]
    for label,linear,spatial in [
        ('Visible-fire distance','Candidate mean and minimum EDT','Pixel EDT plus CNN pooling'),('Local visible-fire density','Explicit candidate mean','Pixel fire/validity; must learn pooling'),('Forecast probability','Candidate mean/max/std on recoverable pixels','Pixel probability; must learn statistics'),('Entropy','Candidate mean/std on recoverable pixels','Pixel entropy'),('Wind direction/speed','Environmental mean/std, mean sin/cos, centroid alignment','Raw normalized fields + valid sin/cos; no explicit alignment'),('Vegetation/terrain','Candidate NDVI/elevation mean and std','Pixel NDVI/elevation'),('Missingness','Candidate validity and recoverability fractions; global missingness','Pixel masks and global CNN context'),('Nearby fire geometry','EDT + global fire centroid/wind alignment','Spatial convolutions with37pixel local receptive field and global mean'),('Candidate environmental statistics','22explicit means/stds','Must learn or approximate statistics'),('Coordinates','Candidate centers','Pixel coordinate channels')]:rows.append(dict(feature=label,linear=linear,original_spatial=spatial,hybrid='Both representations'))
    pd.DataFrame(rows).to_csv(ROOT/'results/feature_comparison.csv',index=False)
    history=read(FINAL/'results/spatial_history.json');best=max(history,key=lambda x:x['validation_selected_ap_delta']);metrics=pd.read_csv(FINAL/'results/metrics.csv');at20=metrics[metrics.budget==.2].set_index('method');baseline=at20.loc['linear','pixel_ap_float16'];oracle=at20.loc['oracle_ap','pixel_ap_float16'];initial=float(metrics[metrics.method=='none'].pixel_ap_float16.iloc[0])
    save(ROOT/'results/diagnostics.json',dict(verified_counts={k:len(manifest[k]) for k in ['forecaster_train','acquisition_train','test']},phase1_ap20={k:float(at20.loc[k,'pixel_ap_float16']) for k in ['linear','learned','pooled','proximity','uncertainty','oracle_ap']},untouched_maps=len(fresh),labels=summaries,validation_predictions=prediction,linear_standardized_coefficients=[dict(feature=k,coefficient=float(v)) for k,v in coeff],training_curve=dict(epochs=len(history),best_epoch=best['epoch'],best_validation_selected_ap_delta=best['validation_selected_ap_delta'],last_validation_selected_ap_delta=history[-1]['validation_selected_ap_delta'],first_loss=history[0]['train_loss'],last_loss=history[-1]['train_loss']),oracle_opportunity=dict(linear_ap=baseline,oracle_ap=oracle,oracle_minus_linear=float(oracle-baseline),linear_gain_over_initial=float(baseline-initial),fraction_oracle_gain_realized=float((baseline-initial)/(oracle-initial)),warning='Single-region retrospective ranking, not joint optimum; comparison uses previously inspected Phase1 test as diagnostic only.'),seconds=time.perf_counter()-start))
    print('Diagnosis complete; untouched official test maps:',len(fresh),flush=True)
if __name__=='__main__':main()

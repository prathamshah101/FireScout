"""Expanded original-map audit and protected final splits; no model sees fresh test outcomes."""
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from final_core import *
import zarr

def main():
    if (ROOT/'data/splits.json').exists():print('Final data/splits already prepared.',flush=True);return
    start=time.perf_counter();update_status('data preparation','Auditing expanded physical chunks and assigning original-map roles')
    source=ROOT/'data/train_expanded.zarr';g=zarr.open_group(str(source),mode='r');variables=p.ENV+['PrevFireMask','FireMask'];n=9365
    for key in variables:
        assert all((source/key/f'{t}.{j}.{k}').is_file() for t in range(5) for j in range(4) for k in range(4)),key
    progress_path=ROOT/'data/preparation_progress.json';progress=read(progress_path) if progress_path.exists() else {'complete_variables':[]}
    env_path=ROOT/'data/train_env.npy';env=np.lib.format.open_memmap(env_path,mode='r+' if env_path.exists() else 'w+',dtype=np.float32,shape=(n,11,64,64))
    for c,key in enumerate(p.ENV):
        if key not in progress['complete_variables']:
            env[:,c]=np.asarray(g[key][:n],np.float32);env.flush();progress['complete_variables'].append(key);save(progress_path,progress)
    for source_key,name in [('PrevFireMask','current'),('FireMask','target')]:
        target=ROOT/'data'/('train_'+name+'.npy')
        if not target.exists():
            raw=np.asarray(g[source_key][:n]);raw=np.where(np.isfinite(raw),raw,-1).astype(np.int8);assert set(np.unique(raw))<={-1,0,1};np.save(target,raw)
    cur=np.load(ROOT/'data/train_current.npy',mmap_mode='r');y=np.load(ROOT/'data/train_target.npy',mmap_mode='r')
    hashes=[];unique=[];seen=set();invalid=0
    for i in range(n):
        digest=hashlib.sha256(env[i].tobytes()+cur[i].tobytes()+y[i].tobytes()).hexdigest();hashes.append(digest)
        if not (y[i]>=0).any() or not (cur[i]>=0).any():invalid+=1;continue
        if digest not in seen:unique.append(i);seen.add(digest)
    old=read(PILOT/'splits.json');rng=np.random.default_rng(20261130);original_fore=[i for i in old['forecaster_train'] if i in unique]
    new_fore=[i for i in unique if i>=1873];rng.shuffle(new_fore);fore=original_fore+new_fore[:6000-len(original_fore)]
    remaining=[i for i in unique if i not in set(fore)];rng.shuffle(remaining);acq=remaining[:min(3000,len(remaining))]
    assert len(fore)>=5000 and len(acq)>=1000 and not set(fore)&set(acq)
    assert not set(acq)&set(old['forecaster_train']) and set(old['forecaster_train'])<=set(fore)
    eval_hash=read(PILOT/'data/eval_sample_audit.json')['full_hashes'];test_hash=read(PILOT/'data/test_sample_audit.json')['full_hashes'];seen=set(hashes);validation=[]
    for i,h in enumerate(eval_hash):
        if h not in seen:validation.append(i);seen.add(h)
    rng.shuffle(validation);previous_test=set(range(256))|set(old['test']);previous_hashes={test_hash[i] for i in previous_test};test=[]
    for i,h in enumerate(test_hash):
        if i not in previous_test and h not in seen and h not in previous_hashes:test.append(i);seen.add(h)
    rng.shuffle(test);test=test[:600];assert len(test)>=500
    splits=dict(forecaster_train=fore,acquisition_train=acq,forecast_validation=validation[:768],acquisition_validation=validation[768:968],strategy_validation=validation[968:1168],test=test,
        development_demo=old['test'],unused_training=[i for i in unique if i not in set(fore)|set(acq)],physical_original_maps=n,
        forbidden_pilot_test_indices=sorted(previous_test),policy='Official train/eval/test roles retained. Acquisition supervision maps disjoint from all forecaster fitting, including warm-start pilot fitting. Final test excludes all previously inspected pilot/POC IDs and exact copies.')
    assert len(validation)>=1168 and not set(test)&previous_test
    # Remove maps with no evaluable target/current labels by a fixed eligibility rule,
    # before opening any predictions. Preserve role allocation rather than backfilling.
    exclusions={}
    for role,split_name in [('forecast_validation','eval'),('acquisition_validation','eval'),('strategy_validation','eval'),('test','test')]:
        role_current=np.load(PILOT/'data'/f'{split_name}_current.npy',mmap_mode='r')
        role_target=np.load(PILOT/'data'/f'{split_name}_target.npy',mmap_mode='r')
        bad=[i for i in splits[role] if not (role_target[i]>=0).any() or not (role_current[i]>=0).any()]
        exclusions[role]=bad;splits[role]=[i for i in splits[role] if i not in bad]
    save(ROOT/'data/label_eligibility_check.json',dict(excluded=exclusions,rule='At least one known current and next-day label; negative-only maps retained.'))
    mean=[];std=[];low=[];high=[];rng=np.random.default_rng(5122)
    for c,key in enumerate(p.ENV):
        a=np.array(env[fore,c]);a[~np.isfinite(a)]=np.nan
        if c in [3,4]:a[a==0]=np.nan
        if c==1:a[(a<0)|(a>360)]=np.nan
        sample=a.ravel()[rng.integers(a.size,size=min(1000000,a.size))];bounds=np.nanquantile(sample,[.001,.999]) if c!=1 else [0,360]
        a=np.clip(a,*bounds);mu=float(np.nanmean(a));sd=float(max(np.nanstd(a),1e-5));assert np.isfinite(mu+sd)
        mean.append(mu);std.append(sd);low.append(float(bounds[0]));high.append(float(bounds[1]))
    save(ROOT/'data/normalization.json',dict(mean=mean,std=std,low=low,high=high,fit_maps=len(fore),fit_only='forecaster_train',robust_quantiles=[.001,.999],wind_invalid_as_missing=True,temperature_zero_as_missing=True,derived_wind='sin/cos for valid0..360degrees; invalid components0'))
    save(ROOT/'data/source_manifest.json',dict(original_indices=list(range(n)),hashes=hashes,url=read(ROOT/'data/remote_zip_manifest.json')['url'],chunk_ids=list(range(5)),coordinates='array indices only; incident/geographical/date metadata unavailable',download=read(ROOT/'data/download_complete.json')))
    save(ROOT/'data/splits.json',splits)
    counts={k:len(v) for k,v in splits.items() if isinstance(v,list)}
    save(ROOT/'data/audit.json',dict(physical_maps=n,unique_eligible_maps=len(unique),invalid_maps=invalid,duplicate_maps=n-len(unique)-invalid,counts=counts,
        wind_out_of_range_fraction=float(((env[:,1]<0)|(env[:,1]>360)).mean()),unknown_current=int((cur<0).sum()),unknown_target=int((y<0).sum()),
        maps_with_current_fire=int(((cur>0).sum((1,2))>0).sum()),maps_with_new_fire=int((((y>0)&(cur==0)).sum((1,2))>0).sum()),seconds=time.perf_counter()-start))
    update_status('data ready','Expanded physical data audited; fresh final test is reserved and unopened for model selection',counts=counts)
    print('FINAL ORIGINAL-MAP COUNTS',counts,flush=True)
if __name__=='__main__':main()

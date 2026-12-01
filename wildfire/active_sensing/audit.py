"""Audit physical Zarr coverage before reading; persist only genuinely present maps."""
from common import *
import zarr,math,zipfile

def open_group(split):
    if split=='train':return zarr.open_group(str(WILD/'samples/train_subset.zarr'),mode='r'),None
    store=zarr.ZipStore(str(WILD/f'samples/{split}.zarr.zip'),mode='r')
    return zarr.open_group(store,path=split+'.zarr',mode='r'),store

def coverage(g,split):
    keys=ENV+['PrevFireMask','FireMask'];covered=np.ones(g['FireMask'].shape[0],bool);details={}
    prefix='' if split=='train' else split+'.zarr/'
    for key in keys:
        a=g[key];chunk=a.chunks;available=[]
        for t in range(math.ceil(a.shape[0]/chunk[0])):
            present=all(prefix+f'{key}/{t}.{j}.{k}' in g.store for j in range(math.ceil(64/chunk[1])) for k in range(math.ceil(64/chunk[2])))
            if present:available.extend(range(t*chunk[0],min((t+1)*chunk[0],a.shape[0])))
        mask=np.zeros(len(covered),bool);mask[available]=True;covered&=mask
        details[key]=dict(declared_shape=list(a.shape),chunks=list(a.chunks),physically_complete_rows=len(available))
    coords={}
    for key in ['time','x','y']:
        a=g[key];initialized=a.nchunks_initialized
        coords[key]=dict(dtype=str(a.dtype),shape=list(a.shape),initialized_chunks=initialized,attrs=dict(a.attrs))
        if initialized:
            coords[key]['first_values']=[str(v) for v in a[:5]]
    return np.flatnonzero(covered),details,coords

def main():
    if (HERE/'audit.json').exists():print('Verified data audit/cache already exists.',flush=True);return
    start=time.perf_counter();(HERE/'data').mkdir(exist_ok=True);report={};hashes={};eligible={}
    for split in ['train','eval','test']:
        g,store=open_group(split);ids,physical,coords=coverage(g,split)
        assert len(ids)>0
        # Current stores are physically complete contiguous prefixes; never read beyond coverage.
        assert np.array_equal(ids,np.arange(len(ids)))
        count=len(ids);env=np.lib.format.open_memmap(HERE/'data'/(split+'_env.npy'),mode='w+',dtype=np.float32,shape=(count,11,64,64))
        for c,key in enumerate(ENV):env[:,c]=np.asarray(g[key][:count],np.float32)
        cur=np.asarray(g['PrevFireMask'][:count]);target=np.asarray(g['FireMask'][:count])
        cur=np.where(np.isfinite(cur),cur,-1).astype(np.int8);target=np.where(np.isfinite(target),target,-1).astype(np.int8)
        assert set(np.unique(cur))<={-1,0,1} and set(np.unique(target))<={-1,0,1}
        np.save(HERE/'data'/(split+'_current.npy'),cur);np.save(HERE/'data'/(split+'_target.npy'),target)
        fire=(cur>0).sum((1,2));growth=((target>0)&(cur==0)).sum((1,2));tomorrow=(target>0).sum((1,2))
        missing={key:int((~np.isfinite(env[:,c])).sum()) for c,key in enumerate(ENV)}
        for c in [3,4]:missing[ENV[c]+'_zero_temperature_fill']=int((env[:,c]==0).sum())
        valid=(target>=0).any((1,2))&(cur>=0).any((1,2))
        # Hash complete environmental+fire samples; fire-mask-only matches can be genuine repeated quiet scenes.
        full=[];pairs=[]
        for i in range(count):
            full.append(hashlib.sha256(env[i].tobytes()+cur[i].tobytes()+target[i].tobytes()).hexdigest())
            pairs.append(hashlib.sha256(cur[i].tobytes()+target[i].tobytes()).hexdigest())
        hashes[split]=full;eligible[split]=np.flatnonzero(valid).tolist()
        report[split]=dict(declared_samples=g['FireMask'].shape[0],physically_complete_samples=count,eligible_samples=int(valid.sum()),physical=physical,coordinates=coords,
            unknown_current_pixels=int((cur<0).sum()),unknown_target_pixels=int((target<0).sum()),environment_missing=missing,
            maps_with_current_fire=int((fire>0).sum()),maps_with_next_fire=int((tomorrow>0).sum()),maps_with_new_fire=int((growth>0).sum()),
            current_fire_quantiles=np.quantile(fire,[0,.25,.5,.75,.9,.99,1]).tolist(),growth_quantiles=np.quantile(growth,[0,.25,.5,.75,.9,.99,1]).tolist(),
            exact_duplicate_full_maps=count-len(set(full)),repeated_fire_mask_pairs=count-len(set(pairs)))
        save(HERE/'data'/(split+'_sample_audit.json'),dict(original_indices=ids.tolist(),full_hashes=full,current_fire=fire.tolist(),new_fire=growth.tolist(),next_fire=tomorrow.tolist()))
        del env,cur,target
        if store:store.close()
        print('Audited',split,count,'physically available maps',flush=True)
    # Drop exact within-training duplicates, then any exact cross-split duplicates from held-out pools.
    seen=set();train_ids=[]
    for i in eligible['train']:
        if hashes['train'][i] not in seen:train_ids.append(i);seen.add(hashes['train'][i])
    eval_ids=[]
    for i in eligible['eval']:
        if hashes['eval'][i] not in seen:eval_ids.append(i);seen.add(hashes['eval'][i])
    test_ids=[]
    for i in eligible['test']:
        if i>=256 and hashes['test'][i] not in seen:test_ids.append(i);seen.add(hashes['test'][i])
    rng=np.random.default_rng(5122);rng.shuffle(train_ids);rng.shuffle(eval_ids);rng.shuffle(test_ids)
    forecaster_ids=train_ids[:1500];acquisition_ids=train_ids[1500:]
    assert len(forecaster_ids)>=1400 and len(acquisition_ids)>=250
    manifest=dict(forecaster_train=forecaster_ids,acquisition_train=acquisition_ids,forecast_validation=eval_ids[:768],
        acquisition_validation=eval_ids[768:864],strategy_validation=eval_ids[864:960],test=test_ids[:600],
        previous_test_diagnostics=list(range(256)),feature_names=ENV,
        notes='Official partitions preserved. Forecaster/acquisition fitting maps disjoint. Three validation roles are disjoint. First256previously evaluated test maps excluded. Exact full-map duplicates removed. No reliable incident identity verified.')
    save(HERE/'splits.json',manifest)
    raw=np.load(HERE/'data/train_env.npy',mmap_mode='r');mean=[];std=[]
    for c in range(11):
        a=np.array(raw[forecaster_ids,c]);a=np.where((a==0) if c in [3,4] else ~np.isfinite(a),np.nan,a)
        mean.append(float(np.nanmean(a)));std.append(float(max(np.nanstd(a),1e-5)))
    save(HERE/'normalization.json',dict(mean=mean,std=std,fit_only_on='1500forecaster fitting maps; held-out acquisition maps excluded',temperature_zero_as_missing=True))
    report['split_counts']={k:len(v) for k,v in manifest.items() if isinstance(v,list) and k!='feature_names'}
    report['metadata_limit']='Training coordinate arrays may be physically absent. No incident/date/geolocation identity established; raw coordinate values without initialized chunks are never trusted.'
    report['seconds']=time.perf_counter()-start;save(HERE/'audit.json',report)
    print('Audit and split manifest saved',report['split_counts'],flush=True)
if __name__=='__main__':main()

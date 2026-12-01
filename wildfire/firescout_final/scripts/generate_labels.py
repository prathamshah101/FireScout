"""Final-teacher supervision on original maps held out from all forecaster fitting."""
from pathlib import Path
import sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from final_core import *

def scenario(index,j,split):
    s=p.scenario(index,j,'train' if split=='train' else 'eval' if split=='eval' else 'test');s['seed']+=50000000;return s

def build(model,data,index,j,split):
    s=scenario(index,j,split);current=np.asarray(data.current[index]);y=np.asarray(data.target[index]);h=p.obstruction(s['kind'],s['fraction'],s['seed']);eligible=h&(current>=0);x=data.input([index],h[None]);prob=predict(model,x)[0]
    spatial=spatial_input(x[0],prob,eligible);ids=[]
    for block in range(64):
        yy,xx=divmod(block,8)
        if eligible[yy*8:yy*8+8,xx*8:xx*8+8].any():ids.append(block)
    feature=np.zeros((64,len(p.FEATURE_NAMES)),np.float32);utility=np.full(64,np.nan,np.float32);ap_delta=utility.copy();iou_delta=utility.copy();new_recall=utility.copy();cost=np.zeros(64,np.int16);mask=np.zeros(64,bool)
    if not ids:return dict(input=spatial.astype(np.float16),features=feature,utility=utility,ap_delta=ap_delta,iou_delta=iou_delta,new_recall_delta=new_recall,cost=cost,eligible=mask)
    f,ids=p.candidate_features(x[0,:11],x[0,13],x[0,14]>0,prob,eligible,np.asarray(data.env[index,1]));feature[ids]=f;mask[ids]=True;changed=np.repeat(x,len(ids),0)
    for k,block in enumerate(ids):
        yy,xx=divmod(int(block),8);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));known=current[sl]>=0;changed[k,13][sl]=np.where(known,current[sl]>0,0);changed[k,14][sl]=known;cost[block]=eligible[sl].sum()
    after=predict(model,changed);utility[ids]=p.balanced_loss(y,prob)-p.balanced_loss(y,after);before_ap=p.ap(y,prob)
    if before_ap is not None:ap_delta[ids]=[p.ap(y,q)-before_ap for q in after]
    threshold=read(ROOT/'results/calibration.json')['threshold'];valid=y>=0;growth=valid&(current==0)
    base_iou=p.ratios(p.confusion(y,prob,valid,threshold))['iou'] or 0;base_recall=p.ratios(p.confusion(y,prob,growth,threshold))['recall'] or 0
    iou_delta[ids]=[(p.ratios(p.confusion(y,q,valid,threshold))['iou'] or 0)-base_iou for q in after];new_recall[ids]=[(p.ratios(p.confusion(y,q,growth,threshold))['recall'] or 0)-base_recall for q in after]
    return dict(input=spatial.astype(np.float16),features=feature,utility=utility,ap_delta=ap_delta,iou_delta=iou_delta,new_recall_delta=new_recall,cost=cost,eligible=mask)

def prepare_split(split):
    meta=read(ROOT/'data/splits.json');ids=meta['acquisition_train' if split=='train' else 'acquisition_validation'];folder=ROOT/'data/labels'/split;folder.mkdir(parents=True,exist_ok=True)
    data=FinalData('train' if split=='train' else 'eval');model=load_forecaster();start=time.perf_counter();new=0
    for index in ids:
        path=folder/f'{index:05d}.npz'
        if path.exists():continue
        deadline();items=[build(model,data,index,j,split) for j in range(3)];tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**{k:np.stack([v[k] for v in items]) for k in items[0]},index=index)
        tmp.replace(path);new+=1
        if new%25==0:
            elapsed=time.perf_counter()-start;print('Final labels',split,new,'new original maps',round(elapsed,1),'seconds',flush=True)
            update_status('acquisition labels',f'{split}: {len(list(folder.glob("*.npz")))}/{len(ids)} original maps cached',seconds_per_map=elapsed/new,estimated_remaining_seconds=(len(ids)-len(list(folder.glob('*.npz'))))*elapsed/new)
    # Flatten compact map chunks into memory-mapped feature caches for efficient CPU epochs.
    base=ROOT/'data/flat'/split;base.mkdir(parents=True,exist_ok=True);n=len(ids)*3
    marker=base/'complete.json'
    if marker.exists():return read(marker)
    arrays={}
    shapes=dict(input=(n,21,64,64),features=(n,64,len(p.FEATURE_NAMES)),utility=(n,64),ap_delta=(n,64),cost=(n,64),eligible=(n,64),map_id=(n,))
    dtypes=dict(input=np.float16,features=np.float32,utility=np.float32,ap_delta=np.float32,cost=np.int16,eligible=np.bool_,map_id=np.int32)
    for name,shape in shapes.items():arrays[name]=np.lib.format.open_memmap(base/(name+'.npy'),mode='w+',dtype=dtypes[name],shape=shape)
    u=[];a=[];positive_maps=0;zero_states=0
    for row,index in enumerate(ids):
        sample=np.load(folder/f'{index:05d}.npz');sl=slice(row*3,row*3+3)
        for name in shapes:arrays[name][sl]=index if name=='map_id' else sample[name]
        valid=sample['eligible'];values=sample['utility'][valid];aps=sample['ap_delta'][valid];u.append(values);a.append(aps[np.isfinite(aps)]);positive_maps+=int((values>1e-6).any());zero_states+=int((valid.sum(1)==0).sum())
    for array in arrays.values():array.flush()
    utility=np.concatenate(u);ap_values=np.concatenate(a);result=dict(original_maps=len(ids),states=n,candidate_examples=len(utility),ap_defined_candidates=len(ap_values),positive_gain_maps=positive_maps,
        negative_fraction=float((utility< -1e-6).mean()),near_zero_fraction=float((abs(utility)<=1e-6).mean()),positive_fraction=float((utility>1e-6).mean()),
        loss_std=float(max(utility.std(),1e-6)),ap_std=float(max(ap_values.std(),1e-6)),zero_recoverable_states=zero_states,invocation_seconds=time.perf_counter()-start,
        input_channels=21,feature_shape=[21,64,64],supervision='Independent region reveals; true hidden/current and next-day labels used for supervision only, never in the input cube. AP undefined maps retained with balanced-loss targets.')
    save(marker,result);save(ROOT/'results'/f'{split}_label_summary.json',result);return result

def main():
    if (ROOT/'results/label_generation.json').exists():print('Final labels cached; preserving measurements.',flush=True);return
    digest=hashlib.sha256((ROOT/'checkpoints/forecaster_best.pt').read_bytes()).hexdigest();identity=ROOT/'data/label_teacher.json'
    if identity.exists():assert read(identity)['sha256']==digest,'Forecaster changed; cached labels cannot be mixed.'
    else:save(identity,dict(sha256=digest,checkpoint='checkpoints/forecaster_best.pt',calibration=read(ROOT/'results/calibration.json')))
    start=time.perf_counter();train=prepare_split('train');validation=prepare_split('eval')
    save(ROOT/'results/label_generation.json',dict(train=train,validation=validation,seconds=time.perf_counter()-start,teacher_sha256=digest))
if __name__=='__main__':main()

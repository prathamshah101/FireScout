"""AP-aligned spatial utility and matched-data pooled/linear controls."""
from pathlib import Path
import sys,time,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from final_core import *
from sklearn.linear_model import Ridge

def arrays(split):
    root=ROOT/'data/flat'/split
    return {name:np.load(root/(name+'.npy'),mmap_mode='r') for name in ['input','features','utility','ap_delta','eligible','map_id']}

def targets(data,scale):
    valid=np.array(data['eligible']);u=np.nan_to_num(np.array(data['utility']))/scale['loss_std'];ap=np.array(data['ap_delta']);defined=np.isfinite(ap)
    a=np.nan_to_num(ap)/scale['ap_std'];combined=np.where(defined,.7*a+.3*u,u).astype(np.float32)
    rank=np.where(defined,a,u).astype(np.float32)
    return torch.from_numpy(combined),torch.from_numpy(rank),torch.from_numpy(valid)

def fit(kind='spatial'):
    output=ROOT/'results'/(kind+'_training.json')
    if output.exists():return
    deadline();train=arrays('train');val=arrays('eval');scales=read(ROOT/'results/train_label_summary.json');scale=dict(loss_std=scales['loss_std'],ap_std=scales['ap_std'])
    save(ROOT/'results/target_scaling.json',dict(**scale,hybrid_ap_weight=.7,hybrid_loss_weight=.3,ranking_weight=.3,no_positive_target='balanced-loss utility retained',selection='validation top-ranked candidate AP delta; hybrid validation score also reported; never test'))
    y,rank,valid=targets(train,scale);vy,vr,vvalid=targets(val,scale);n=len(y)
    torch.manual_seed(20261130);model=SpatialUtility() if kind=='spatial' else p.UtilityNet()
    batch_size=8 if kind=='spatial' else 64
    mean=std=None
    if kind=='pooled':
        sample=np.asarray(train['features'])[np.asarray(train['eligible'])];mean=sample.mean(0);std=sample.std(0).clip(1e-4)
    def inputs(data,indices):
        if kind=='spatial':return torch.from_numpy(np.array(data['input'][indices],dtype=np.float32))
        return torch.from_numpy((np.array(data['features'][indices])-mean)/std)
    def forward(data,indices):
        x=inputs(data,indices)
        return model(x).reshape(len(indices),64) if kind=='spatial' else model(x.reshape(-1,len(p.FEATURE_NAMES))).reshape(len(indices),64)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0001);history=[];best=-1e9;stale=0;first=0;latest=ROOT/'checkpoints'/(kind+'_latest.pt')
    if latest.exists():
        ck=torch.load(latest,weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);history=ck['history'];best=ck['best'];stale=ck['stale'];first=ck['epoch']+1
    def objective(pred,ids):
        mask=valid[ids];target=y[ids];primary=rank[ids]
        reg=(F.smooth_l1_loss(pred,target,reduction='none')*mask).sum(1)/mask.sum(1).clamp_min(1)
        penalties=[]
        for j in range(len(ids)):
            eligible=torch.nonzero(mask[j],as_tuple=True)[0]
            if len(eligible)<2:continue
            order=eligible[torch.randperm(len(eligible))];diff=primary[j,eligible]-primary[j,order];weight=diff.abs().clamp_max(5)
            penalties.append((F.softplus(-(pred[j,eligible]-pred[j,order])*diff.sign())*weight).sum()/weight.sum().clamp_min(1))
        return reg.mean()+.3*(torch.stack(penalties).mean() if penalties else pred.sum()*0)
    initial={k:v.clone() for k,v in model.state_dict().items()};ids=np.arange(min(batch_size,n));begin=time.perf_counter();opt.zero_grad();objective(forward(train,ids),ids).backward();benchmark=time.perf_counter()-begin;model.load_state_dict(initial);opt.zero_grad()
    max_epochs=min(20,max(8,int(2700/max(benchmark*math.ceil(n/batch_size)+4,1)))) if kind=='spatial' else 30
    save(ROOT/'results'/(kind+'_benchmark.json'),dict(batch=batch_size,seconds=benchmark,estimated_epoch_seconds=benchmark*math.ceil(n/batch_size),max_epochs=max_epochs,parameters=sum(q.numel() for q in model.parameters())))
    print(kind,'benchmark',benchmark,'max_epochs',max_epochs,flush=True);start=time.perf_counter()
    for epoch in range(first,max_epochs):
        deadline();torch.manual_seed(20261130+epoch);rng=np.random.default_rng(20261130+epoch);order=rng.permutation(n);model.train();losses=[]
        for ids in np.array_split(order,math.ceil(n/batch_size)):
            deadline();opt.zero_grad();pred=forward(train,ids);loss=objective(pred,ids);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss))
        model.eval();pred=[]
        with torch.inference_mode():
            for offset in range(0,len(vy),batch_size):pred.append(forward(val,np.arange(offset,min(offset+batch_size,len(vy)))).numpy())
        pred=np.concatenate(pred);mask=np.asarray(val['eligible']);pred=np.where(mask,pred,-1e30);choice=pred.argmax(1);rows=np.arange(len(pred));selected_ap=np.array(val['ap_delta'])[rows,choice];selected_loss=np.array(val['utility'])[rows,choice];selected_target=vy.numpy()[rows,choice];state_valid=mask.any(1);finite=np.isfinite(selected_ap)&state_valid
        score=float(selected_ap[finite].mean()) if finite.any() else -1e6;hybrid=float(selected_target[state_valid].mean());row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_selected_ap_delta=score,validation_selected_loss_delta=float(np.nanmean(selected_loss[state_valid])),validation_selected_hybrid=hybrid,elapsed_seconds=time.perf_counter()-start);history.append(row)
        if score>best+1e-6:
            best=score;stale=0;torch.save(dict(model=model.state_dict(),mean=mean,std=std,epoch=epoch+1,scale=scale),ROOT/'checkpoints'/(kind+'_best.pt'))
        else:stale+=1
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,stale=stale,epoch=epoch),latest);save(ROOT/'results'/(kind+'_history.json'),history)
        update_status('utility training',f'{kind} epoch{epoch+1}, validation AP utility{score:+.5f}',states=n,original_maps=int(len(np.unique(train['map_id']))));print(kind,'epoch',epoch+1,'selected AP gain',score,flush=True)
        if stale>=5 or time.perf_counter()-start>2700:break
    save(output,dict(parameters=sum(q.numel() for q in model.parameters()),seconds=time.perf_counter()-start,history=history,original_maps=int(len(np.unique(train['map_id']))),states=n,
        candidates=int(np.asarray(train['eligible']).sum()),best_validation_selected_ap_delta=best,objective='0.7standardized AP gain +0.3balanced-loss gain; undefined AP falls back to balanced loss; Huber plus0.3AP-oriented within-state pairwise ranking',architecture='Shared21channel CNN with37pixel local receptive field and global pooled context;8x8utility outputs' if kind=='spatial' else 'Matched-data39->64->32->1pooled control'))

def linear():
    path=ROOT/'checkpoints/linear_utility.npz'
    if path.exists():return
    data=arrays('train');summary=read(ROOT/'results/train_label_summary.json');target,_,mask=targets(data,summary)
    x=np.asarray(data['features'])[mask.numpy()];y=target.numpy()[mask.numpy()];mean=x.mean(0);std=x.std(0).clip(1e-4);start=time.perf_counter();model=Ridge(alpha=10.).fit((x-mean)/std,y)
    np.savez(path,coef=model.coef_,intercept=model.intercept_,mean=mean,std=std)
    save(ROOT/'results/linear_training.json',dict(seconds=time.perf_counter()-start,parameters=len(mean)+1,candidates=len(x),same_hybrid_target=True))

def main():
    if (ROOT/'results/acquisition_training.json').exists():return
    start=time.perf_counter();linear();fit('pooled');fit('spatial')
    save(ROOT/'results/acquisition_training.json',dict(seconds=time.perf_counter()-start,spatial=read(ROOT/'results/spatial_training.json'),pooled=read(ROOT/'results/pooled_training.json'),linear=read(ROOT/'results/linear_training.json')))
    save(ROOT/'dashboard_bundle.json',dict(ready=True,model='final spatial',forecaster='checkpoints/forecaster_best.pt',acquisition='checkpoints/spatial_best.pt',test_results_pending=True))
if __name__=='__main__':main()

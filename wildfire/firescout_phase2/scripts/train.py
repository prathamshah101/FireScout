"""Grouped OOF Ridge anchors, zero-initialized residuals, regression/ranking controls."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from phase2 import *
from sklearn.linear_model import Ridge

def prepare(fraction):
    path=ROOT/'data'/f'norm_{fraction}.npz';oofpath=ROOT/'data'/f'oof_{fraction}.npy'
    if path.exists() and oofpath.exists():return
    a=arrays('train');maps=read(ROOT/'data/splits.json')['nested_maps'][fraction];rows=np.flatnonzero(np.isin(a['map_id'],maps));mask=np.array(a['eligible'][rows]);feat=np.array(a['features'][rows]);u=np.array(a['utility'][rows]);ap=np.array(a['ap_delta'][rows]);loss_std=max(float(u[mask].std()),1e-6);ap_std=max(float(ap[mask&np.isfinite(ap)].std()),1e-6)
    if fraction=='100':
        meta=read(FINAL/'results/train_label_summary.json');loss_std=meta['loss_std'];ap_std=meta['ap_std']
    target=np.where(np.isfinite(ap),.7*np.nan_to_num(ap)/ap_std+.3*np.nan_to_num(u)/loss_std,np.nan_to_num(u)/loss_std).astype(np.float32)
    def fit(which):
        x=feat[which][mask[which]];y=target[which][mask[which]];mean=x.mean(0);std=x.std(0).clip(1e-4);m=Ridge(alpha=10.).fit((x-mean)/std,y)
        return dict(mean=mean,std=std,coef=m.coef_,intercept=m.intercept_)
    norm=dict(np.load(FINAL/'checkpoints/linear_utility.npz')) if fraction=='100' else fit(np.ones(len(rows),bool));norm.update(loss_std=loss_std,ap_std=ap_std)
    ids=np.array(a['map_id'][rows]);fold_by_map={i:j%3 for j,i in enumerate(maps)};folds=np.array([fold_by_map[i] for i in ids]);oof=np.zeros((len(a['map_id']),64),np.float32)
    for fold in range(3):
        deadline();train=folds!=fold;held=~train;fm=fit(train);oof[rows[held]]=linear_score(feat[held],fm)
    np.savez(path,**norm);np.save(oofpath,oof)
    deployed=linear_score(feat,norm);valid=mask;save(ROOT/'results'/f'oof_{fraction}.json',dict(original_maps=len(maps),states=len(rows),folds=3,group='original map; all3visibility states kept together',training_only_target_units=True,oof_vs_full_score_rmse=float(np.sqrt(np.mean((oof[rows][valid]-deployed[valid])**2)))))

def train(name,fraction='100',objective='regression',seed=20261130):
    result=ROOT/'results'/f'{name}_training.json'
    if result.exists():return
    deadline();prepare(fraction);a=arrays('train');v=arrays('eval');norm=np.load(ROOT/'data'/f'norm_{fraction}.npz');maps=read(ROOT/'data/splits.json')['nested_maps'][fraction];rows=np.flatnonzero(np.isin(a['map_id'],maps));y,rank=targets(a,norm);vy,vr=targets(v,norm);mask=torch.from_numpy(np.array(a['eligible']));oof=np.load(ROOT/'data'/f'oof_{fraction}.npy',mmap_mode='r');is_spatial=name.startswith('spatial_rank')
    torch.manual_seed(seed);model=f.SpatialUtility() if is_spatial else Correction();opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0001);latest=ROOT/'checkpoints'/f'{name}_latest.pt';best=-1e9;first=0;stale=0;history=[]
    def forward(data,ids,training=False):
        x=torch.from_numpy(np.array(data['input'][ids],np.float32))
        if is_spatial:return model(x).reshape(len(ids),64),None
        feat=np.array(data['features'][ids]);features=torch.from_numpy(((feat-norm['mean'])/norm['std']).astype(np.float32));base=np.array(oof[ids]) if training else linear_score(feat,norm)
        return model(x,features,torch.from_numpy(np.asarray(base,np.float32)))
    def validate():
        model.eval();selected=[];errors=[];deviation=[]
        with torch.inference_mode():
            for begin in range(0,len(vy),16):
                ii=np.arange(begin,min(begin+16,len(vy)));score,_=forward(v,ii);pred=score.numpy();valid=np.array(v['eligible'][ii]);choice=np.argmax(np.where(valid,pred,-1e30),1);ap=np.array(v['ap_delta'][ii]);selected.extend(ap[np.arange(len(ii)),choice].tolist());errors.extend(((pred-vy[ii])**2)[valid].tolist());deviation.extend(np.nanstd(np.where(valid,pred,np.nan),axis=1).tolist())
        return dict(validation_selected_ap_delta=float(np.nanmean(selected)),validation_mse=float(np.mean(errors)),prediction_within_state_std=float(np.mean(deviation)))
    if latest.exists():
        ck=torch.load(latest,weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);best=ck['best'];first=ck['epoch'];history=ck['history'];stale=ck['stale']
    else:
        initial=validate();best=initial['validation_selected_ap_delta'];history=[dict(epoch=0,train_loss=None,elapsed_seconds=0,**initial)]
        torch.save(dict(model=model.state_dict(),fraction=fraction,objective=objective,seed=seed,epoch=0),ROOT/'checkpoints'/f'{name}_best.pt')
    start=time.perf_counter();epoch_times=[]
    for epoch in range(first,10):
        deadline();begin=time.perf_counter();model.train();torch.manual_seed(seed+epoch);rng=np.random.default_rng(seed+epoch);order=rng.permutation(rows);losses=[];reg_losses=[]
        for ids in np.array_split(order,math.ceil(len(order)/8)):
            deadline();opt.zero_grad();score,delta=forward(a,ids,True);valid=mask[ids];target=torch.from_numpy(y[ids]);truth=torch.from_numpy(rank[ids]);reg=((F.smooth_l1_loss(score,target,reduction='none')*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
            loss=reg if objective=='regression' else pair_loss(score,truth,valid)
            if delta is not None:loss=loss+.01*((delta.square()*valid).sum()/valid.sum().clamp_min(1))
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()));reg_losses.append(float(reg.detach()))
        measured=validate();value=measured['validation_selected_ap_delta'];row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),train_huber=float(np.mean(reg_losses)),elapsed_seconds=time.perf_counter()-start,**measured);history.append(row)
        if value>best+1e-6:
            best=value;stale=0;torch.save(dict(model=model.state_dict(),fraction=fraction,objective=objective,seed=seed,epoch=epoch+1),ROOT/'checkpoints'/f'{name}_best.pt')
        else:stale+=1
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,epoch=epoch+1,history=history,stale=stale),latest);save(ROOT/'results'/f'{name}_history.json',history);epoch_times.append(time.perf_counter()-begin);status('training',model=name,epoch=epoch+1,validation_selected_ap_delta=value,mean_epoch_seconds=float(np.mean(epoch_times)),original_maps=len(maps));print(name,'epoch',epoch+1,'validation selected AP',value,'seconds',round(epoch_times[-1],1),flush=True)
        if (stale>=4 and epoch>=3) or time.perf_counter()-start>780:break
    bestck=torch.load(ROOT/'checkpoints'/f'{name}_best.pt',weights_only=False)
    save(result,dict(name=name,original_maps=len(maps),states=len(rows),fraction=fraction,seed=seed,objective=objective,correction_regularization=.01 if not is_spatial else 0,initialization='Same original CNN seed/from scratch' if is_spatial else 'Zero final correction; frozen Ridge starts exactly at linear baseline',seconds=time.perf_counter()-start,parameters=sum(z.numel() for z in model.parameters()),best_epoch=bestck['epoch'],best_validation_selected_ap_delta=best,history=history,max_epochs=10,epoch_cap_seconds=780,stopping='validation top-candidate AP, patience4; epoch0 fallback retained; no test selection'))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('name');parser.add_argument('--fraction',default='100');parser.add_argument('--objective',default='regression');parser.add_argument('--seed',type=int,default=20261130);args=parser.parse_args();train(args.name,args.fraction,args.objective,args.seed)

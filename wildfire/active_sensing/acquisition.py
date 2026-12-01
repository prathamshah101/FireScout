"""Restoration diagnostics, batched marginal-utility labels, and small acquisition learners."""
from common import *
from sklearn.linear_model import Ridge
import argparse

def diagnostic():
    if (HERE/'restoration_diagnostic.json').exists():return read(HERE/'restoration_diagnostic.json')
    model=load_forecaster();data=Data('eval');ids=read(HERE/'splits.json')['strategy_validation'][:48];rows=[];start=time.perf_counter()
    for j,index in enumerate(ids):
        budget();s=scenario(index,j%3,'eval');c=candidates(model,data,index,s);y=np.asarray(data.target[index]);current=np.asarray(data.current[index]);full=predict(model,data.input([index],np.zeros((1,64,64),bool)))[0]
        rng=np.random.default_rng(s['seed']);order=rng.permutation(c['blocks']);reveal=reveal_mask(c['recoverable'],order,.1,s['seed'])
        random_p=predict(model,data.input([index],(c['hidden']&~reveal)[None]))[0]
        f=c['features'];risk=f[:,FEATURE_NAMES.index('risk')];entropy=f[:,FEATURE_NAMES.index('entropy')]
        rows.append(dict(index=index,scenario=s,initial_ap=ap(y,c['prob']),full_ap=ap(y,full),random_ap=ap(y,random_p),
            full_loss_gain=float(balanced_loss(y,c['prob'])-balanced_loss(y,full)),random_loss_gain=float(balanced_loss(y,c['prob'])-balanced_loss(y,random_p)),
            candidate_best_gain=float(c['utility'].max()),candidate_worst_gain=float(c['utility'].min()),candidate_std=float(c['utility'].std()),
            risk_gain=float(c['utility'][np.argmax(risk)]),entropy_gain=float(c['utility'][np.argmax(entropy)]),
            random_candidate_gain=float(c['utility'][rng.integers(len(c['utility']))]),
            oracle_ap_delta=float(np.nanmax(c['delta_ap'])) if np.isfinite(c['delta_ap']).any() else None,
            missing_fraction=float(c['hidden'].mean()),known_fire_hidden=float(((current>0)&c['hidden']).sum()/max((current>0).sum(),1))))
    result=dict(rows=rows,seconds=time.perf_counter()-start,mean_full_loss_gain=float(np.mean([r['full_loss_gain'] for r in rows])),
        mean_best_candidate_gain=float(np.mean([r['candidate_best_gain'] for r in rows])),
        fraction_any_positive=float(np.mean([r['candidate_best_gain']>1e-6 for r in rows])),
        mean_candidate_std=float(np.mean([r['candidate_std'] for r in rows])),
        note='Full restoration is a reference, not an upper bound. Oracle uses tomorrow labels, not deployable. Candidate reveals independent from original incomplete state.')
    save(HERE/'restoration_diagnostic.json',result);print('Restoration diagnostic', {k:v for k,v in result.items() if k!='rows'},flush=True);return result

def generate(split='train'):
    target='acquisition_train' if split=='train' else 'acquisition_validation';ids=read(HERE/'splits.json')[target]
    summary_path=HERE/(split+'_label_summary.json')
    if summary_path.exists() and read(summary_path)['original_maps']==len(ids):
        print('All label maps cached; preserving original measurements:',split,flush=True);return
    data=Data('train' if split=='train' else 'eval');model=load_forecaster()
    folder=HERE/'labels'/split;folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter();done=0
    for index in ids:
        dest=folder/f'{index:05d}.npz'
        if dest.exists():continue
        if split=='train' and done>=128 and remaining()<1000:break
        budget();features=[];utility=[];delta_ap=[];delta_iou=[];delta_new=[];delta_recall=[];states=[];blocks=[];meta=[]
        for j in range(5 if split=='train' else 3):
            s=scenario(index,j,split='train' if split=='train' else 'eval')
            if split=='train' and j>=3:s['pre_reveal']=[.1,.2][j-3]
            c=candidates(model,data,index,s);n=len(c['utility']);features.append(c['features']);utility.append(c['utility']);delta_ap.append(c['delta_ap']);delta_iou.append(c['delta_iou']);delta_new.append(c['delta_new_iou']);delta_recall.append(c['delta_new_recall']);states.append(np.full(n,index*10+j,int));blocks.append(c['blocks']);meta.append(s)
        temp=dest.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,features=np.concatenate(features),utility=np.concatenate(utility),delta_ap=np.concatenate(delta_ap),delta_iou=np.concatenate(delta_iou),delta_new_iou=np.concatenate(delta_new),delta_new_recall=np.concatenate(delta_recall),state=np.concatenate(states),blocks=np.concatenate(blocks),map_index=index)
        temp.replace(dest);save(dest.with_suffix('.json'),meta);done+=1
        if done%20==0:print('Acquisition labels',split,done,'new maps',round(time.perf_counter()-start,1),'seconds',flush=True)
        if done==4:save(HERE/(split+'_label_benchmark.json'),dict(four_map_seconds=time.perf_counter()-start,estimated_all_map_seconds=(time.perf_counter()-start)*len(ids)/4))
    files=list(folder.glob('*.npz'));all_u=[];scenarios=0;positive_maps=0
    for path in files:
        d=np.load(path);u=d['utility'];all_u.append(u);scenarios+=len(np.unique(d['state']));positive_maps+=int((u>1e-6).any())
    u=np.concatenate(all_u)
    save(HERE/(split+'_label_summary.json'),dict(original_maps=len(files),scenarios=scenarios,candidate_examples=len(u),positive_gain_maps=positive_maps,
        fraction_negative=float((u< -1e-6).mean()),fraction_near_zero=float((np.abs(u)<=1e-6).mean()),fraction_positive=float((u>1e-6).mean()),
        utility_quantiles=np.quantile(u,[0,.01,.1,.25,.5,.75,.9,.99,1]).tolist(),invocation_seconds=time.perf_counter()-start,planned_maps=len(ids),
        note='Correlated candidate/scenario augmentations; not independent fires. Raw negative utilities retained. Map IDs not in forecaster fitting set.'))

def dataset(split):
    records=[]
    for path in sorted((HERE/'labels'/split).glob('*.npz')):
        d=np.load(path);records.append({k:d[k] for k in ['features','utility','state','blocks']})
    return {k:np.concatenate([r[k] for r in records]) for k in records[0]}

def val_score(pred,y,state):
    total=[];oracle=[]
    for s in np.unique(state):
        ids=np.flatnonzero(state==s);total.append(float(y[ids[np.argmax(pred[ids])]]));oracle.append(float(y[ids].max()))
    return dict(mean_selected_true_utility=float(np.mean(total)),oracle_mean=float(np.mean(oracle)),
                mean_regret=float(np.mean(np.array(oracle)-total)),fraction_selected_positive=float(np.mean(np.array(total)>1e-6)))

def fit_utility(fraction=1.,scenario_count=5,seed=5122,name='utility'):
    if (HERE/(name+'_training.json')).exists():return
    train=dataset('train');val=dataset('eval');maps=np.unique(train['state']//10)
    rng=np.random.default_rng(5122);rng.shuffle(maps);maps=maps[:max(1,int(len(maps)*fraction))]
    selected=np.isin(train['state']//10,maps)&(train['state']%10<scenario_count)
    xx=train['features'][selected];yy=train['utility'][selected];states=train['state'][selected]
    mean=xx.mean(0);std=xx.std(0).clip(1e-4);yscale=max(float(yy.std()),1e-6);ymean=float(yy.mean())
    x=torch.from_numpy((xx-mean)/std);y=torch.from_numpy((yy-ymean)/yscale);vx=torch.from_numpy((val['features']-mean)/std)
    groups=[np.flatnonzero(states==s) for s in np.unique(states)]
    torch.manual_seed(seed);model=UtilityNet();opt=torch.optim.Adam(model.parameters(),lr=.001);history=[];best=-1e9;stale=0;start=time.perf_counter()
    latest=HERE/(name+'_latest.pt');first=0
    if latest.exists():
        c=torch.load(latest,weights_only=False);model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);history=c['history'];best=c['best'];stale=c['stale'];first=c['epoch']+1
    for epoch in range(first,40):
        budget();rng=np.random.default_rng(seed+epoch);order=rng.permutation(len(groups));losses=[];model.train()
        for batch in np.array_split(order,max(1,int(np.ceil(len(order)/32)))):
            ids=np.concatenate([groups[i] for i in batch]);a=[];b=[];offset=0
            for i in batch:
                n=len(groups[i]);a.extend((offset+np.arange(n)).tolist());b.extend((offset+rng.permutation(n)).tolist());offset+=n
            pred=model(x[ids]);target=y[ids];loss=F.smooth_l1_loss(pred,target)
            diff=target[a]-target[b];weight=diff.abs().clamp_max(5);rank=(F.softplus(-(pred[a]-pred[b])*diff.sign())*weight).sum()/weight.sum().clamp_min(1)
            loss=loss+.2*rank;opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        model.eval()
        with torch.inference_mode():vp=model(vx).numpy()*yscale+ymean
        score=val_score(vp,val['utility'],val['state']);row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),**score);history.append(row)
        if score['mean_selected_true_utility']>best+1e-7:
            best=score['mean_selected_true_utility'];stale=0;torch.save(dict(model=model.state_dict(),mean=mean,std=std,ymean=ymean,yscale=yscale,seed=seed,epoch=epoch+1),HERE/(name+'_best.pt'))
        else:stale+=1
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,history=history,best=best,stale=stale),latest)
        save(HERE/(name+'_history.json'),history)
        if stale>=5:break
    save(HERE/(name+'_training.json'),dict(maps=len(maps),scenarios=len(groups),examples=len(xx),parameters=sum(p.numel() for p in model.parameters()),
        seconds=time.perf_counter()-start,history=history,best_validation_selected_utility=best,scenario_count=scenario_count,seed=seed,
        loss='Huber utility regression plus.2pairwise within-scenario ranking, weighted by true utility differences',architecture='39pooled nonleaking features ->64ReLU ->32ReLU ->1signed utility'))
    if name=='utility':
        ridge=Ridge(alpha=10.).fit((xx-mean)/std,yy)
        np.savez(HERE/'linear_utility.npz',coef=ridge.coef_,intercept=ridge.intercept_,mean=mean,std=std)
        save(HERE/'linear_validation.json',val_score(ridge.predict((val['features']-mean)/std),val['utility'],val['state']))
    print('Utility learner',name,'maps',len(maps),'examples',len(xx),'best utility',best,flush=True)

def load_utility(name='utility'):
    c=torch.load(HERE/(name+'_best.pt'),map_location='cpu',weights_only=False);m=UtilityNet();m.load_state_dict(c['model']);m.eval()
    def predict_features(f):
        with torch.inference_mode():return m(torch.from_numpy((f-c['mean'])/c['std'])).numpy()*c['yscale']+c['ymean']
    return predict_features

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['diagnostic','labels','train']);args=parser.parse_args()
    if args.stage=='diagnostic':diagnostic()
    elif args.stage=='labels':generate('train');generate('eval')
    else:fit_utility()

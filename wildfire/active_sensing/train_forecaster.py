"""Train a compact13-channel U-Net with dynamic independent visibility masks."""
from common import *
import math

def batch(data,ids,rng):
    masks=[]
    for i in ids:
        f=float(rng.choice([0,.25,.5,.75,1],p=[.15,.2,.3,.25,.1]));kind=str(rng.choice(['cloud','multiple','regional']))
        masks.append(obstruction(kind,f,int(rng.integers(2**31))))
    return data.input(ids,np.stack(masks))

def validation(model,data,ids):
    pp=[];yy=[]
    for start in range(0,len(ids),32):
        selected=ids[start:start+32];ss=[scenario(i,j%3,'eval') for j,i in enumerate(selected,start)]
        masks=np.stack([obstruction(s['kind'],s['fraction'],s['seed']) for s in ss])
        pp.append(predict(model,data.input(selected,masks),False));yy.append(np.asarray(data.target[selected]))
    p=np.concatenate(pp);y=np.concatenate(yy);valid=y>=0
    return float(average_precision_score(y[valid]>0,p[valid])),p,y

def fit(name='forecaster',fraction=1.,max_epochs=24,stage_seconds=1100):
    destination=HERE/(name+'_training.json')
    if destination.exists() and not read(destination).get('incomplete_due_to_stage_cap',False):return read(destination)
    manifest=read(HERE/'splits.json');ids=np.array(manifest['forecaster_train']);ids=ids[:max(1,int(len(ids)*fraction))]
    val_ids=np.array(manifest['forecast_validation']);data=Data('train');val=Data('eval')
    torch.manual_seed(5122);model=Forecaster();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    history=[];best=-1.;stale=0;first=0;latest=HERE/(name+'_latest.pt')
    if latest.exists():
        c=torch.load(latest,weights_only=False);model.load_state_dict(c['model']);optimizer.load_state_dict(c['optimizer']);history=c['history'];best=c['best'];stale=c['stale'];first=c['epoch']+1
    def objective(logits,target,current):
        valid=(target>=0).float();t=target.clamp_min(0);weight=1+.25*((current==0)&(target>0)).float()
        bce=F.binary_cross_entropy_with_logits(logits,t,pos_weight=torch.tensor(10.),reduction='none')
        prob=logits.sigmoid()*valid;dice=1-(2*(prob*t).sum((1,2))+1)/((prob+t*valid).sum((1,2))+1)
        return (bce*valid*weight).sum()/valid.sum().clamp_min(1)+.3*dice.mean()
    rng=np.random.default_rng(5122);xx=batch(data,ids[:32],rng);yy=torch.from_numpy(np.array(data.target[ids[:32]],dtype=np.float32));cur=torch.from_numpy(np.array(data.current[ids[:32]],dtype=np.float32))
    start=time.perf_counter();optimizer.zero_grad();objective(model(torch.from_numpy(xx)),yy,cur).backward();benchmark=time.perf_counter()-start;optimizer.zero_grad()
    estimated_epoch=benchmark*math.ceil(len(ids)/32)
    if name=='forecaster':max_epochs=min(max_epochs,max(12,int(stage_seconds/max(estimated_epoch+4,1))))
    save(HERE/(name+'_benchmark.json'),dict(batch32_forward_backward_seconds=benchmark,estimated_epoch_seconds=estimated_epoch,max_epochs=max_epochs,parameters=sum(p.numel() for p in model.parameters())))
    print(name,'benchmark',round(benchmark,3),'seconds/batch; max_epochs',max_epochs,flush=True)
    start=time.perf_counter();stopping_reason='max_epochs'
    for epoch in range(first,max_epochs):
        budget();model.train();rng=np.random.default_rng(5122+epoch);order=rng.permutation(ids);losses=[]
        for selected in np.array_split(order,math.ceil(len(order)/32)):
            budget();xx=batch(data,selected,rng);target=torch.from_numpy(np.array(data.target[selected],dtype=np.float32));current=torch.from_numpy(np.array(data.current[selected],dtype=np.float32))
            optimizer.zero_grad();loss=objective(model(torch.from_numpy(xx)),target,current);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss))
        model.eval();score,_,_=validation(model,val,val_ids)
        row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_pixel_ap=score,elapsed_seconds=time.perf_counter()-start);history.append(row)
        if score>best+1e-4:
            best=score;stale=0;torch.save(dict(model=model.state_dict(),epoch=epoch+1),HERE/(name+'_best.pt'))
        else:stale+=1
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,best=best,stale=stale),latest)
        save(HERE/(name+'_history.json'),history);print(name,'epoch',epoch+1,'AP',round(score,5),flush=True)
        if stale>=5:stopping_reason='early_stopping';break
        if time.perf_counter()-start>stage_seconds:stopping_reason='stage_time_budget';break
    result=dict(name=name,training_maps=len(ids),validation_maps=len(val_ids),parameters=sum(p.numel() for p in model.parameters()),
        invocation_seconds=time.perf_counter()-start,history=history,best_validation_ap=best,best_epoch=torch.load(HERE/(name+'_best.pt'),weights_only=False)['epoch'],
        architecture='Two-level U-Net13->12->24->32 bottleneck; bilinear skip decoding24->12; GroupNorm/ReLU;1next-day logit',
        stopping_reason=stopping_reason,incomplete_due_to_stage_cap=stopping_reason=='stage_time_budget' and len(history)<max_epochs,
        loss='BCE positive weight10 +.3Dice; newly active positive BCE weight1.25; unknown targets ignored',
        partial_training='dynamic cloud/multiple/regional,0/25/50/75/100% hidden; all11 environmental channels retained; explicit observation validity')
    save(destination,result);return result

def calibrate():
    if (HERE/'calibration.json').exists():return
    model=load_forecaster();data=Data('eval');ids=np.array(read(HERE/'splits.json')['forecast_validation']);_,prob,y=validation(model,data,ids)
    valid=y>=0;pp=prob[valid];tt=(y[valid]>0).astype(np.float32);rng=np.random.default_rng(5122)
    ii=rng.choice(len(pp),min(500000,len(pp)),replace=False);z=torch.from_numpy(np.log(np.clip(pp[ii],1e-6,1-1e-6)/(1-np.clip(pp[ii],1e-6,1-1e-6))).astype(np.float32));target=torch.from_numpy(tt[ii])
    scale=torch.tensor(0.,requires_grad=True);bias=torch.tensor(0.,requires_grad=True);opt=torch.optim.Adam([scale,bias],lr=.05)
    for _ in range(100):
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(z*scale.exp()+bias,target);loss.backward();opt.step()
    a=float(scale.exp());b=float(bias);calibrated=1/(1+np.exp(np.clip(-(np.log(np.clip(prob,1e-6,1-1e-6)/(1-np.clip(prob,1e-6,1-1e-6)))*a+b),-60,60)))
    thresholds=np.arange(.05,.81,.05);scores=[]
    for threshold in thresholds:
        c=confusion(y,calibrated,valid,threshold);scores.append(ratios(c)['iou'] or 0)
    save(HERE/'calibration.json',dict(scale=a,bias=b,threshold=float(thresholds[np.argmax(scores)]),fit_only='forecast validation768maps',
        validation_brier_before=float(np.mean((pp-tt)**2)),validation_brier_after=float(np.mean((calibrated[valid]-tt)**2)),method='positive affine logit calibration; no claim of guaranteed calibration'))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='forecaster');parser.add_argument('--fraction',type=float,default=1.);parser.add_argument('--epochs',type=int,default=24);parser.add_argument('--stage-seconds',type=float,default=1100);args=parser.parse_args()
    fit(args.name,args.fraction,args.epochs,args.stage_seconds)
    if args.name=='forecaster':calibrate()

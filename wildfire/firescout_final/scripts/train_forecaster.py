from pathlib import Path
import sys,time,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from final_core import *

def validation(model,data,ids):
    pp=[];yy=[]
    for start in range(0,len(ids),32):
        selected=ids[start:start+32];masks=np.stack([p.obstruction(['cloud','multiple','regional'][(int(i)+j)%3],[.25,.5,.75][j%3],9011200+int(i)*17) for j,i in enumerate(selected,start)])
        pp.append(predict(model,data.input(selected,masks),False));yy.append(np.asarray(data.target[selected]))
    prob=np.concatenate(pp);y=np.concatenate(yy);valid=y>=0
    return float(p.average_precision_score(y[valid]>0,prob[valid])),prob,y

def main():
    if (ROOT/'results/forecaster_training.json').exists():print('Final forecaster already trained.',flush=True);return
    deadline();split=read(ROOT/'data/splits.json');ids=np.array(split['forecaster_train']);data=FinalData('train');val=FinalData('eval');val_ids=np.array(split['forecast_validation'])
    torch.manual_seed(5122);model=initialize_forecaster();optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    history=[];best=-1;stale=0;first=0;latest=ROOT/'checkpoints/forecaster_latest.pt'
    if latest.exists():
        ck=torch.load(latest,weights_only=False);model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);history=ck['history'];best=ck['best'];stale=ck['stale'];first=ck['epoch']+1
    def lossfn(logits,target,current):
        valid=(target>=0).float();truth=target.clamp_min(0);weight=1+.25*((current==0)&(target>0)).float();prob=logits.sigmoid()*valid
        bce=F.binary_cross_entropy_with_logits(logits,truth,pos_weight=torch.tensor(10.),reduction='none');dice=1-(2*(prob*truth).sum((1,2))+1)/((prob+truth*valid).sum((1,2))+1)
        return (bce*valid*weight).sum()/valid.sum().clamp_min(1)+.3*dice.mean()
    rng=np.random.default_rng(5122);selected=ids[:32];h=np.stack([p.obstruction('cloud',.5,int(i)+5122) for i in selected]);xx=torch.from_numpy(data.input(selected,h));target=torch.from_numpy(np.array(data.target[selected],dtype=np.float32));current=torch.from_numpy(np.array(data.current[selected],dtype=np.float32))
    start=time.perf_counter();optimizer.zero_grad();lossfn(model(xx),target,current).backward();benchmark=time.perf_counter()-start;optimizer.zero_grad()
    max_epochs=min(16,max(8,int(2700/max(benchmark*math.ceil(len(ids)/32)+6,1))))
    save(ROOT/'results/forecaster_benchmark.json',dict(batch32_forward_backward_seconds=benchmark,estimated_epoch_seconds=benchmark*math.ceil(len(ids)/32),max_epochs=max_epochs,parameters=sum(q.numel() for q in model.parameters()),warm_start='preserved pilot own weights; expanded channels and zero-initialized residual context; normalization affine-adjusted approximately'))
    print('Final forecaster benchmark',benchmark,'seconds; max epochs',max_epochs,flush=True);start=time.perf_counter()
    for epoch in range(first,max_epochs):
        deadline();model.train();rng=np.random.default_rng(5122+epoch);losses=[];order=rng.permutation(ids)
        for selected in np.array_split(order,math.ceil(len(order)/32)):
            deadline();masks=[]
            for i in selected:
                fraction=float(rng.choice([0,.25,.5,.75,1],p=[.15,.2,.3,.25,.1]));kind=str(rng.choice(['cloud','multiple','regional']));masks.append(p.obstruction(kind,fraction,int(rng.integers(2**31))))
            x=torch.from_numpy(data.input(selected,np.stack(masks)));target=torch.from_numpy(np.array(data.target[selected],dtype=np.float32));cur=torch.from_numpy(np.array(data.current[selected],dtype=np.float32))
            optimizer.zero_grad();loss=lossfn(model(x),target,cur);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss))
        model.eval();score,_,_=validation(model,val,val_ids);row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_pixel_ap=score,elapsed_seconds=time.perf_counter()-start);history.append(row)
        if score>best+1e-4:
            best=score;stale=0;torch.save(dict(model=model.state_dict(),epoch=epoch+1),ROOT/'checkpoints/forecaster_best.pt')
        else:stale+=1
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,best=best,stale=stale),latest)
        save(ROOT/'results/forecaster_history.json',history);update_status('forecast training',f'Epoch{epoch+1}; validation AP{score:.5f}',original_training_maps=len(ids),history_file='results/forecaster_history.json');print('forecaster epoch',epoch+1,'AP',score,flush=True)
        if stale>=5 or time.perf_counter()-start>2700:break
    save(ROOT/'results/forecaster_training.json',dict(training_maps=len(ids),validation_maps=len(val_ids),parameters=sum(q.numel() for q in model.parameters()),history=history,seconds=time.perf_counter()-start,best_epoch=torch.load(ROOT/'checkpoints/forecaster_best.pt',weights_only=False)['epoch'],best_validation_ap=best,max_epochs=max_epochs,early_stopping_patience=5,objective='weighted BCE10 +.3Dice; newly active positive weight1.25',architecture='77k approximate parameters;15input U-Net with extra dilated residual bottleneck context; exact count recorded',warm_started_from='pilot forecaster; only previously fitted original maps remain in final forecaster fitting role'))

def calibrate():
    if (ROOT/'results/calibration.json').exists():return
    model=load_forecaster();data=FinalData('eval');ids=np.array(read(ROOT/'data/splits.json')['forecast_validation']);_,prob,y=validation(model,data,ids);valid=y>=0;pp=prob[valid];tt=(y[valid]>0).astype(np.float32);rng=np.random.default_rng(5122);ii=rng.choice(len(pp),min(500000,len(pp)),replace=False)
    z=torch.from_numpy(np.log(np.clip(pp[ii],1e-6,1-1e-6)/(1-np.clip(pp[ii],1e-6,1-1e-6))).astype(np.float32));target=torch.from_numpy(tt[ii]);s=torch.tensor(0.,requires_grad=True);b=torch.tensor(0.,requires_grad=True);opt=torch.optim.Adam([s,b],lr=.05)
    for _ in range(100):opt.zero_grad();loss=F.binary_cross_entropy_with_logits(z*s.exp()+b,target);loss.backward();opt.step()
    a=float(s.exp());bias=float(b);q=1/(1+np.exp(np.clip(-(np.log(np.clip(prob,1e-6,1-1e-6)/(1-np.clip(prob,1e-6,1-1e-6)))*a+bias),-60,60)))
    grid=np.arange(.05,.81,.05);scores=[p.ratios(p.confusion(y,q,valid,t))['iou'] or 0 for t in grid]
    save(ROOT/'results/calibration.json',dict(scale=a,bias=bias,threshold=float(grid[np.argmax(scores)]),fit_only='forecaster validation',brier_before=float(((pp-tt)**2).mean()),brier_after=float(((q[valid]-tt)**2).mean()),calibration_guaranteed=False))
if __name__=='__main__':main();calibrate()

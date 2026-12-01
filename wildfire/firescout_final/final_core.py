"""Final models and data contracts. No hidden/next-day fire enters acquisition inputs."""
from pathlib import Path
import sys,json,time,os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parent;PILOT=ROOT.parent/'active_sensing';sys.path.insert(0,str(PILOT))
import common as p
torch.set_num_threads(4)

def save(path,value):p.save(path,value)
def read(path):return p.read(path)
def deadline():
    path=ROOT/'compute_budget.json'
    if path.exists() and time.time()>read(path)['deadline']:raise TimeoutError('Bounded final training window ended. Resume from saved stage checkpoints; see STATUS.md.')
def update_status(stage,detail,**values):
    value=dict(stage=stage,detail=detail,updated_unix=time.time(),pid=os.getpid(),**values);save(ROOT/'current_job.json',value)
    previous=(ROOT/'STATUS.md').read_text(encoding='utf-8') if (ROOT/'STATUS.md').exists() else '# FireScout final development\n'
    marker='\n## Current machine-readable job\n'
    previous=previous.split(marker)[0]
    text=previous+marker+'\n```json\n'+json.dumps(value,indent=2)+'\n```\n\nResume: `& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final/scripts/train_all.py --resume-hours 2`\n'
    (ROOT/'STATUS.md').write_text(text,encoding='utf-8')

class FinalData:
    def __init__(self,split):
        folder=ROOT/'data' if split=='train' else PILOT/'data'
        if split=='test' and (PILOT/'data_samples.npz').exists():
            samples=p.public_samples();self.env=samples['env'];self.current=samples['current'];self.target=samples['target']
        else:
            self.env=np.load(folder/(split+'_env.npy'),mmap_mode='r');self.current=np.load(folder/(split+'_current.npy'),mmap_mode='r');self.target=np.load(folder/(split+'_target.npy'),mmap_mode='r')
        stats=read(ROOT/'data/normalization.json');self.mean=np.array(stats['mean'],np.float32)[:,None,None];self.std=np.array(stats['std'],np.float32)[:,None,None];self.low=np.array(stats['low'],np.float32)[:,None,None];self.high=np.array(stats['high'],np.float32)[:,None,None]
    def environmental(self,ids):
        raw=np.array(self.env[ids],copy=True);direction=raw[:,1].copy();valid=np.isfinite(direction)&(direction>=0)&(direction<=360)
        raw[:,1]=np.where(valid,direction,np.nan);raw[:,3:5]=np.where(raw[:,3:5]==0,np.nan,raw[:,3:5])
        z=np.nan_to_num((np.clip(raw,self.low,self.high)-self.mean)/self.std,nan=0,posinf=0,neginf=0).clip(-6,6)
        angle=np.deg2rad(np.where(valid,direction,0));c=np.where(valid,np.cos(angle),0);s=np.where(valid,np.sin(angle),0)
        return np.concatenate([z,c[:,None],s[:,None]],1).astype(np.float32)
    def input(self,ids,hidden):
        ids=np.atleast_1d(ids);current=np.asarray(self.current[ids]);valid=(current>=0)&~hidden
        return np.concatenate([self.environmental(ids),((current>0)&valid)[:,None],valid[:,None]],1).astype(np.float32)

class StrongForecaster(p.Forecaster):
    def __init__(self):
        super().__init__();self.e1.net[0]=nn.Conv2d(15,12,3,padding=1)
        self.context=nn.Sequential(nn.Conv2d(32,48,3,padding=2,dilation=2),nn.GroupNorm(4,48),nn.ReLU(),nn.Conv2d(48,32,3,padding=4,dilation=4))
        nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.avg_pool2d(a,2));c=self.b(F.avg_pool2d(b,2));c=c+self.context(c)
        d=self.d2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        return self.out(self.d1(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))[:,0]

def initialize_forecaster():
    model=StrongForecaster();old=torch.load(PILOT/'forecaster_best.pt',map_location='cpu',weights_only=False)['model'];state=model.state_dict()
    for key,value in old.items():
        if key!='e1.net.0.weight':state[key]=value
    weights=torch.zeros_like(state['e1.net.0.weight']);oldnorm=read(PILOT/'normalization.json');newnorm=read(ROOT/'data/normalization.json')
    for c in range(11):weights[:,c]=old['e1.net.0.weight'][:,c]*(newnorm['std'][c]/oldnorm['std'][c])
    weights[:,13]=old['e1.net.0.weight'][:,11];weights[:,14]=old['e1.net.0.weight'][:,12]
    correction=torch.zeros_like(state['e1.net.0.bias'])
    for c in range(11):correction+=old['e1.net.0.weight'][:,c].sum((1,2))*((newnorm['mean'][c]-oldnorm['mean'][c])/oldnorm['std'][c])
    state['e1.net.0.weight']=weights;state['e1.net.0.bias']=old['e1.net.0.bias']+correction;model.load_state_dict(state)
    return model

def load_forecaster():
    model=StrongForecaster();model.load_state_dict(torch.load(ROOT/'checkpoints/forecaster_best.pt',map_location='cpu',weights_only=False)['model']);return model.eval()
def predict(model,x,calibrated=True):
    a,b=(1.,0.)
    if calibrated and (ROOT/'results/calibration.json').exists():c=read(ROOT/'results/calibration.json');a,b=c['scale'],c['bias']
    pp=[]
    with torch.inference_mode():
        for start in range(0,len(x),32):pp.append(torch.sigmoid(model(torch.from_numpy(x[start:start+32]))*a+b).numpy())
    return np.concatenate(pp)

def spatial_input(x,prob,eligible):
    """21observable channels:15forecast inputs, probability, entropy, distance, x/y, eligibility."""
    visible=(x[13]>0)&(x[14]>0);dist=distance_transform_edt(~visible)/91 if visible.any() else np.ones((64,64))
    entropy=-(prob*np.log2(np.clip(prob,1e-8,1))+(1-prob)*np.log2(np.clip(1-prob,1e-8,1)))
    yy,xx=np.mgrid[:64,:64];return np.concatenate([x,prob[None],entropy[None],dist[None],(xx/31.5-1)[None],(yy/31.5-1)[None],eligible[None]]).astype(np.float32)

class SpatialUtility(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(nn.Conv2d(21,24,3,padding=1),nn.GroupNorm(4,24),nn.ReLU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.ReLU(),
            nn.Conv2d(32,48,3,padding=2,dilation=2),nn.GroupNorm(4,48),nn.ReLU(),
            nn.Conv2d(48,48,3,stride=2,padding=1),nn.GroupNorm(4,48),nn.ReLU(),
            nn.Conv2d(48,64,3,padding=2,dilation=2),nn.GroupNorm(4,64),nn.ReLU())
        self.head=nn.Sequential(nn.Conv2d(128,32,1),nn.ReLU(),nn.Conv2d(32,1,1))
    def forward(self,x):
        encoded=self.encoder(x);local=F.adaptive_avg_pool2d(encoded,(8,8));global_context=encoded.mean((-1,-2),keepdim=True).expand(-1,-1,8,8)
        return self.head(torch.cat([local,global_context],1))[:,0]

def load_spatial():
    model=SpatialUtility();model.load_state_dict(torch.load(ROOT/'checkpoints/spatial_best.pt',map_location='cpu',weights_only=False)['model']);return model.eval()

class FinalBundle:
    name='Final spatial model';obs_channel=13;valid_channel=14
    def __init__(self):
        from acquisition import load_utility
        self.model=load_forecaster();self.data=FinalData('test');self.spatial=load_spatial();self.utility=load_utility()
        linear=np.load(ROOT/'checkpoints/linear_utility.npz');self.linear=lambda f:((f-linear['mean'])/linear['std'])@linear['coef']+linear['intercept']
        self.threshold=read(ROOT/'results/calibration.json')['threshold'];self.test_ids=read(PILOT/'splits.json')['test'];self.pilot_data=p.Data('test')
    def input(self,index,hidden):return self.data.input([index],hidden[None])
    def predict(self,x):return predict(self.model,x)
    def pooled(self,index,x,prob,eligible):return p.candidate_features(x[0,:11],x[0,13],x[0,14]>0,prob,eligible,np.asarray(self.data.env[index,1]))
    def spatial_scores(self,index,x,prob,eligible,blocks,features):
        frame=spatial_input(x[0],prob,eligible).astype(np.float16).astype(np.float32)
        with torch.inference_mode():return self.spatial(torch.from_numpy(frame)[None])[0].numpy().ravel()[blocks]
    def pilot_scores(self,index,x,prob,eligible):
        f,_=p.candidate_features(self.pilot_data.environmental([index])[0],x[0,13],x[0,14]>0,prob,eligible,np.asarray(self.pilot_data.env[index,1]));return self.utility(f)

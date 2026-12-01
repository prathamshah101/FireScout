"""FireScout: mask-aware forecasts, controlled observations, leakage-safe candidate features."""
from pathlib import Path
import os,json,time,hashlib
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter,distance_transform_edt,binary_dilation,binary_erosion
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parent;WILD=HERE.parent
ENV=['elevation','th','vs','tmmn','tmmx','sph','pr','pdsi','NDVI','population','erc']
torch.set_num_threads(4)

def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def budget(reserve=0):
    p=HERE/'budget.json'
    if p.exists() and time.time()+reserve>read(p)['deadline']:
        raise TimeoutError('FireScout compute budget reached; checkpoints/caches saved. See README resume command.')
def remaining():return read(HERE/'budget.json')['deadline']-time.time() if (HERE/'budget.json').exists() else 3600


class SampleArray:
    def __init__(self, values, ids):
        self.values=values; self.lookup={int(v):i for i,v in enumerate(ids)}
    def __getitem__(self, index):
        if isinstance(index,tuple):return self[index[0]][index[1:]]
        if np.isscalar(index):return self.values[self.lookup[int(index)]]
        return self.values[[self.lookup[int(v)] for v in index]]

def public_samples():
    with np.load(HERE/'data_samples.npz') as archive:
        return {k:SampleArray(archive[k],archive['ids']) for k in ['env','current','target']}

class Data:
    def __init__(self,split):
        if split=='test' and (HERE/'data_samples.npz').exists():
            samples=public_samples();self.env=samples['env'];self.current=samples['current'];self.target=samples['target']
        else:
            self.env=np.load(HERE/'data'/(split+'_env.npy'),mmap_mode='r')
            self.current=np.load(HERE/'data'/(split+'_current.npy'),mmap_mode='r')
            self.target=np.load(HERE/'data'/(split+'_target.npy'),mmap_mode='r')
        norm=read(HERE/'normalization.json');self.mean=np.array(norm['mean'],np.float32)[:,None,None];self.std=np.array(norm['std'],np.float32)[:,None,None]
    def environmental(self,ids):
        a=np.array(self.env[ids],copy=True);a[:,3:5]=np.where(a[:,3:5]==0,np.nan,a[:,3:5])
        return np.nan_to_num((a-self.mean)/self.std,nan=0,posinf=0,neginf=0).clip(-8,8).astype(np.float32)
    def input(self,ids,hidden):
        ids=np.atleast_1d(ids);c=np.asarray(self.current[ids]);valid=(c>=0)&~np.asarray(hidden)
        return np.concatenate([self.environmental(ids),(c>0)[:,None]*valid[:,None],valid[:,None]],axis=1).astype(np.float32)

def obstruction(kind,fraction,seed,current=None):
    rng=np.random.default_rng(seed);yy,xx=np.mgrid[:64,:64];count=int(round(fraction*4096))
    if count==0:return np.zeros((64,64),bool)
    if count==4096:return np.ones((64,64),bool)
    if kind=='regional':
        z=xx if rng.random()<.5 else yy;score=z*(1 if rng.random()<.5 else -1)+rng.random((64,64))*.01
    elif kind=='multiple':
        score=np.full((64,64),-1e9)
        for cy,cx in [(16,16),(16,48),(48,16),(48,48)]:
            score=np.maximum(score,-((yy-cy-rng.uniform(-4,4))**2+(xx-cx-rng.uniform(-4,4))**2))
        score+=gaussian_filter(rng.normal(size=(64,64)),2)*35
        score[(xx%32==31)|(yy%32==31)]-=1e5
    elif kind=='front':
        fire=(current>0);front=binary_dilation(fire)^binary_erosion(fire)
        if not front.any():return obstruction('cloud',fraction,seed)
        score=-distance_transform_edt(~front)+rng.random((64,64))*.05
    else:
        cy,cx=rng.uniform(15,49,2);score=-((yy-cy)**2+(xx-cx)**2)+gaussian_filter(rng.normal(size=(64,64)),4)*450
    order=np.argsort(score.ravel());mask=np.zeros(4096,bool);mask[order[-count:]]=True;return mask.reshape(64,64)

def scenario(index,number,split='train'):
    kinds=['cloud','multiple','regional'];fractions=[.25,.5,.75]
    return dict(index=int(index),number=int(number),kind=kinds[(int(index)+number)%3],fraction=fractions[number%3],
                seed=51220000+int(index)*101+number*17+(1000000 if split=='eval' else 2000000 if split=='test' else 0))

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())
    def forward(self,x):return self.net(x)
class Forecaster(nn.Module):
    def __init__(self):
        super().__init__();self.e1=Block(13,12);self.e2=Block(12,24);self.b=Block(24,32);self.d2=Block(56,24);self.d1=Block(36,12);self.out=nn.Conv2d(12,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.avg_pool2d(a,2));c=self.b(F.avg_pool2d(b,2))
        d=self.d2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        return self.out(self.d1(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))[:,0]
def load_forecaster():
    ck=torch.load(HERE/'forecaster_best.pt',map_location='cpu',weights_only=False);m=Forecaster();m.load_state_dict(ck['model']);return m.eval()
def predict(model,inputs,calibrated=True):
    result=[];a,b=(read(HERE/'calibration.json')['scale'],read(HERE/'calibration.json')['bias']) if calibrated and (HERE/'calibration.json').exists() else (1.,0.)
    with torch.inference_mode():
        for i in range(0,len(inputs),32):result.append(torch.sigmoid(model(torch.from_numpy(inputs[i:i+32]))*a+b).numpy())
    return np.concatenate(result)

def ap(y,p,valid=None):
    valid=(y>=0) if valid is None else valid&(y>=0);t=y[valid]>0
    return float(average_precision_score(t,p[valid])) if t.any() else None
def confusion(y,p,mask,threshold):
    t=(y>0)&mask;b=(p>=threshold)&mask;tp=int((t&b).sum());fp=int((~t&b&mask).sum());fn=int((t&~b).sum())
    return [tp,fp,fn]
def ratios(c):
    t,p,n=c;return dict(iou=t/(t+p+n) if t+p+n else None,precision=t/(t+p) if t+p else None,recall=t/(t+n) if t+n else None,tp=t,fp=p,fn=n)
def balanced_loss(y,prob):
    p=np.clip(prob,1e-6,1-1e-6);pos=y>0;neg=y==0
    values=[]
    if pos.any():values.append(float(-np.log(p[...,pos]).mean(-1)) if prob.ndim==2 else -np.log(p[:,pos]).mean(1))
    if neg.any():values.append(float(-np.log1p(-p[...,neg]).mean(-1)) if prob.ndim==2 else -np.log1p(-p[:,neg]).mean(1))
    return sum(values)/len(values) if values else (np.zeros(len(prob)) if prob.ndim==3 else 0.)

FEATURE_NAMES=[f'{v}_{s}' for s in ['mean','std'] for v in ENV]+['observed_fire','valid_fraction','risk','risk_max','risk_std','entropy','entropy_std','distance','distance_min','cx','cy','global_fire','global_missing','wind_cos','wind_sin','wind_alignment','recoverable_fraction']
def candidate_features(environment,partial,valid,prob,recoverable,wind_degrees):
    """Signature deliberately excludes hidden fire and tomorrow's target. No leakage."""
    visible=(partial>0)&valid;dist=distance_transform_edt(~visible) if visible.any() else np.full((64,64),91.)
    entropy=-(prob*np.log2(np.clip(prob,1e-8,1))+(1-prob)*np.log2(np.clip(1-prob,1e-8,1)))
    locations=np.argwhere(visible);centroid=locations.mean(0) if len(locations) else np.array([31.5,31.5])
    feats=[];ids=[]
    for block in range(64):
        yy,xx=divmod(block,8);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));h=recoverable[sl]
        if not h.any():continue
        env=environment[(slice(None),)+sl];p=prob[sl];e=entropy[sl];d=dist[sl]
        angle=np.deg2rad(np.nan_to_num(wind_degrees[sl],nan=0));wx=np.cos(angle).mean();wy=np.sin(angle).mean()
        dy,dx=np.array([yy*8+3.5,xx*8+3.5])-centroid;norm=max(np.hypot(dx,dy),1)
        feat=list(env.mean((1,2)))+list(env.std((1,2)))+[float(visible[sl].mean()),float(valid[sl].mean()),float(p[h].mean()),float(p[h].max()),float(p[h].std()),float(e[h].mean()),float(e[h].std()),float(d[h].mean()/91),float(d[h].min()/91),(xx+0.5)/8,(yy+0.5)/8,float(visible.mean()),float((~valid).mean()),float(wx),float(wy),float((wx*dx+wy*dy)/norm),float(h.mean())]
        assert len(feat)==len(FEATURE_NAMES);feats.append(feat);ids.append(block)
    return np.asarray(feats,np.float32),np.asarray(ids,int)

def reveal_mask(recoverable,blocks,budget_fraction,seed):
    target=int(round(recoverable.sum()*budget_fraction));selected=np.zeros((64,64),bool);rng=np.random.default_rng(seed)
    for block in blocks:
        yy,xx=divmod(int(block),8);coords=np.argwhere(recoverable[yy*8:yy*8+8,xx*8:xx*8+8])+[yy*8,xx*8]
        coords=coords[rng.permutation(len(coords))];take=min(target-int(selected.sum()),len(coords))
        if take>0:selected[coords[:take,0],coords[:take,1]]=True
        if selected.sum()==target:break
    assert selected.sum()==target and not (selected&~recoverable).any()
    return selected

def candidates(model,data,index,scen,record_metrics=True):
    current=np.asarray(data.current[index]);target=np.asarray(data.target[index]);hidden=obstruction(scen['kind'],scen['fraction'],scen['seed'],current)
    if scen.get('pre_reveal',0):
        recoverable=hidden&(current>=0);rng=np.random.default_rng(scen['seed']+701);order=rng.permutation(64)
        hidden=hidden&~reveal_mask(recoverable,order,scen['pre_reveal'],scen['seed']+99)
    recoverable=hidden&(current>=0);x=data.input([index],hidden[None]);p=predict(model,x)[0]
    f,ids=candidate_features(x[0,:11],x[0,11],x[0,12]>0,p,recoverable,np.asarray(data.env[index,1]))
    changed=np.repeat(x,len(ids),axis=0)
    for i,block in enumerate(ids):
        yy,xx=divmod(int(block),8);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));known=(current[sl]>=0)
        changed[i,11][sl]=np.where(known,current[sl]>0,0);changed[i,12][sl]=known
    q=predict(model,changed);utilities=balanced_loss(target,p)-balanced_loss(target,q)
    initial_ap=ap(target,p);delta_ap=np.array([ap(target,z)-initial_ap if initial_ap is not None else np.nan for z in q],np.float32)
    threshold=read(HERE/'calibration.json')['threshold'];known=target>=0;growth=known&(current==0)
    def score(z,mask,name):return ratios(confusion(target,z,mask,threshold))[name] or 0.
    initial_iou=score(p,known,'iou');initial_new=score(p,growth,'iou');initial_recall=score(p,growth,'recall')
    delta_iou=np.array([score(z,known,'iou')-initial_iou for z in q],np.float32)
    delta_new=np.array([score(z,growth,'iou')-initial_new for z in q],np.float32)
    delta_new_recall=np.array([score(z,growth,'recall')-initial_recall for z in q],np.float32)
    return dict(x=x,prob=p,features=f,blocks=ids,utility=utilities.astype(np.float32),delta_ap=delta_ap,
                delta_iou=delta_iou,delta_new_iou=delta_new,delta_new_recall=delta_new_recall,
                hidden=hidden,recoverable=recoverable,updated=q,scenario=scen)

class UtilityNet(nn.Module):
    def __init__(self,n=len(FEATURE_NAMES)):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)

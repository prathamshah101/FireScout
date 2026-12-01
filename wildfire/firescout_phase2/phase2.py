"""Phase 2 only: frozen final forecaster, cached labels, grouped residual acquisition."""
from pathlib import Path
import sys,time,json,hashlib
ROOT=Path(__file__).resolve().parent;FINAL=ROOT.parent/'firescout_final';sys.path.insert(0,str(FINAL))
import final_core as f
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
p=f.p;save=f.save;read=f.read
torch.set_num_threads(4)
BUDGETS=[.05,.1,.2,.3]

def status(stage,**extra):
    value=dict(stage=stage,updated_unix=time.time(),**extra);save(ROOT/'current_job.json',value)
    (ROOT/'STATUS.md').write_text('# FireScout Phase 2\n\n'+json.dumps(value,indent=2)+'\n\nResume from exploration root:\n```powershell\n& ./.venv/Scripts/python.exe -u ./wildfire/firescout_phase2/scripts/run.py\n```\nAll completed stages and per-map evaluation caches are reused. No dashboard or Phase 1 artifact is modified.\n',encoding='utf8')

def deadline():
    if (ROOT/'budget.json').exists() and time.time()>read(ROOT/'budget.json')['deadline']:raise TimeoutError('Phase 2 bounded window expired; progress saved. See README.md for independent resume.')

def arrays(split):
    folder=FINAL/'data/flat'/split
    return {n:np.load(folder/f'{n}.npy',mmap_mode='r') for n in ['input','features','utility','ap_delta','eligible','map_id']}

def targets(data,scale):
    u=np.nan_to_num(np.array(data['utility']))/float(scale['loss_std']);ap=np.array(data['ap_delta']);a=np.nan_to_num(ap)/float(scale['ap_std'])
    return np.where(np.isfinite(ap),.7*a+.3*u,u).astype(np.float32),np.where(np.isfinite(ap),a,u).astype(np.float32)

class Correction(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=f.SpatialUtility().encoder
        self.head=nn.Sequential(nn.Conv2d(168,32,1),nn.ReLU(),nn.Conv2d(32,1,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,features,base):
        enc=self.encoder(x);local=F.adaptive_avg_pool2d(enc,(8,8));glob=enc.mean((-1,-2),keepdim=True).expand(-1,-1,8,8)
        feat=features.transpose(1,2).reshape(-1,39,8,8);b=base.reshape(-1,1,8,8)
        delta=self.head(torch.cat([local,glob,feat,b],1)).flatten(1)
        return base+delta,delta

def pair_loss(score,truth,valid):
    # 64 sampled pairs per state, vectorized; exclude near-ties (<0.05 SD).
    batch,width=score.shape;left=torch.randint(width,(batch,64));right=torch.randint(width,(batch,64));row=torch.arange(batch)[:,None]
    difference=truth[row,left]-truth[row,right];mask=valid[row,left]&valid[row,right]&(difference.abs()>.05)
    weight=difference.abs().clamp_max(3)*mask;loss=F.softplus(-(score[row,left]-score[row,right])*difference.sign())
    return (loss*weight).sum()/weight.sum().clamp_min(1)

def linear_score(features,norm):return ((features-norm['mean'])/norm['std'])@norm['coef']+norm['intercept']

def conventional_values(name,x,prob,eligible,seed):
    """Only the work a conventional strategy needs; do not charge it39feature extraction."""
    reduce=lambda a:a.reshape(8,8,8,8).sum(axis=(1,3)).ravel()
    count=reduce(eligible);valid=count>0;risk=reduce(prob*eligible)/count.clip(1)
    if not valid.any():return np.zeros(64,np.float32)
    if name=='random':return np.random.default_rng(seed).random(64)
    if name=='risk':return risk
    if name=='proximity':
        visible=(x[13]>0)&(x[14]>0)
        if not visible.any():return risk
        distance=f.distance_transform_edt(~visible);return -np.where(eligible,distance,np.inf).reshape(8,8,8,8).min(axis=(1,3)).ravel()/91
    entropy=-(prob*np.log2(prob.clip(1e-8,1))+(1-prob)*np.log2((1-prob).clip(1e-8,1)));uncertainty=reduce(entropy*eligible)/count.clip(1)
    if name=='uncertainty':return uncertainty
    norm=lambda z:(z-z[valid].min())/max(float(np.ptp(z[valid])),1e-8)
    return .5*norm(risk)+.5*norm(uncertainty)

def load_model(name):
    if name=='linear':return np.load(FINAL/'checkpoints/linear_utility.npz'),None
    if name.startswith('linear_'):return np.load(ROOT/'data'/f'norm_{name.split("_")[1]}.npz'),None
    if name=='spatial':return f.load_spatial(),None
    if name=='mlp':
        ck=torch.load(FINAL/'checkpoints/pooled_best.pt',map_location='cpu',weights_only=False);m=p.UtilityNet();m.load_state_dict(ck['model']);return m.eval(),ck
    ck=torch.load(ROOT/'checkpoints'/f'{name}_best.pt',map_location='cpu',weights_only=False)
    if not name.startswith('spatial_rank'):ck['normalizer']=dict(np.load(ROOT/'data'/f'norm_{ck["fraction"]}.npz'))
    m=f.SpatialUtility() if name.startswith('spatial_rank') else Correction();m.load_state_dict(ck['model']);return m.eval(),ck

def scores(name,x,features,base=None,loaded=None):
    model,ck=loaded or load_model(name)
    if name.startswith('linear'):return linear_score(features,model)
    with torch.inference_mode():
        if name=='mlp':return model(torch.from_numpy((features-ck['mean'])/ck['std'])).numpy().reshape(-1,64)
        xx=torch.from_numpy(np.asarray(x,dtype=np.float32))
        if name=='spatial' or name.startswith('spatial_rank'):return model(xx).numpy().reshape(-1,64)
        norm=ck['normalizer'];normalized=(features-norm['mean'])/norm['std'];baseline=linear_score(features,norm) if base is None else base
        return model(xx,torch.from_numpy(normalized.astype(np.float32)),torch.from_numpy(np.asarray(baseline,np.float32)))[0].numpy()

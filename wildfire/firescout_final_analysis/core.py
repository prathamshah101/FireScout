"""Read-only model/data access and final-analysis contracts. No training entry points."""
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parent;WILD=ROOT.parent;P2=WILD/'firescout_phase2';FINAL=WILD/'firescout_final'
sys.path.insert(0,str(P2));sys.path.insert(0,str(FINAL))
import phase2 as q
f=q.f;p=q.p;np=q.np;torch=q.torch
import pandas as pd
import importlib.util
spec=importlib.util.spec_from_file_location('final_analysis_phase2_evaluator',P2/'scripts/evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
from threadpoolctl import threadpool_limits
_threads=threadpool_limits(limits=4)
METHODS=['random','proximity','uncertainty','linear','spatial']
LABELS=dict(random='Random',proximity='Proximity',uncertainty='Uncertainty',linear='Linear utility',spatial='Spatial CNN',none='Initial forecast',full='Full recoverable information',oracle='Retrospective oracle')
COLORS=dict(random='#8a94a3',proximity='#9b6ac8',uncertainty='#ec9635',linear='#3679c3',spatial='#099b86',none='#343e50',full='#cc5277')
VIS=['0%','(0,25%]','(25,50%]','(50,75%]','(75,100%)','100%','No recorded fire']
SIZE=['Very small: 1–5','Small: 6–20','Medium: 21–100','Large: >100','No recorded fire']
TOL=1e-6;REPS=300

def save(path,value):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    p.save(path,clean(value))
read=p.read
def stage(name,**extra):
    save(ROOT/'results/current_job.json',dict(stage=name,updated_unix=time.time(),**extra));(ROOT/'STATUS.md').write_text('# FireScout final analysis\n\nCurrent stage: '+name+'\n\n'+json.dumps(extra,indent=2)+'\n\nResume from exploration root:\n```powershell\n& ./.venv/Scripts/python.exe -u ./wildfire/firescout_final_analysis/scripts/run.py\n```\nNo training, checkpoint changes, dataset downloads or training-label generation. Completed stage markers are reused.\n',encoding='utf8')
def deadline():
    if (ROOT/'results/budget.json').exists() and time.time()>read(ROOT/'results/budget.json')['deadline']:raise TimeoutError('Analysis time budget reached; saved stage caches can resume.')
def visibility(n,v):return VIS[6] if n==0 else VIS[0] if v==0 else VIS[5] if v==n else VIS[1] if v/n<=.25 else VIS[2] if v/n<=.5 else VIS[3] if v/n<=.75 else VIS[4]
def size(n):return SIZE[4] if n==0 else SIZE[0] if n<=5 else SIZE[1] if n<=20 else SIZE[2] if n<=100 else SIZE[3]
def cached_rows():return pd.read_csv(P2/'results/per_scenario_metrics.csv')
def ap_hist(pos,neg):
    pos=np.asarray(pos);neg=np.asarray(neg);tp=np.cumsum(pos[...,::-1],axis=-1,dtype=np.float64);fp=np.cumsum(neg[...,::-1],axis=-1,dtype=np.float64);den=pos.sum(axis=-1)
    return np.divide((np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)*pos[...,::-1]).sum(axis=-1),den,out=np.full(np.shape(den),np.nan),where=den>0)
def hist(y,prob):
    valid=y>=0;bits=np.clip(prob[valid],0,1).astype(np.float16).view(np.uint16);positive=y[valid]>0
    return np.stack([np.bincount(bits[positive],minlength=15361),np.bincount(bits[~positive],minlength=15361)]).astype(np.uint16)
def checkpoint_paths():
    return list((FINAL/'checkpoints').glob('*best.pt'))+[FINAL/'checkpoints/linear_utility.npz']+list((P2/'checkpoints').glob('*best.pt'))
def fingerprint():return {str(path.relative_to(WILD)):dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in checkpoint_paths()}

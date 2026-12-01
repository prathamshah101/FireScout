"""Real-data presentation engine with a preserved pilot fallback."""
from pathlib import Path
import sys,time,json
import numpy as np
ROOT=Path(__file__).resolve().parent;PILOT=ROOT.parent/'active_sensing'
sys.path.insert(0,str(PILOT))
import common as p
from acquisition import load_utility
from evaluate import model_functions

class PilotBundle:
    name='Preserved pilot';obs_channel=11;valid_channel=12
    def __init__(self):
        self.model=p.load_forecaster();self.data=p.Data('test');self.utility,self.linear=model_functions()
        self.threshold=p.read(PILOT/'calibration.json')['threshold'];self.test_ids=p.read(PILOT/'splits.json')['test']
    def input(self,index,hidden):return self.data.input([index],hidden[None])
    def predict(self,x):return p.predict(self.model,x)
    def pooled(self,index,x,prob,eligible):return p.candidate_features(x[0,:11],x[0,self.obs_channel],x[0,self.valid_channel]>0,prob,eligible,np.asarray(self.data.env[index,1]))
    def spatial_scores(self,index,x,prob,eligible,blocks,features):return self.utility(features)

def load_bundle(name='pilot'):
    if name=='final':
        from final_core import FinalBundle
        return FinalBundle()
    return PilotBundle()

def build_state(bundle,index,pattern,missing,seed):
    current=np.asarray(bundle.data.current[index]);target=np.asarray(bundle.data.target[index]);h=p.obstruction(pattern,missing,seed,current)
    eligible=h&(current>=0);x=bundle.input(index,h);t=time.perf_counter();prob=bundle.predict(x)[0];shared=time.perf_counter()-t
    features,blocks=bundle.pooled(index,x,prob,eligible) if eligible.any() else (np.empty((0,len(p.FEATURE_NAMES)),np.float32),np.empty(0,int))
    return dict(index=index,current=current,target=target,hidden=h,eligible=eligible,x=x,prob=prob,features=features,blocks=blocks,seed=seed,shared_forecast_seconds=shared)

def observe(bundle,state,strategies,budget):
    results={};f=state['features'];ids=state['blocks'];i=p.FEATURE_NAMES.index
    for name in strategies:
        allowed={'Random','Uncertainty','Risk','Proximity','Linear utility','Pilot utility','Pilot pooled MLP','Learned utility','Spatial CNN utility'}
        if name not in allowed:raise ValueError('Unknown acquisition strategy: '+name)
        begin=time.perf_counter()
        if not len(ids):score=np.empty(0)
        elif name=='Random':score=np.random.default_rng(state['seed']).random(64)[ids]
        elif name=='Uncertainty':score=f[:,i('entropy')]
        elif name=='Risk':score=f[:,i('risk')]
        elif name=='Proximity':score=-f[:,i('distance_min')] if f[0,i('global_fire')]>0 else f[:,i('risk')]
        elif name=='Linear utility':score=bundle.linear(f)
        elif name in ['Pilot utility','Pilot pooled MLP']:score=bundle.pilot_scores(state['index'],state['x'],state['prob'],state['eligible']) if hasattr(bundle,'pilot_scores') else bundle.utility(f)
        else:score=bundle.spatial_scores(state['index'],state['x'],state['prob'],state['eligible'],ids,f)
        order=ids[np.argsort(-score,kind='stable')] if len(ids) else []
        selected=p.reveal_mask(state['eligible'],order,budget,state['seed']+11)
        overhead=time.perf_counter()-begin;x=state['x'].copy();x[0,bundle.obs_channel,selected]=state['current'][selected]>0;x[0,bundle.valid_channel,selected]=1
        t=time.perf_counter();updated=bundle.predict(x)[0];forecast=time.perf_counter()-t
        priority=np.full(64,np.nan);priority[ids]=score
        results[name]=dict(updated=updated,selected=selected,priority=priority.reshape(8,8),ap=p.ap(state['target'],updated),
            iou=p.ratios(p.confusion(state['target'],updated,state['target']>=0,bundle.threshold))['iou'],acquisition_seconds=overhead,
            update_forecast_seconds=forecast,cost=int(selected.sum()),map_cost=float(selected.mean()))
    assert len({v['cost'] for v in results.values()})==1
    return results

def error_map(y,prob,threshold):
    rgb=np.zeros((64,64,3));valid=y>=0;t=y>0;b=prob>=threshold;rgb[~valid]=.4
    rgb[t&b&valid]=[.15,.8,.5];rgb[~t&b&valid]=[1,.6,.1];rgb[t&~b&valid]=[.95,.15,.5];return rgb

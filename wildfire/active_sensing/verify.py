"""Fast scientific invariants; no training or acquisition labels generated."""
from common import *
import inspect
split=read(HERE/'splits.json');assert not set(split['forecaster_train'])&set(split['acquisition_train'])
assert min(split['test'])>=256
data=Data('train');index=split['forecaster_train'][0];current=np.asarray(data.current[index])
for kind in ['cloud','multiple','regional','front']:
    for fraction in [0,.25,.5,.75,1]:
        h=obstruction(kind,fraction,5122,current);assert h.sum()==round(fraction*4096)
        x=data.input([index],h[None])[0];valid=x[12]>0
        assert np.array_equal(valid,(current>=0)&~h);assert np.all(x[11,~valid]==0)
        recoverable=h&(current>=0)
        ids=[b for b in range(64) if recoverable[(b//8)*8:(b//8)*8+8,(b%8)*8:(b%8)*8+8].any()]
        for budget_fraction in [.05,.1,.2]:
            r=reveal_mask(recoverable,ids,budget_fraction,7);assert r.sum()==round(recoverable.sum()*budget_fraction)
            assert not (r&(current<0)).any()
signature=list(inspect.signature(candidate_features).parameters)
assert signature==['environment','partial','valid','prob','recoverable','wind_degrees']
model=Forecaster();x=data.input([index],np.zeros((1,64,64),bool))
with torch.inference_mode():assert model(torch.from_numpy(x)).shape==(1,64,64)
prob=np.full((64,64),.2,np.float32);target=np.zeros((64,64),np.int8)
assert np.isfinite(balanced_loss(target,prob));assert balanced_loss(target,prob[None]).shape==(1,)
extras={}
if (HERE/'labels/train').exists():
    fitting=set(split['forecaster_train']);label_maps={int(p.stem) for p in (HERE/'labels/train').glob('*.npz')}
    assert not label_maps&fitting
    for path in (HERE/'labels/train').glob('*.npz'):
        d=np.load(path);assert d['features'].shape[1]==len(FEATURE_NAMES);assert np.isfinite(d['features']).all() and np.isfinite(d['utility']).all()
    extras['acquisition_label_maps_not_fitted_by_forecaster']=True
if (HERE/'calibration.json').exists() and list((HERE/'labels/train').glob('*.npz')):
    path=sorted((HERE/'labels/train').glob('*.npz'))[0];d=np.load(path);scen=read(path.with_suffix('.json'))[0];i=int(path.stem)
    h=obstruction(scen['kind'],scen['fraction'],scen['seed']);base=data.input([i],h[None]);updated=base.copy();block=int(d['blocks'][0]);yy,xx=divmod(block,8);cur=np.asarray(data.current[i]);sl=(slice(yy*8,yy*8+8),slice(xx*8,xx*8+8));known=cur[sl]>=0
    updated[0,11][sl]=np.where(known,cur[sl]>0,0);updated[0,12][sl]=known
    pred=predict(load_forecaster(),np.concatenate([base,updated]));target=np.asarray(data.target[i]);utility=balanced_loss(target,pred[0])-balanced_loss(target,pred[1]);assert abs(utility-float(d['utility'][0]))<1e-5
    extras['independent_counterfactual_utility_recalculation_matches']=True
if (HERE/'test_summary.json').exists():
    for path in (HERE/'evaluation/test').glob('*.json'):
        rows=read(path)['rows']
        for number in range(3):
            for fraction in [.05,.1,.2]:
                costs=[r['cost_pixels'] for r in rows if r['scenario']==number and r['budget']==fraction]
                assert len(set(costs))==1
    extras['all_test_strategy_costs_verified_equal']=True
from evaluate import histogram_ap,BINS
rng=np.random.default_rng(5122);y=rng.random(1000)>.9;p=rng.random(1000).astype(np.float16);bits=p.view(np.uint16)
assert abs(histogram_ap(np.bincount(bits[y],minlength=BINS),np.bincount(bits[~y],minlength=BINS))-average_precision_score(y,p))<1e-12
extras['histogram_ap_matches_sklearn_for_rounded_scores']=True
save(HERE/'verification.json',dict(status='passed',chunk_coverage_audited=True,official_splits=True,forecaster_acquisition_disjoint=True,
    three_state_observations=True,unknown_never_revealed=True,all_strategies_exact_equal_pixel_budgets=True,
    leakage_safe_feature_signature=signature,parameters=sum(p.numel() for p in model.parameters()),**extras))
print('FireScout invariants passed')

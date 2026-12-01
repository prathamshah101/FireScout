"""Read-only scientific and preservation checks; never refits a model."""
from pathlib import Path
import sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from final_core import *
from engine import load_bundle,build_state,observe

def main():
    manifest=read(ROOT/'data/splits.json');checks={}
    f=set(manifest['forecaster_train']);a=set(manifest['acquisition_train'])
    assert not f&a and len(f)==6000 and len(a)==3000
    assert set(read(PILOT/'splits.json')['forecaster_train'])<=f
    roles=[set(manifest[k]) for k in ['forecast_validation','acquisition_validation','strategy_validation']]
    assert all(not roles[i]&roles[j] for i in range(3) for j in range(i))
    assert not set(manifest['test'])&set(manifest['forbidden_pilot_test_indices'])
    checks['split_roles_and_fresh_test']=True
    preserved=read(ROOT/'PILOT_PRESERVATION.json');bad=[];hashed=0
    for relative,record in preserved['files'].items():
        path=PILOT/relative
        if not path.exists() or path.stat().st_size!=record['bytes']:bad.append(relative);continue
        if 'sha256' in record:
            hashed+=1
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:bad.append(relative)
    assert not bad,bad;checks['pilot_files_preserved']=len(preserved['files']);checks['pilot_hashes_verified']=hashed
    bundle=load_bundle('final' if (ROOT/'dashboard_bundle.json').exists() else 'pilot')
    index=read(ROOT/'data/dashboard_examples.json')[0]['index'];cases=[]
    for missing in [0,.5,1]:
        for pattern in ['cloud','multiple','regional']:
            state=build_state(bundle,index,pattern,missing,5122)
            assert np.isfinite(state['x']).all() and np.isfinite(state['prob']).all()
            assert not state['x'][0,bundle.obs_channel][state['eligible']].any()
            assert not state['x'][0,bundle.valid_channel][state['eligible']].any()
            output=observe(bundle,state,['Random','Uncertainty','Learned utility'],.1)
            for row in output.values():
                assert not (row['selected']&~state['eligible']).any()
                assert row['cost']==min(int(round(state['eligible'].sum()*.1)),int(state['eligible'].sum()))
                assert np.isfinite(row['updated']).all()
            cases.append(dict(missing=missing,pattern=pattern,cost=next(iter(output.values()))['cost']))
    checks['visibility_boundary_cases']=cases
    # Counterfactual hidden labels may affect teacher targets, never deployable inputs.
    data=FinalData('train');i=manifest['acquisition_train'][0];hidden=p.obstruction('cloud',.5,123)
    x=data.input([i],hidden[None]);known=(data.current[i]>=0)&~hidden
    assert np.array_equal(x[0,14]>0,known)
    assert np.array_equal(x[0,13]>0,(data.current[i]>0)&known)
    dummy=np.full((64,64),.25,np.float32);frame=spatial_input(x[0],dummy,hidden&(data.current[i]>=0))
    assert frame.shape==(21,64,64) and np.isfinite(frame).all()
    checks['observable_input_contract']=True
    if (ROOT/'results/final_summary.json').exists():
        selection=read(ROOT/'results/selection.json');directory=ROOT/'results/evaluation/test';files=list(directory.glob('*.json'))
        assert {int(q.stem) for q in files}==set(manifest['test'])
        for path in files:
            rows=read(path)['rows']
            for j in range(3):
                for budget in [.05,.1,.2]:
                    actual=[r['cost_pixels'] for r in rows if r['scenario']==j and r['budget']==budget]
                    assert len(set(actual))==1,(path,j,budget)
        first_test_time=min(q.stat().st_mtime for q in files)
        assert (ROOT/'results/selection.json').stat().st_mtime<=first_test_time
        assert selection['selected_before_final_test']
        teacher=read(ROOT/'data/label_teacher.json')
        assert teacher['sha256']==hashlib.sha256((ROOT/'checkpoints/forecaster_best.pt').read_bytes()).hexdigest()
        checks['complete_fresh_test_and_matched_costs']=len(files)
        checks['selection_precedes_test']=True;checks['teacher_checkpoint_unchanged']=True
    save(ROOT/'results/verification.json',dict(passed=True,checks=checks))
    print('Scientific, boundary and pilot-preservation checks passed',flush=True)
if __name__=='__main__':main()

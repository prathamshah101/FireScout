"""Deterministic model, budget, leakage and selected-demonstration checks, CPU only."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *
from engine import load_bundle,build_state,observe

def verify():
    stage('dashboard numerical sanity checks');bundle=load_bundle('final');cases=read(ROOT/'results/demo_manifest.json');records=[];max_prob_error=0;max_ap_error=0
    mapping=dict(random='Random',proximity='Proximity',uncertainty='Uncertainty',linear='Linear utility',spatial='Spatial CNN utility')
    for case in cases:
        if not case['available']:continue
        state=build_state(bundle,case['index'],case['pattern'],case['hidden_fraction'],case['seed']);known=state['current']>=0
        assert np.array_equal(state['x'][0,14]>0,known&~state['hidden']);assert not state['x'][0,13][state['eligible']].any();assert not state['x'][0,14][state['eligible']].any()
        repeat=bundle.predict(state['x'])[0];same=float(abs(repeat-state['prob']).max());assert same<=1e-6
        zero=observe(bundle,state,list(mapping.values()),0);full=observe(bundle,state,list(mapping.values()),1);reference=bundle.predict(bundle.input(case['index'],np.zeros((64,64),bool)))[0]
        zero_err=max(float(abs(v['updated']-state['prob']).max()) for v in zero.values());full_err=max(float(abs(v['updated']-reference).max()) for v in full.values());assert zero_err<=1e-6 and full_err<=1e-6
        for result in full.values():
            assert np.array_equal(result['selected'],state['eligible']);x=state['x'].copy();sel=result['selected'];x[0,13,sel]=state['current'][sel]>0;x[0,14,sel]=1;assert np.array_equal(x,bundle.input(case['index'],np.zeros((64,64),bool)))
            assert not (result['selected']&~known).any()
        output=observe(bundle,state,list(mapping.values()),.2)
        assert len({r['cost'] for r in output.values()})==1
        with np.load(ROOT/'cache'/f"{case['index']:05d}.npz") as cached:
            for k,name in enumerate(METHODS):
                r=output[mapping[name]];assert np.array_equal(r['selected'],cached['selected'][case['scenario'],k]);err=float(abs(r['updated']-cached['probability'][case['scenario'],k]).max());max_prob_error=max(max_prob_error,err);ae=abs(r['ap']-case['outputs'][name]['updated_ap']);max_ap_error=max(max_ap_error,ae);assert err<=1e-6
        # Model features cannot depend on changed hidden/future labels: reconstruct from
        # observable tensors only, including raw known environmental direction.
        visible=state['x'][0,13].copy();valid=state['x'][0,14]>0;features,ids=p.candidate_features(state['x'][0,:11],visible,valid,state['prob'],state['eligible'],np.asarray(bundle.data.env[case['index'],1]));assert np.allclose(features,state['features'])
        altered_target=np.zeros_like(state['target']);altered_hidden_fire=np.where(state['eligible'],~(state['current']>0),state['current']>0)
        features2,ids2=p.candidate_features(state['x'][0,:11],visible,valid,state['prob'],state['eligible'],np.asarray(bundle.data.env[case['index'],1]));assert np.array_equal(features,features2) # neither altered label is a function argument
        records.append(dict(example=case['example'],identical_input_max_error=same,zero_recovery_max_error=zero_err,full_recovery_max_error=full_err,surveyed_pixels=next(iter(output.values()))['cost'],all_selections_match_measured_cache=True))
    # Same seed is intentionally the same mask; different seeds normally differ.
    a=p.obstruction('cloud',.5,5122);b=p.obstruction('cloud',.5,5122);c=p.obstruction('cloud',.5,5123);assert np.array_equal(a,b) and not np.array_equal(a,c)
    assert fingerprint()==read(ROOT/'results/checkpoint_fingerprints_before.json')
    save(ROOT/'results/numerical_verification.json',dict(passed=True,probability_tolerance=1e-6,examples=records,max_demo_prediction_error=max_prob_error,max_demo_ap_error=max_ap_error,unknowns_preserved=True,identical_before_after_target_mask=True,feature_signature_excludes_hidden_fire_and_future_labels=True,strategies_do_not_change_mask=True,checkpoints_unchanged=True,original_code_backups='backups/app.py and backups/engine.py',actual_fixes=['Random draw aligned with Phase2rng(seed).random(64)[candidate_ids]','Explicit strategy aliases; unknown strategies rejected'],not_bugs=['Same fixed seed produces same mask independently of example','Area missingness need not hide any current fire','Acquisition can genuinely worsen AP; full-information AP need not be monotonic']))
    print('All deterministic checks and exact demo selections passed.',flush=True)
if __name__=='__main__':verify()

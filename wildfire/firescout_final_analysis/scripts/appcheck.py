"""Streamlit workflow/state checks against the exact saved presentation scenarios."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *
from streamlit.testing.v1 import AppTest

def run():
    if (ROOT/'results/app_verification.json').exists():return
    stage('Streamlit presentation workflow verification');a=AppTest.from_file(str(FINAL/'dashboard/app.py'),default_timeout=90).run();assert not a.exception,[v.message for v in a.exception];results=[]
    find=lambda elements,label:next(v for v in elements if v.label==label)
    for case in read(ROOT/'results/demo_manifest.json'):
        if not case['available']:continue
        mode=case['example']+' — '+case['title'];find(a.selectbox,'Presentation example').select(mode).run();assert not a.exception,[v.message for v in a.exception];find(a.button,'Generate initial forecast').click().run();assert not a.exception,[v.message for v in a.exception];find(a.button,'Simulate equal-budget collection').click().run();assert not a.exception,[v.message for v in a.exception]
        state=a.session_state['scene'];output=a.session_state['comparison'];mask=state['hidden'].copy();assert int(a.session_state['survey_seed'])==case['seed'],('seed',case['example'],a.session_state['survey_seed'],case['seed']);assert abs(p.ap(state['target'],state['prob'])-case['initial_ap'])<=1e-6,('initial AP',case['example'],p.ap(state['target'],state['prob']),case['initial_ap']);mapping={'Random':'random','Uncertainty':'uncertainty','Linear utility':'linear','Spatial CNN utility':'spatial'}
        for label,name in mapping.items():
            assert abs(output[label]['ap']-case['outputs'][name]['updated_ap'])<1e-6
            assert int((output[label]['selected']&(state['current']>0)).sum())==case['outputs'][name]['recovered_fire_count']
        results.append(dict(example=case['example'],index=case['index'],seed=case['seed'],surveyed_pixels=next(iter(output.values()))['cost'],ap_and_recovered_fire_counts_match=True))
    find(a.multiselect,'Acquisition strategies').select('Proximity').run();assert np.array_equal(mask,a.session_state['scene']['hidden']);find(a.select_slider,'Initially missing known pixels recovered (%)').set_value(30).run();assert np.array_equal(mask,a.session_state['scene']['hidden'])
    seed=int(a.session_state['survey_seed']);find(a.button,'Regenerate Missing Region').click().run();assert not a.exception,[v.message for v in a.exception];assert int(a.session_state['survey_seed'])==seed+1
    find(a.selectbox,'Model bundle').select('Preserved pilot').run();find(a.button,'Generate initial forecast').click().run();find(a.button,'Simulate equal-budget collection').click().run();assert not a.exception,[v.message for v in a.exception]
    save(ROOT/'results/app_verification.json',dict(passed=True,examples=results,changing_strategy_keeps_mask=True,changing_budget_keeps_mask=True,regeneration_increments_seed=True,pilot_fallback_works=True));print('All five exact demo workflows and state checks passed.',flush=True)
if __name__=='__main__':run()

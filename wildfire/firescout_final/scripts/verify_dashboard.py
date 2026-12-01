from pathlib import Path
import json,sys
from streamlit.testing.v1 import AppTest
r=Path(__file__).resolve().parents[1]
records=[]
for bundle in ['Final spatial model','Preserved pilot']:
 a=AppTest.from_file(str(r/'dashboard/app.py'),default_timeout=60).run()
 assert not a.exception,[e.message for e in a.exception]
 control=next(v for v in a.selectbox if v.label=='Model bundle')
 if bundle not in control.options:continue
 control.select(bundle).run();assert not a.exception,[e.message for e in a.exception]
 next(v for v in a.button if v.label=='Generate initial forecast').click().run();assert not a.exception,[e.message for e in a.exception]
 next(v for v in a.button if v.label=='Simulate equal-budget collection').click().run();assert not a.exception,[e.message for e in a.exception]
 outputs=a.session_state['comparison'];assert len(outputs)==3 and len({v['cost'] for v in outputs.values()})==1
 records.append(dict(bundle=bundle,cost=next(iter(outputs.values()))['cost'],strategies=list(outputs)))
assert len(records)==(2 if (r/'dashboard_bundle.json').exists() else 1),records
(r/'results/dashboard_verification.json').write_text(json.dumps({'status':'passed','initial_forecast':True,'three_strategy_comparison':True,'equal_cost':True,'bundles':records},indent=2))
print('Dashboard end-to-end app tests passed',records)

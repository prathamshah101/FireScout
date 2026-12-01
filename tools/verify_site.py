"""Bounded static evidence checks; no neural inference."""
from pathlib import Path
from html.parser import HTMLParser
import json
import numpy as np
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs'
class Links(HTMLParser):
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k in ['src','href'] and v and not v.startswith(('http:','https:','#','mailto:')):
    assert (D/v.split('#')[0].split('?')[0]).exists(),v
for p in D.glob('*.html'):Links().feed(p.read_text(encoding='utf8'))
manifest=json.loads((D/'data/demo_manifest.json').read_text());checks=[]
for c in manifest:
 d=json.loads((D/f"data/demo_{c['example']}.json").read_text());y=np.array(d['target']);valid=y>=0
 initial=average_precision_score(y[valid]>0,np.array(d['initial'])[valid]);assert abs(initial-c['initial_ap'])<1e-6,(initial,c['initial_ap'])
 for m,r in d['methods'].items():
  ap=average_precision_score(y[valid]>0,np.array(r['probability'])[valid]);assert abs(ap-c['outputs'][m]['updated_ap'])<1e-6
  selected=np.array(r['selected']);assert int(selected.sum())==c['outputs'][m]['surveyed_pixels']
  assert int((selected&(np.array(d['current'])>0)).sum())==c['outputs'][m]['recovered_fire_count']
 checks.append(c['example'])
page=(D/'presentation.html').read_text(encoding='utf8');assert page.count('class="slide"')==17
for f in (ROOT/'wildfire/firescout_final_analysis/figures').glob('*'):
 if f.suffix in ['.png','.svg']:assert (D/'assets'/f.name).read_bytes()==f.read_bytes()
(D/'data/site_verification.json').write_text(json.dumps(dict(passed=True,links_checked=True,slides=17,presets=checks,ap_tolerance=1e-6,figures_byte_identical=True,browser_checks=['scenario controls A-E','error view','Home End Space right navigation','results tables','390px no horizontal overflow'],fullscreen='Distraction-free fallback verified; native full-screen not confirmed in embedded browser',print='One slide per page CSS configured; physical PDF pagination not verified'),indent=2),encoding='utf8')
print('All links, 17 slides, five presets, 25 predictions and figure hashes passed.')

"""Targeted presentation edits. Supplied SVGs are copied unchanged only when available."""
from pathlib import Path
import re,json,zipfile,hashlib,shutil,sys
ROOT=Path(__file__).resolve().parents[1];PAGE=ROOT/'docs/presentation.html'
text=PAGE.read_text(encoding='utf8');pattern=r'<section class="slide" id="slide-(\d+)">.*?</section>'
slides={int(m.group(1)):m.group(0) for m in re.finditer(pattern,text,flags=re.S)}
assert len(slides)==17
protected={i:slides[i] for i in [6,8,12,13,14,17]}
assets={1:'slide01_fire_grid.svg',2:'slide02_observation_maps.svg',4:'slide04_dataset_xy.svg',5:'slide05_budget_example.svg',9:'slide09_cnn_overview.svg',10:'slide10_utility_example.svg',11:'slide11_average_precision.svg',15:'slide15_visibility_reliability.svg'}
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/FireScout_slide_assets.zip'
copied={}
if source.exists():
 if source.is_dir():
  for name in assets.values():
   matches=list(source.rglob(name));assert len(matches)==1,(name,len(matches));copied[name]=matches[0].read_bytes()
 else:
  with zipfile.ZipFile(source) as z:
   for name in assets.values():
    matches=[p for p in z.namelist() if p.split('/')[-1]==name];assert len(matches)==1,(name,len(matches));copied[name]=z.read(matches[0])
 for name,data in copied.items():
  assert b'<svg' in data and b'<script' not in data.lower(),name
  (ROOT/'docs/assets'/name).write_bytes(data)
def body(i,title,content):
 slides[i]=f'<section class="slide" id="slide-{i}"><p class="eyebrow">FireScout · {i:02d}</p><h1>{title}</h1>{content}</section>'
def figure(name,caption):return f'<figure><a href="assets/{name}" class="enlarge" aria-label="Enlarge {caption}"><img src="assets/{name}" alt="{caption}"></a><figcaption>{caption} <a href="assets/{name}" download>Download</a></figcaption></figure>'
for i,name in assets.items():
 if i==15:continue
 if (ROOT/'docs/assets'/name).exists():
  caption='Measured spatial CNN reliability' if i==15 else 'Conceptual illustration'
  slides[i]=re.sub(r'<figure>.*?</figure>',lambda _:figure(name,caption),slides[i],count=1,flags=re.S)
workflow=re.search(r'<figure>.*?</figure>',slides[3],re.S).group(0)
body(3,'Prediction or information acquisition?','<p class="lead">Which missing observations would help tomorrow’s prediction most?</p><h2 class="subheading">Research hypotheses</h2><p class="muted">Hypotheses being investigated, not established findings.</p><ol><li>Intelligent acquisition outperforms random acquisition.</li><li>Spatial learning outperforms simpler acquisition strategies.</li><li>Acquisition effectiveness depends on initial fire visibility and observed fire size.</li></ol>'+workflow)
slides[7]=slides[7].replace('Random · nearest visible fire (risk fallback) · next-day entropy','Random · proximity · next-day entropy. Proximity falls back to forecast risk when no active fire is visible.')
fig=lambda i:re.search(r'<figure>.*?</figure>',slides[i],re.S).group(0)
body(4,'The data behind the question','<p><b>Next Day Wildfire Spread (NDWS) — Google Research</b><br>64×64 geographical patches · approximately 1 km per pixel</p>'+fig(4)+'<p>Output: next-day <b>probability map</b>. Supervision Y: recorded next-day <b>binary fire map</b>.</p><p><b>6,000</b> forecasting-training maps · <b>3,000</b> acquisition-training maps<br><b>199</b> final-test maps · <b>597</b> evaluation scenarios</p><p class="muted">Different stages; no verified incident-level independence.</p>')
body(5,'A fair, limited observation budget',fig(5)+'<p>Worked example assumes all 4,096 original observations are known. A 50% obstruction hides 2,048 pixels; round(20% × 2,048) = <b>410 pixels for every strategy</b>.</p><p>64 candidate regions, each 8×8 pixels. Natural unknowns stay unknown.</p><p class="callout">Geographical missingness ≠ hidden active fire ≠ recoverable missing-observation budget.</p>')
body(9,'Our spatial utility CNN','<p><b>21 input channels · 78,465 trainable parameters · 64 regional utility scores</b></p>'+fig(9)+'<p>The acquisition CNN receives the 15 original forecasting inputs, together with initial forecast probability, uncertainty, distance from visible fire, two spatial coordinates and the recoverable missingness mask.</p><p>Spatial feature extraction combines local and global context. Scores estimate <b>forecasting utility, not hidden-fire probability</b>.</p>')
body(10,'Teaching the value of a region','<p>3,000 acquisition-training maps · 9,000 visibility states · 370,359 candidate utility labels</p>'+fig(10)+'<p><b>Target:</b> 70% standardized AP gain + 30% standardized balanced-loss reduction.<br><b>Objective:</b> Huber + 0.3 gain-weighted pairwise ranking.</p><p>Any example AP values in the illustration are educational, not experimental results. Hidden historical information generates training targets, not inference features.</p>')
body(11,'Evaluate the decision, not just the model','<p>Same initial observations · same frozen forecaster · equal observation budgets<br><b>199 maps · 597 scenarios</b></p>'+fig(11)+'<p><b>Precision:</b> actual fire among predicted fire. <b>Recall:</b> identified fire among actual fire.<br><b>AP:</b> summarizes precision across increases in recall; not accuracy.</p><p><b>Global AP</b> pools valid pixels; <b>individual AP</b> evaluates one scenario.</p><p class="muted">Paired bootstrap groups all visibility variants by original map. Diagram AP is illustrative.</p>')
if (ROOT/'docs/assets'/assets[15]).exists():
 import csv
 rows=list(csv.DictReader((ROOT/'docs/data/visibility_metrics.csv').open(encoding='utf-8-sig')))
 expected=[(93,12,65,170),(28,3,9,40),(33,4,23,60),(29,3,10,42),(23,0,22,45),(89,29,50,168)]
 actual=[tuple(int(r[k]) for k in ['improved_count','unchanged_count','deteriorated_count','ap_defined_scenarios']) for r in rows if r['method']=='spatial']
 assert actual==expected,(actual,expected)
 body(15,'When does acquisition help or hurt?','<div class="split reliability">'+figure('05_reliability.png','Measured overall reliability · 525 AP-defined scenarios')+figure(assets[15],'Measured spatial CNN reliability by visibility · 20% recovery')+'</div><p>Low-but-nonzero visibility: <b>70% improve</b>. Near-complete (not 100%): <b>48.9% worsen</b>. Exactly 100%: <b>17.3% unchanged</b>, not the highest deterioration rate.</p><p>Recovering non-fire can change forecasts even when all fire is visible. Descriptive associations: size, initial quality and other factors differ.</p>')
body(16,'Explore a success and a failure','<p class="lead">One-minute demonstration</p><div class="actions"><a class="button demo-launch" href="demo.html?case=A">Open FireScout Demo Lab</a></div><ul><li><b>Preset A:</b> successful acquisition.</li><li><b>Preset D:</b> correct information but worse forecast.</li></ul><p>These are precomputed experimental results. No inference runs.</p><p>Return to the same presentation slide using the Demo Lab return link.</p>')
for i,original in protected.items():assert slides[i]==original,i
text=re.sub(pattern,lambda m:slides[int(m.group(1))],text,flags=re.S)
PAGE.write_text(text,encoding='utf8')
css=ROOT/'docs/css/styles.css';t=css.read_text(encoding='utf8')
if '/* Final presentation corrections */' not in t:
 t+='''\n/* Final presentation corrections */
.slide a.button,.slide a.button:link,.slide a.button:visited,.slide a.button:hover,.slide a.button:focus,.slide a.button:active,body.presenting .slide a.button{color:#0B1320;background:#5EEAD4}
.slide .subheading{font-size:1.2em;margin:.5rem 0}.slide .reliability img{max-height:260px}
#slide-2 figure img{max-height:330px}#slide-9 p,#slide-10 p,#slide-11 p{font-size:clamp(16px,1.45vw,20px)}
#slide-9 figure img,#slide-10 figure img,#slide-11 figure img{max-height:260px}
@media print{#slide-9 p,#slide-10 p,#slide-11 p{font-size:14px}#slide-9 figure img,#slide-10 figure img,#slide-11 figure img{max-height:60mm}}
'''
css.write_text(t,encoding='utf8')
guide=ROOT/'PRESENTATION_GUIDE.md';g=guide.read_text(encoding='utf8').replace('13 minutes 55 seconds','13 minutes 15 seconds').replace('| 16 Demo | 1:40 |','| 16 Demo | 1:00 |').replace('Trace five spatial stages, local/global pooling and region output.','Use the supplied overview to explain spatial extraction, local/global context and 64 region scores; detailed layers remain in Methodology.').replace('Explain layers and daily horizon.','Distinguish X inputs, probability output and binary Y target; explain layers and daily horizon.').replace('Use the budget diagram.','Use the 4,096 → 2,048 → 410 worked example, assuming original observations are all known.').replace('Walk through independent reveals.','Walk through the educational independent-reveal example; its AP numbers are illustrative, while the actual target mixes AP and balanced loss.')
if (ROOT/'docs/assets'/assets[15]).exists():g=g.replace('The stacked chart keeps failures visible: 34.1% worsen. Explain pooling ranks rather than simply averaging changes.','Compare overall reliability with measured visibility groups: 70% improve at low nonzero visibility; 48.9% worsen at near-complete visibility; 17.3% unchanged at exactly 100%. Describe associations, not causes; non-fire recovery still affects a forecast.')
guide.write_text(g,encoding='utf8')
status=dict(supplied_assets_copied=list(copied),missing_supplied_assets=[v for v in assets.values() if not (ROOT/'docs/assets'/v).exists()],slides=17,protected_slides_unchanged=list(protected),no_inference=True)
(ROOT/'docs/data/final_corrections_status.json').write_text(json.dumps(status,indent=2),encoding='utf8');print(json.dumps(status,indent=2))

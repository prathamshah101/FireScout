"""Install the supplied finished SVGs without rewriting completed slide text."""
from pathlib import Path
import zipfile,re,json,csv,hashlib,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
names={1:'slide01_fire_grid.svg',2:'slide02_observation_maps.svg',4:'slide04_dataset_xy.svg',5:'slide05_budget_example.svg',9:'slide09_cnn_overview.svg',10:'slide10_utility_example.svg',11:'slide11_average_precision.svg',15:'slide15_visibility_reliability.svg'}
page=ROOT/'docs/presentation.html';before=page.read_text(encoding='utf8');pattern=r'<section class="slide" id="slide-(\d+)">.*?</section>'
slides={int(m[1]):m[0] for m in re.finditer(pattern,before,re.S)};assert len(slides)==17
original=slides.copy();hashes={}
with zipfile.ZipFile(Path.home()/'Downloads/FireScout_slide_assets.zip') as z:
 for name in names.values():
  matches=[p for p in z.namelist() if p.split('/')[-1]==name];assert len(matches)==1,name
  data=z.read(matches[0]);ET.fromstring(data);assert b'<script' not in data.lower()
  (ROOT/'docs/assets'/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
def figure(name,caption):return f'<figure><a href="assets/{name}" class="enlarge" aria-label="Enlarge {caption}"><img src="assets/{name}" alt="{caption}"></a><figcaption>{caption} <a href="assets/{name}" download>Download</a></figcaption></figure>'
for i,name in names.items():
 if i!=15:slides[i]=re.sub(r'<figure>.*?</figure>',lambda _:figure(name,'Conceptual illustration'),slides[i],count=1,flags=re.S)
rows=list(csv.DictReader((ROOT/'docs/data/visibility_metrics.csv').open(encoding='utf-8-sig')))
counts=[tuple(int(r[k]) for k in ['improved_count','unchanged_count','deteriorated_count','ap_defined_scenarios']) for r in rows if r['method']=='spatial']
assert counts==[(93,12,65,170),(28,3,9,40),(33,4,23,60),(29,3,10,42),(23,0,22,45),(89,29,50,168)]
slides[15]='<section class="slide" id="slide-15"><p class="eyebrow">FireScout · 15</p><h1>When does acquisition help or hurt?</h1><div class="split reliability">'+figure('05_reliability.png','Measured overall reliability · 525 AP-defined scenarios')+figure(names[15],'Measured spatial CNN reliability by visibility · 20% recovery')+'</div><p>Low-but-nonzero visibility: <b>70% improve</b>. Near-complete (not 100%): <b>48.9% worsen</b>. Exactly 100%: <b>17.3% unchanged</b>, not the highest deterioration rate.</p><p>Recovering non-fire can change forecasts even when all fire is visible. Descriptive associations: fire size, initial forecast quality and other factors differ.</p></section>'
for i in original:
 if i not in names:assert slides[i]==original[i]
page.write_text(re.sub(pattern,lambda m:slides[int(m[1])],before,flags=re.S),encoding='utf8')
guide=ROOT/'PRESENTATION_GUIDE.md';g=guide.read_text(encoding='utf8').replace('The stacked chart keeps failures visible: 34.1% worsen. Explain pooling ranks rather than simply averaging changes.','Compare overall reliability with measured visibility groups: 70% improve at low nonzero visibility; 48.9% worsen near complete visibility; 17.3% unchanged at exactly 100%. Describe associations, not causes; non-fire recovery still affects forecasts.')
guide.write_text(g,encoding='utf8')
status=dict(supplied_assets_copied=list(hashes),missing_supplied_assets=[],sha256=hashes,slides=17,other_slide_text_unchanged=True,visibility_counts_match_saved_csv=True,no_inference=True)
(ROOT/'docs/data/final_corrections_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
print('Installed eight exact SVGs; verified XML, hashes, saved subgroup counts and unchanged other slides.')

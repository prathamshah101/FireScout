from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import json,re
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs';checked=[]
class Check(HTMLParser):
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k not in ['href','src'] or not v:continue
   u=urlsplit(v)
   if u.netloc=='github.com' and u.path.startswith('/prathamshah101/FireScout/blob/main/'):
    p=ROOT/unquote(u.path.split('/blob/main/')[1]);assert p.is_file(),v;checked.append(v)
   elif not u.scheme and u.path:
    assert (D/unquote(u.path)).exists(),v
for p in D.glob('*.html'):Check().feed(p.read_text(encoding='utf8'))
assert len(re.findall(r'<section class="slide"', (D/'presentation.html').read_text(encoding='utf8')))==17
out=dict(passed=True,checked_repository_links=sorted(set(checked)),local_assets_and_navigation=True,presentation_slides=17,no_model_execution=True)
(D/'data/submission_link_verification.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('All local navigation/assets and',len(set(checked)),'repository data/code/documentation targets exist; 17 slides preserved.')

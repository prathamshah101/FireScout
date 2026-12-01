from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import streamlit as st
import numpy as np,pandas as pd,altair as alt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from engine import load_bundle,build_state,observe,error_map,PILOT,p
st.set_page_config(page_title='FireScout | Observation Intelligence',page_icon='🔥',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp{background:radial-gradient(ellipse at 90% 0%,#182b45,#0a111e 65%);color:#edf3fc}.block-container{padding-top:1.5rem;max-width:1600px}p{font-size:16px}h1{font-size:3.2rem!important;letter-spacing:-.045em}h2,h3{letter-spacing:-.025em}[data-testid="stSidebar"]{background:#101d31;border-right:1px solid #2b3b54}[data-testid="stMetric"]{background:#14243a;border:1px solid #2b405d;border-radius:14px;padding:16px}[data-testid="stMetricValue"]{font-size:1.7rem}.stButton>button{border-radius:10px;min-height:44px;font-weight:600}.hero{border-bottom:1px solid #31425c;padding-bottom:22px;margin-bottom:20px}.kicker{color:#36dfc2;letter-spacing:.16em;font-size:14px;text-transform:uppercase}.lede{font-size:19px;color:#b5c6dd;max-width:1000px}.badge{display:inline-block;background:#21344d;border:1px solid #405776;border-radius:25px;padding:5px 14px;margin:0 8px 15px 0;font-size:14px}.legend{color:#b8c8de;font-size:14px;margin:14px 0}@media(max-width:800px){h1{font-size:2.2rem!important}.block-container{padding:1rem}}
</style>''',unsafe_allow_html=True)
@st.cache_resource
def resource(name,version):return load_bundle(name)
def chart(a,kind='risk',selected=None,title=''):
 yy,xx=np.mgrid[:a.shape[0],:a.shape[1]];df=pd.DataFrame(dict(column=xx.ravel(),row=yy.ravel(),value=np.asarray(a).ravel()))
 c=alt.Chart(df).mark_rect().encode(x=alt.X('column:O',axis=None),y=alt.Y('row:O',axis=None,sort='ascending'),tooltip=['column','row',alt.Tooltip('value:Q',format='.4f')])
 if kind=='states':
  mapping={0:'Known non-fire',1:'Known fire',2:'Naturally unknown',3:'Artificially hidden',4:'Recovered non-fire',5:'Recovered fire'};df['state']=df.value.map(mapping);c=c.encode(color=alt.Color('state:N',scale=alt.Scale(domain=list(mapping.values()),range=['#101929','#ff784e','#7b8799','#876bab','#36a6b0','#ffe06a']),legend=alt.Legend(title=None,orient='bottom',labelLimit=180,columns=1,values=[v for v in mapping.values() if v in set(df['state'])])))
 elif kind=='observations':
  df['state']=np.where(df.value<0,'Missing',np.where(df.value>0,'Known fire','Known non-fire'));c=c.encode(color=alt.Color('state:N',scale=alt.Scale(domain=['Known non-fire','Known fire','Missing'],range=['#101929','#ff784e','#62718a']),legend=None))
 elif kind=='priority':
  df['rank']=df['value'].rank(pct=True);c=c.encode(color=alt.Color('rank:Q',scale=alt.Scale(domain=[0,1],scheme='viridis'),legend=alt.Legend(title='Relative priority (1 = first)',orient='bottom')))
 elif kind=='change':c=c.encode(color=alt.Color('value:Q',scale=alt.Scale(domain=[-.25,.25],domainMid=0,scheme='redblue',reverse=True,clamp=True),legend=alt.Legend(title='Probability change (±0.25 clipped)',orient='bottom')))
 elif kind=='environment':c=c.encode(color=alt.Color('value:Q',scale=alt.Scale(scheme='viridis'),legend=alt.Legend(title='Input value',orient='bottom')))
 else:c=c.encode(color=alt.Color('value:Q',scale=alt.Scale(domain=[0,1],scheme='inferno'),legend=alt.Legend(title='Probability',orient='bottom')))
 if selected is not None:
  overlay=df.copy();overlay['selected']=selected.ravel();c=c+alt.Chart(overlay).transform_filter(alt.datum.selected==True).mark_rect(fillOpacity=0,stroke='#36dfc2',strokeWidth=.6).encode(x=alt.X('column:O',axis=None),y=alt.Y('row:O',axis=None,sort='ascending'))
 return c.properties(height=300,title=title,autosize=alt.AutoSizeParams(type='fit-x',contains='padding')).configure(background='#101c2f',view=alt.ViewConfig(stroke=None),title=alt.TitleConfig(color='#e6effc',fontSize=15),legend=alt.LegendConfig(labelColor='#bfcee2',titleColor='#bfcee2'))

from review_ui import render
render(ROOT,resource,chart)

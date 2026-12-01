"""Presentation controls over the existing FireScout engine; no model fitting/evaluation jobs."""
import json
import numpy as np,pandas as pd
import streamlit as st
from engine import build_state,observe,error_map,PILOT,p

def render(ROOT,resource,chart):
 REVIEW=ROOT.parent/'firescout_final_analysis';catalog=json.loads((REVIEW/'results/scenario_catalog.json').read_text());manifest=json.loads((REVIEW/'results/demo_manifest.json').read_text());examples={v['case_id']:v for v in catalog};recommended={f"{v['example']} — {v['title']}":v for v in manifest if v['available']};registry=ROOT/'dashboard_bundle.json';ready=registry.exists() and json.loads(registry.read_text()).get('ready',False)
 with st.sidebar:
  st.markdown('## 🔥 FireScout');st.caption('Forecast-driven observation acquisition')
  name=st.selectbox('Model bundle',(['Final spatial model'] if ready else [])+['Preserved pilot']);key='final' if name.startswith('Final') else 'pilot';version=registry.stat().st_mtime if ready else 0;bundle=resource(key,version)
  mode=st.selectbox('Presentation example',list(recommended)+['Browse measured scenarios']);preset=recommended.get(mode)
  st.caption('Example filters use retrospective historical metadata only. They are never model inputs.')
  sizes=list(dict.fromkeys(v['fire_size'] for v in catalog));vis=['0%','(0,25%]','(25,50%]','(50,75%]','(75,100%)','100%','No recorded fire']
  sf=st.selectbox('Observed fire-size category',['All']+sizes,disabled=preset is not None);vf=st.selectbox('Initial fire-visibility category',['All']+vis,disabled=preset is not None)
  choices=[v for v in catalog if (sf=='All' or v['fire_size']==sf) and (vf=='All' or v['visibility']==vf)]
  if preset:case=examples[preset['case_id']]
  else:
   if not choices:st.warning('No measured scenarios in this category.');st.stop()
   ids=[v['case_id'] for v in choices];cid=st.selectbox('Historical example',ids,format_func=lambda x:f"Patch {examples[x]['index']:04d} / v{examples[x]['scenario']} · {examples[x]['original_fire_count']}fire · {examples[x]['visibility']}visible");case=examples[cid]
  st.caption('Saved scenario: '+case['case_id'])
  new_case=(key,case['case_id'],mode)
  if st.session_state.get('loaded_case')!=new_case:
   st.session_state.update(loaded_case=new_case,survey_pattern=case['pattern'],survey_hidden=int(round(case['hidden_fraction']*100)),survey_budget=20,survey_seed=int(case['seed']))
  pattern=st.selectbox('Missingness pattern',['cloud','multiple','regional'],format_func=lambda v:dict(cloud='Cloud-like',multiple='Multiple regions',regional='Regional',front='Fire-front stress (privileged diagnostic)')[v],key='survey_pattern')
  missing=st.slider('Geographical coverage hidden (%)',0,100,step=5,key='survey_hidden')/100
  budget=st.select_slider('Initially missing known pixels recovered (%)',options=[0,5,10,20,30,50,100],key='survey_budget')/100
  def regenerate():st.session_state.survey_seed=(int(st.session_state.survey_seed)+1)%2147483647
  st.button('Regenerate Missing Region',on_click=regenerate,use_container_width=True)
  seed=st.number_input('Exact visibility seed',min_value=0,max_value=2147483647,step=1,key='survey_seed');index=case['index']
  st.caption('Changing strategy or budget keeps the initial mask. Changing example loads its saved mask. Custom changes can change its retrospective category.')
  if pattern!=case['pattern'] or abs(missing-case['hidden_fraction'])>1e-9 or int(seed)!=case['seed'] or budget!=.2:st.warning('Custom configuration: the saved preset metrics and visibility category no longer necessarily apply.')
  if pattern=='front':st.warning('Stress mask uses original fire geometry; excluded from aggregate experiments.')
  if key=='pilot':st.warning('Pilot forecaster and pooled MLP differ from the final experimental models. Final demo expectations apply only to Final spatial model.')
 st.markdown('<div class="hero"><div class="kicker">CSCI 5122 · intelligent observation acquisition</div><h1>FireScout</h1><div class="lede">What should we observe next? Recover the same number of missing observations, then measure how tomorrow’s forecast changes.</div></div>',unsafe_allow_html=True)
 st.markdown(f'<span class="badge">{name}</span><span class="badge">Historical NDWS patch {index:04d}</span><span class="badge">Simulated observation recovery</span>',unsafe_allow_html=True)
 lab,research,methods=st.tabs(['Live observation lab','Research results','Methods & limitations']);condition=(key,version,index,pattern,missing,int(seed))
 with lab:
  st.caption('Selected development demonstration, not an unbiased estimate of overall effectiveness. Fire counts and AP use retrospective truth only for review.')
  if st.button('Generate initial forecast',type='primary',use_container_width=True):
   with st.spinner('Applying the saved visibility conditions…'):st.session_state.scene=build_state(bundle,index,pattern,missing,int(seed));st.session_state.condition=condition;st.session_state.pop('comparison',None)
  state=st.session_state.get('scene') if st.session_state.get('condition')==condition else None
  if state is None:st.info('Generate an initial forecast. A change in example, model or visibility requires a new initial forecast.')
  else:
   current=state['current'];hidden=state['hidden'];original=int((current>0).sum());visible=int(((current>0)&~hidden).sum());hidden_fire=original-visible;initial_ap=p.ap(state['target'],state['prob']);counts=st.columns(4)
   for col,label,value in zip(counts,['Original recorded fire*','Initially visible fire','Hidden recorded fire*','Initial fire visibility*'],[original,visible,hidden_fire,f'{visible/original:.1%}' if original else 'N/A — no recorded fire']):col.metric(label,value)
   st.caption('*Retrospective metadata; original/hidden fire counts and future labels are not acquisition features. Observed size does not establish wildfire age.')
   stats=st.columns(4);stats[0].metric('Geographical coverage hidden',f'{hidden.mean():.1%}');stats[1].metric('Recoverable missing pixels',int(state['eligible'].sum()));stats[2].metric('Initial next-day AP',f'{initial_ap:.4f}' if initial_ap is not None else 'Undefined');stats[3].metric('Forecast inference',f"{1000*state['shared_forecast_seconds']:.1f} ms")
   raw=np.where(current<0,2,np.where(current>0,1,0));partial=raw.copy();partial[state['eligible']]=3;a,b,c=st.columns(3)
   a.altair_chart(chart(raw,'states',title='1 · Original current-day observations'),use_container_width=True);b.altair_chart(chart(partial,'states',title='2 · Simulate incomplete observations'),use_container_width=True);c.altair_chart(chart(state['prob'],title='3 · Initial next-day forecast'),use_container_width=True)
   st.caption('AP is average precision, not classification accuracy. Historical next-day labels score the forecast; they are unavailable to the inference model.')
   with st.expander('Environmental context'):
    names=['Elevation','Wind direction','Wind speed','Minimum temperature','Maximum temperature','Specific humidity','Precipitation','Drought PDSI','Vegetation NDVI','Population','Energy release component'];layer=st.selectbox('Environmental layer',range(11),format_func=lambda i:names[i]);st.altair_chart(chart(np.asarray(bundle.data.env[index,layer]),'environment',title=names[layer]),use_container_width=True)
    if layer in [1,2]:
     import matplotlib.pyplot as plt
     direction=np.asarray(bundle.data.env[index,1]);speed=np.asarray(bundle.data.env[index,2]);valid=(direction>=0)&(direction<=360)&np.isfinite(speed);fig,ax=plt.subplots(figsize=(10,4));ax.imshow(np.where(valid,speed,np.nan),cmap='viridis');yy,xx=np.mgrid[4:64:8,4:64:8];angle=np.deg2rad(direction[yy,xx]);vv=valid[yy,xx];ax.quiver(xx[vv],yy[vv],np.cos(angle[vv]),-np.sin(angle[vv]),color='white',scale=20);ax.set_axis_off();st.pyplot(fig);plt.close(fig);st.caption('Grid convention only; no geographical bearing or invented coordinates.')
   neural='Spatial CNN utility' if key=='final' else 'Pilot pooled MLP';options=['Random','Proximity','Uncertainty','Linear utility',neural,'Risk']+(['Pilot pooled MLP'] if key=='final' else [])
   strategies=st.multiselect('Acquisition strategies',options,default=['Random','Uncertainty','Linear utility',neural],max_selections=5)
   st.markdown('### 4 · Acquisition recommendations → 5 · Recover observations → 6 · Update forecasts')
   st.caption('Spatial CNN utility = firescout_final/checkpoints/spatial_best.pt (78,465parameters). Linear utility = frozen Ridge. Pilot pooled MLP is the earlier 4,673parameter model. All outputs use the currently selected forecasting bundle.')
   if st.button('Simulate equal-budget collection',type='primary',use_container_width=True,disabled=not strategies):
    with st.spinner('Ranking eligible regions and recovering historical current-day observations…'):st.session_state.comparison=observe(bundle,state,strategies,budget);st.session_state.comparison_key=(condition,budget,tuple(strategies))
   outputs=st.session_state.get('comparison') if st.session_state.get('comparison_key')==(condition,budget,tuple(strategies)) else None
   if outputs:
    st.caption(f'Each strategy recovers exactly {next(iter(outputs.values()))["cost"]} known missing pixels: {budget:.0%}of initially missing recoverable observations, not {budget:.0%}of the total map. Recovery reveals original current-day values, never future fire labels.')
    for col,(strategy,result) in zip(st.columns(len(outputs)),outputs.items()):
     with col:
      st.markdown('### '+strategy);gain=(result['ap']-initial_ap) if initial_ap is not None else None;st.metric('Updated AP',f"{result['ap']:.4f}" if result['ap'] is not None else 'Undefined',f'{100*gain:+.2f} pp' if gain is not None else None);fire=int((result['selected']&(current>0)).sum());st.metric('Newly recovered fire',fire);st.caption(f"Surveyed {result['cost']}pixels · hidden fire recovered {fire/hidden_fire:.1%}" if hidden_fire else f"Surveyed {result['cost']}pixels · hidden fire recovery N/A (none hidden)")
      blocks=result['selected'].reshape(8,8,8,8).any(axis=(1,3));st.altair_chart(chart(result['priority'],'priority',selected=blocks,title='4 · Priority / selected regions'),use_container_width=True);recovered=partial.copy();recovered[result['selected']&(current==0)]=4;recovered[result['selected']&(current>0)]=5;st.altair_chart(chart(recovered,'states',title='5 · Actual observation recovery'),use_container_width=True);st.altair_chart(chart(result['updated'],selected=result['selected'],title='6 · Updated forecast'),use_container_width=True);st.altair_chart(chart(result['updated']-state['prob'],'change',title='Forecast change · red increases risk'),use_container_width=True);st.caption(f"Cached-context selection {1000*result['acquisition_seconds']:.1f}ms · forecast update {1000*result['update_forecast_seconds']:.1f}ms")
    a,b=st.columns(2);truth=np.where(state['target']<0,2,np.where(state['target']>0,1,0));a.altair_chart(chart(truth,'states',title='Actual historical next-day observations'),use_container_width=True);strategy=b.selectbox('Inspect forecast errors',list(outputs));b.image(error_map(state['target'],outputs[strategy]['updated'],bundle.threshold),caption=f'Fixed threshold {bundle.threshold:.2f} · TPgreen / FPorange / FNpink / unknown grey',use_container_width=True)
 with research:
  st.markdown('### 7 · Research evidence');view=st.selectbox('Experimental cohort',['Final analysis: Phase2 —199maps / 597scenarios','Earlier final experiment —599maps','Preserved pilot —600maps'])
  if view.startswith('Final analysis'):
   st.info('Retrospective subgroup analysis of the already evaluated Phase2cohort. Map-cluster intervals are exploratory and do not establish incident-level independence. No superiority over linear or uncertainty is established.')
   table=st.selectbox('Saved results table',['aggregate_metrics','visibility_metrics','fire_size_metrics','joint_metrics','paired_contrasts','individual_scenarios','sensitivity_summary']);file=REVIEW/'results'/f'{table}.csv'
   if file.exists():st.dataframe(pd.read_csv(file),use_container_width=True,hide_index=True)
   figures=sorted((REVIEW/'figures').glob('[0-9]*.png'));chosen=st.selectbox('Presentation graph',figures,format_func=lambda path:path.stem)
   if chosen:st.image(str(chosen),use_container_width=True)
  else:
   source=ROOT/'results' if view.startswith('Earlier') else PILOT;st.caption('Different cohort/protocol. Do not interpret AP differences between cohorts as model improvements.');st.dataframe(pd.read_csv(source/'metrics.csv'),use_container_width=True,hide_index=True)
   if (source/'confidence_intervals.json').exists():st.json(json.loads((source/'confidence_intervals.json').read_text()))
   files=sorted((source/'figures').glob('*.png'))
   if files:st.image(str(st.selectbox('Earlier evidence',files,format_func=lambda path:path.stem)),use_container_width=True)
 with methods:
  st.markdown('''### Utility prediction is not hidden-fire detection
The acquisition CNN estimates forecast improvement from surveying regions. Fire recovery and forecast benefit are separate outcomes. Observing non-fire can also correct false positives. All methods start with the same mask and exact recovered-pixel allowance.

The final forecaster has77,745parameters and15input channels. The spatial utility network has78,465parameters and21observable channels. It predicts64region scores in one pass; static rankings select8×8regions under an exact pixel budget. No sequential re-ranking or operational drone routing is implemented.

Natural unknowns remain unknown. Artificial obstructions are simulations. Original fire counts, visibility filters and historical future labels are retrospective review metadata, not added inference inputs. The CNN has no verified wildfire-age input and no claim of physical simulation or internal feature causality.''')
  if (ROOT/'diagrams/workflow.svg').exists():st.image(str(ROOT/'diagrams/workflow.svg'),use_container_width=True)
  for filename in ['MODEL_INPUTS_AND_ARCHITECTURE.md','FINAL_ANALYSIS_REPORT.md','DEMO_GUIDE.md']:
   file=REVIEW/filename
   if file.exists():st.download_button('Download '+filename,file.read_text(encoding='utf8'),file_name=filename,mime='text/markdown')

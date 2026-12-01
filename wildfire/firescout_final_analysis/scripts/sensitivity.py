"""Small fixed validation-only, acquisition-input perturbations. Forecaster unchanged."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *
from scipy.stats import spearmanr

def run():
    if (ROOT/'results/sensitivity_complete.json').exists():return
    stage('supplementary validation sensitivity');start=time.perf_counter();strata={}
    for index in read(P2/'data/splits.json')['validation']:
        with np.load(P2/'data/scenarios/validation'/f'{index:05d}.npz') as state:
            n=int((state['current']>0).sum())
            for j in range(3):
                v=int(((state['current']>0)&~state['hidden'][j]).sum());kind='None visible' if v==0 else 'All visible' if v==n else 'Partially visible';sz='Small≤20' if n<=20 else 'Large>100' if n>100 else 'Medium';strata.setdefault((kind,sz),[]).append((index,j))
    selected=[];pools={k:list(v) for k,v in sorted(strata.items())}
    while len(selected)<24:
        added=False
        for key in pools:
            if pools[key] and len(selected)<24:selected.append((key,pools[key].pop(0)));added=True
        if not added:break
    # Constant forecast prior from a fixed training-only sample, not test labels.
    cached=np.load(FINAL/'data/flat/train/input.npy',mmap_mode='r');neutral_probability=float(np.asarray(cached[:128,15],np.float32).mean());neutral_entropy=-(neutral_probability*np.log2(max(neutral_probability,1e-8))+(1-neutral_probability)*np.log2(max(1-neutral_probability,1e-8)))
    groups={'baseline':[],'wind':[1,2,11,12],'vegetation':[8],'terrain':[0],'other_environment':[3,4,5,6,7,9,10],'visible_fire_and_distance':[13,17],'forecast_and_entropy':[15,16]};model=f.load_spatial();fore=f.load_forecaster();records=[];arrays=[];manifest=[]
    for key,(index,j) in selected:
        deadline()
        with np.load(P2/'data/scenarios/validation'/f'{index:05d}.npz') as old:
            base=old['frame'][j].astype(np.float32);frames=[]
            for group,channels in groups.items():
                frame=base.copy()
                for channel in channels:frame[channel]=0
                if group=='visible_fire_and_distance':frame[17]=1
                if group=='forecast_and_entropy':frame[15]=neutral_probability;frame[16]=neutral_entropy
                frames.append(frame)
            with torch.inference_mode():score=model(torch.from_numpy(np.stack(frames))).numpy().reshape(len(groups),64)
            ids=np.flatnonzero(old['valid'][j]);s=ev.scenario(index,j,'eval');all_selected=[];inputs=[]
            for row in score:
                reveal=p.reveal_mask(old['eligible'][j],ids[np.argsort(-row[ids],kind='stable')],.2,s['seed']+11);x=old['x'][j].copy();x[13,reveal]=old['current'][reveal]>0;x[14,reveal]=1;all_selected.append(reveal);inputs.append(x)
            updated=f.predict(fore,np.stack(inputs));baseline_ap=p.ap(old['target'],updated[0]);baseline_fire=int((all_selected[0]&(old['current']>0)).sum())
            for k,group in enumerate(groups):
                a=all_selected[k];b=all_selected[0];union=(a|b).sum();ap=p.ap(old['target'],updated[k]);correlation=float(spearmanr(score[0,ids],score[k,ids]).statistic) if len(ids)>2 and np.ptp(score[0,ids])>1e-8 and np.ptp(score[k,ids])>1e-8 else None;fire=int((a&(old['current']>0)).sum());records.append(dict(index=index,scenario=j,stratum=key[0]+' / '+key[1],group=group,rank_spearman=correlation,selected_pixel_jaccard=float((a&b).sum()/max(union,1)),recovered_fire_change=fire-baseline_fire,baseline_ap=baseline_ap,perturbed_ap=ap,downstream_ap_change_pp=(ap-baseline_ap)*100 if ap is not None else None,surveyed_pixels=int(a.sum())))
            arrays.append(dict(priority=score,selected=np.stack(all_selected),probability=updated));manifest.append(dict(index=index,scenario=j,stratum=key))
    frame=pd.DataFrame(records);frame.to_csv(ROOT/'results/sensitivity_scenarios.csv',index=False);summary=frame.groupby('group',as_index=False).agg(scenarios=('index','size'),original_maps=('index','nunique'),mean_rank_spearman=('rank_spearman','mean'),mean_selection_jaccard=('selected_pixel_jaccard','mean'),mean_recovered_fire_change=('recovered_fire_change','mean'),mean_ap_change_pp=('downstream_ap_change_pp','mean'),ap_defined=('downstream_ap_change_pp','count'));summary.to_csv(ROOT/'results/sensitivity_summary.csv',index=False);frame['visibility_condition']=frame.stratum.str.split(' / ').str[0];frame.groupby(['visibility_condition','group'],as_index=False).agg(scenarios=('index','size'),original_maps=('index','nunique'),mean_selection_jaccard=('selected_pixel_jaccard','mean'),mean_rank_spearman=('rank_spearman','mean'),mean_ap_change_pp=('downstream_ap_change_pp','mean'),ap_defined=('downstream_ap_change_pp','count')).to_csv(ROOT/'results/sensitivity_by_visibility.csv',index=False)
    np.savez_compressed(ROOT/'cache/sensitivity_arrays.npz',**{key:np.stack([a[key] for a in arrays]) for key in arrays[0]});save(ROOT/'results/sensitivity_complete.json',dict(complete=True,seconds=time.perf_counter()-start,model='Original spatial CNN; no weights changed',cases=manifest,groups=list(groups),neutral_forecast_probability=neutral_probability,neutral_forecast_entropy=neutral_entropy,policy='Direct acquisition-input sensitivity. Original forecaster inputs, observations, acquisition eligibility, recovery budget and future labels unchanged. Fire evidence zeroed with distance reset to no-visible-fire value; validity retained. Forecast may still contain indirect fire evidence. Normalized environmental channels0mean training mean; circular wind components0mean unavailable direction. These are neutral-channel interventions, not physically validated weather scenarios or causal training importance.',skipped=['Independent entropy removal: entropy is deterministic from probability; perturb jointly to avoid contradictory probability/entropy channels.','No claim about internal feature reliance or causality from these distribution-shift interventions.']))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    d=summary[summary.group!='baseline'];fig,axes=plt.subplots(1,3,figsize=(16,5));labels=[n.replace('_',' ') for n in d.group]
    for ax,values,title in [(axes[0],1-d.mean_selection_jaccard,'Selected-pixel change (1 − Jaccard)'),(axes[1],d.mean_recovered_fire_change,'Change in fire pixels recovered'),(axes[2],d.mean_ap_change_pp,'Downstream AP change (pp)')]:
        ax.barh(range(len(d)),values,color=COLORS['spatial']);ax.set_yticks(range(len(d)),labels,fontsize=10);ax.set_title(title,fontsize=12);ax.axvline(0,color='#777777')
    fig.suptitle('Inference-time acquisition-input sensitivity · fixed24validation scenarios · not causal feature importance');fig.tight_layout()
    for extension in ['png','svg']:fig.savefig(ROOT/'figures'/f'09_sensitivity.{extension}',dpi=180,bbox_inches='tight')
    plt.close(fig);print('Fixed validation sensitivity completed.',flush=True)
if __name__=='__main__':run()

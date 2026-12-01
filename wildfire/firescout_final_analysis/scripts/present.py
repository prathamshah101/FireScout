"""Actual slide figures and reproducible post-evaluation demonstration manifests."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def export(fig,name):
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(ROOT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close(fig)
def line(table,dimension,order,metric,lo,hi,title,filename,ylabel):
    fig,ax=plt.subplots(figsize=(13,6));x=np.arange(len(order));counts=[]
    for method in METHODS:
        data=table[(table.dimension==dimension)&(table.method==method)].set_index('group').reindex(order);y=data[metric].to_numpy(float);ax.plot(x,y,'o-',label=LABELS[method],color=COLORS[method],lw=2.3)
        if lo and hi:
            low=data[lo].to_numpy(float);high=data[hi].to_numpy(float);ax.vlines(x,low,high,color=COLORS[method],alpha=.5,lw=1)
    for group in order:
        d=table[(table.dimension==dimension)&(table.method=='spatial')&(table.group==group)];counts.append(f'{group}\n{int(d.scenarios.iloc[0])} scenarios / {int(d.original_maps.iloc[0])} maps' if len(d) else group+'\nNo samples')
    ax.set_xticks(x,counts,fontsize=10);ax.set(ylabel=ylabel,title=title);ax.axhline(0,color='#66717e',lw=1);ax.legend(ncol=3,loc='best');ax.grid(axis='y',alpha=.18);fig.tight_layout();export(fig,filename)

def figures():
    if (ROOT/'results/figures_complete.json').exists():return
    stage('presentation figures');plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False});table=pd.read_csv(ROOT/'results/subgroup_metrics.csv');individual=pd.read_csv(ROOT/'results/individual_scenarios.csv');contrast=pd.read_csv(ROOT/'results/paired_contrasts.csv')
    line(table,'visibility',VIS[:6],'global_ap_gain_pp','global_gain_ci_low_pp','global_gain_ci_high_pp','Forecast improvement versus initial recorded-fire visibility · 20% recovery','01_visibility_global_ap','Global pooled-pixel AP improvement (percentage points)')
    line(table,'visibility',VIS[:6],'mean_individual_ap_gain_pp','macro_gain_ci_low_pp','macro_gain_ci_high_pp','Individual-scenario AP improvement · paired map-bootstrap95%intervals','01b_visibility_mean_ap','Mean defined individual AP improvement (percentage points)')
    discover=table.copy()
    for col in ['hidden_fire_recovery_rate','recovery_ci_low','recovery_ci_high']:discover[col]=discover[col]*100
    line(discover,'visibility',VIS[:6],'hidden_fire_recovery_rate','recovery_ci_low','recovery_ci_high','Hidden recorded fire recovered · 20% observation budget · 100% visibility = N/A','02_hidden_fire_recovery','Hidden recorded fire recovered (%)')
    line(table,'size',SIZE[:4],'global_ap_gain_pp','global_gain_ci_low_pp','global_gain_ci_high_pp','Forecast improvement versus observed fire size · size does not establish fire age','03_fire_size_global_ap','Global pooled-pixel AP improvement (percentage points)')
    for comparator,label in [('none','initial forecast'),('random','random'),('uncertainty','uncertainty'),('linear','linear')]:
        grid=np.full((4,6),np.nan);annotations=np.empty((4,6),object)
        for i,sz in enumerate(SIZE[:4]):
            for j,vis in enumerate(VIS[:6]):
                d=contrast[(contrast.dimension=='joint')&(contrast.group==sz+' | '+vis)&(contrast.comparator==comparator)]
                if not len(d):annotations[i,j]='No samples';continue
                r=d.iloc[0];annotations[i,j]=f"n={int(r.scenarios)}, maps={int(r.original_maps)}\n"+('Sparse' if r['sparse'] else f'{r.spatial_ap_difference_pp:+.2f} pp')
                if not r['sparse']:grid[i,j]=r.spatial_ap_difference_pp
        fig,ax=plt.subplots(figsize=(14,6));scale=max(float(np.nanmax(abs(grid))) if np.isfinite(grid).any() else 1,1);im=ax.imshow(np.ma.masked_invalid(grid),cmap='RdBu_r',vmin=-scale,vmax=scale,aspect='auto');ax.set_xticks(range(6),VIS[:6]);ax.set_yticks(range(4),SIZE[:4]);ax.set(title='Spatial CNN minus '+label+' · joint size/visibility · global AP percentage points',xlabel='Initial recorded-fire visibility')
        for i in range(4):
            for j in range(6):ax.text(j,i,annotations[i,j],ha='center',va='center',fontsize=10,color='black',bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=2))
        fig.colorbar(im,ax=ax,label='Absolute AP percentage points');fig.tight_layout();export(fig,'04_joint_'+comparator)
    overall=table[table.dimension=='overall'].set_index('method').loc[METHODS];fig,ax=plt.subplots(figsize=(11,5));bottom=np.zeros(5)
    for col,label,color in [('improved_percent','Improves','#169e83'),('unchanged_percent',f'Unchanged (|ΔAP|≤{TOL:g})','#a7afbb'),('deteriorated_percent','Worsens','#dc6670')]:
        ax.bar([LABELS[n] for n in METHODS],overall[col],bottom=bottom,color=color,label=label);bottom+=overall[col]
    for i,(_,r) in enumerate(overall.iterrows()):ax.text(i,101,f'{int(r.improved_count)}/{int(r.unchanged_count)}/{int(r.deteriorated_count)}\nN={int(r.ap_defined_scenarios)}',ha='center',fontsize=10)
    ax.set(ylim=(0,117),ylabel='Defined individual scenarios (%)',title='How often does acquisition help? Counts above bars: improved / unchanged / worsened');ax.legend(ncol=3,loc='lower center');export(fig,'05_reliability')
    fig,ax=plt.subplots(figsize=(12,5));values=[individual[(individual.method==n)].ap_gain.dropna()*100 for n in METHODS];box=ax.boxplot(values,tick_labels=[LABELS[n] for n in METHODS],patch_artist=True,showfliers=True)
    for patch,n in zip(box['boxes'],METHODS):patch.set_facecolor(COLORS[n]);patch.set_alpha(.6)
    ax.axhline(0,color='#66717e');ax.set(ylabel='Individual AP change (percentage points)',title='Individual outcomes include positive, negative and outlier cases; AP-undefined cases excluded');export(fig,'06_individual_distribution')
    zero=table[(table.dimension=='visibility')&(table.group=='0%')].set_index('method').reindex(METHODS);fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,col,scale,title in [(axes[0],'probability_any_fire_recovered',100,'At least one hidden fire pixel found (%)'),(axes[1],'hidden_fire_recovery_rate',100,'Hidden fire pixels recovered (%)'),(axes[2],'global_ap_gain_pp',1,'Global AP gain (percentage points)')]:
        ax.bar(range(5),zero[col]*scale,color=[COLORS[n] for n in METHODS]);ax.set_xticks(range(5),[LABELS[n] for n in METHODS],rotation=35,ha='right',fontsize=10);ax.set_title(title,fontsize=12);ax.axhline(0,color='#66717e')
    fig.suptitle(f'Completely hidden recorded fire · {int(zero.scenarios.iloc[0])} scenarios / {int(zero.original_maps.iloc[0])} maps');fig.tight_layout();export(fig,'07_completely_hidden')
    budgets=pd.read_csv(P2/'results/test_metrics.csv');fig,ax=plt.subplots(figsize=(12,6));initial=budgets[budgets.method=='none'].global_ap.iloc[0];full=budgets[budgets.method=='full'].global_ap.iloc[0]
    for n in METHODS:
        d=budgets[budgets.method==n].sort_values('budget');ax.plot([0]+list(d.budget*100),[initial]+list(d.global_ap),'o-',label=LABELS[n],color=COLORS[n],lw=2.3)
    ax.axhline(full,ls='--',color=COLORS['full'],label='Full recoverable information');ax.set(xlabel='Initially missing recoverable observations recovered (%)',ylabel='Global pixel AP',title='Saved Phase2budget curves · 199maps / 597scenarios · no budget evaluation rerun');ax.legend(ncol=2);export(fig,'08_budget_curves')
    names=['none']+METHODS+['full'];values=[initial]+[float(budgets[(budgets.method==n)&(budgets.budget==.2)].global_ap.iloc[0]) for n in METHODS]+[full];fig,ax=plt.subplots(figsize=(13,6));bars=ax.bar(range(len(names)),values,color=[COLORS[n] for n in names]);ax.set_xticks(range(len(names)),[LABELS[n] for n in names],rotation=15,ha='right');ax.set(ylim=(0,max(values)*1.18),ylabel='Global pixel AP (not accuracy)',title='Aggregate project result · Phase2test cohort · 20% missing-information recovery')
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.004,f'{value:.6f}\n{100*(value-initial):+.2f} pp',ha='center',fontsize=11)
    export(fig,'10_aggregate_results');save(ROOT/'results/figures_complete.json',dict(complete=True,formats=['PNG180dpi','SVG'],no_smoothing=True))

def demos():
    if (ROOT/'results/demo_manifest.json').exists():return
    catalog=pd.read_csv(ROOT/'results/scenario_catalog.csv');rows=pd.read_csv(ROOT/'results/individual_scenarios.csv');pivot=rows.pivot(index=['index','scenario'],columns='method',values='ap_gain');meta=catalog.set_index(['index','scenario']).join(pivot,rsuffix='_gain');usable=meta[meta.spatial.notna()];partial=usable[(usable.visible_fire_count>0)&(usable.hidden_fire_count>0)];positive=partial[(partial.original_fire_count>=21)&(partial.spatial>.01)&((partial.spatial-partial.random)>.01)]
    candidates={};candidates['A']=positive.sort_values('spatial').tail(1)
    typical=partial[partial.fire_size==SIZE[2]];typical=typical if len(typical) else usable;candidates['B']=typical.iloc[[(typical.spatial-typical.spatial.median()).abs().argmin()]]
    candidates['C']=usable[usable.visibility=='0%'].sort_values('original_fire_count').tail(1);candidates['D']=usable[usable.original_fire_count>=6].sort_values('spatial').head(1);candidates['E']=usable[usable.visibility=='100%'].sort_values('original_fire_count').tail(1)
    labels=dict(A='Strong positive selected case',B='Typical medium/partial-visibility case',C='Completely hidden fire',D='Failure case',E='All recorded active fire visible');output=[]
    for letter,case in candidates.items():
        if not len(case):output.append(dict(example=letter,available=False,reason='No measured scenario satisfies the predefined demonstration condition.'));continue
        index,j=case.index[0];row=case.iloc[0];s=ev.scenario(int(index),int(j),'test');record=dict(example=letter,available=True,title=labels[letter],case_id=row.case_id,index=int(index),scenario=int(j),split='test',model_bundle='Final spatial model',pattern=s['kind'],seed=s['seed'],hidden_fraction=s['fraction'],recovery_budget=.2,geographical_missingness=row.geographical_missingness,original_fire_count=int(row.original_fire_count),visible_fire_count=int(row.visible_fire_count),hidden_fire_count=int(row.hidden_fire_count),initial_fire_visibility=row.initial_fire_visibility,initial_ap=row.initial_ap,strategies=METHODS,selection_note='Post-evaluation presentation selection; not an unbiased sample or new test.')
        subset=rows[(rows['index']==index)&(rows.scenario==j)&rows.method.isin(METHODS)];record['outputs']={r.method:dict(updated_ap=r.ap,ap_gain=r.ap_gain,recovered_fire_count=int(r.recovered_fire_count),surveyed_pixels=int(r.cost_pixels)) for r in subset.itertuples()};output.append(record)
        with np.load(P2/'data/scenarios/test'/f'{index:05d}.npz') as old,np.load(ROOT/'cache'/f'{index:05d}.npz') as new:
            cur=old['current'];partial_map=np.where(old['x'][j,14]>0,old['x'][j,13],-1);fig,axes=plt.subplots(3,3,figsize=(14,13));observations=[cur,partial_map,old['target']]
            for ax,im,title in zip(axes[0],observations,['Original current observations','Incomplete current observations','Actual next-day observations']):ax.imshow(im,cmap=ListedColormap(['#8d9aaf','#142035','#f68b4e']),vmin=-1,vmax=1);ax.set_title(title)
            ax=axes[1,0];ax.imshow(old['prob'][j],cmap='inferno',vmin=0,vmax=1);ax.set_title(f'Initial forecast · AP {row.initial_ap:.3f}')
            for ax,k,n in zip(list(axes.ravel()[4:]),range(5),METHODS):
                ax.imshow(new['probability'][j,k],cmap='inferno',vmin=0,vmax=1);yy,xx=np.where(new['selected'][j,k]);ax.scatter(xx,yy,c='#29ccbc',s=.4,alpha=.65);r=record['outputs'][n];ax.set_title(f"{LABELS[n]} · AP {r['updated_ap']:.3f}\n{r['recovered_fire_count']}fire pixels recovered",fontsize=11)
            for ax in axes.ravel():ax.set_xticks([]);ax.set_yticks([])
            fig.suptitle(f"Example {letter}: {labels[letter]} · patch {index}, variant {j}\nRetrospective selected demonstration · {row.visible_fire_count}/{row.original_fire_count}fire pixels visible; budget20%of missing known pixels",fontsize=14);fig.subplots_adjust(top=.91,hspace=.19,wspace=.06);export(fig,f'demo_{letter}')
    save(ROOT/'results/demo_manifest.json',output)
if __name__=='__main__':figures();demos()

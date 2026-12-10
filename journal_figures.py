"""Generate publication-width figures from the recorded CSVs. No generated illustration models."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import topology
R=Path(__file__).resolve().parent;F=R/'journal_figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'savefig.bbox':'tight'})
def save(fig,name):fig.tight_layout();fig.savefig(F/(name+'.pdf'));fig.savefig(F/(name+'.png'),dpi=300);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(4.55,1.8),sharey=True)
for k,ax in enumerate(axs):
 ax.imshow(topology(k)[0],aspect='auto',cmap='Greys',vmin=0,vmax=1);ax.set_yticks([0,2,4]);ax.set_xticks([0,5,11]);ax.set_title(f'Topology {k+1}',fontsize=9.5);ax.grid(False)
axs[0].set_ylabel('Route index');axs[1].set_xlabel('Service index');save(fig,'topologies')
d=pd.read_csv(R/'results/summary_5min.csv').set_index('method');ci=pd.read_csv(R/'results/confidence_intervals.csv');ci=ci[ci.metric=='ndcg3'].set_index('method');idx=d.ndcg3.sort_values().index;val=d.loc[idx,'ndcg3'];fig,ax=plt.subplots(figsize=(4.55,3.8));labels={'Current bad exposure':'Bad exposure','Static centrality':'Centrality','No path features':'No path features','Random forest':'Random forest','Equal ensemble':'Equal mixture','Frozen ensemble':'Frozen mixture'};ax.barh([labels.get(x,x) for x in idx],val,color=['#2b6b86' if x=='AIM' else '.72' for x in idx],xerr=np.maximum(0,np.array([val-ci.loc[idx,'low'],ci.loc[idx,'high']-val])),capsize=2);ax.set_xlim(0,1.03);ax.set_xlabel('NDCG@3 (95% interval)');save(fig,'ranking')
d=pd.read_csv(R/'results/horizons.csv');fig,ax=plt.subplots(figsize=(4.55,3.15));names=['AIM','Equal ensemble','Random forest','Error count'];styles=['-','--','-.',':'];
for name,sty in zip(names,styles):
 z=d[d.method==name].sort_values('horizon_index');ax.plot([1,5,10],100*z.regret,marker='o',linestyle=sty,label=name)
ax.set(xlabel='Forecast horizon (minutes)',ylabel='Mean regret (pp)',xticks=[1,5,10]);ax.legend(fontsize=9,ncol=2,loc='upper left');save(fig,'horizons')
d=pd.read_csv(R/'results/partial_feedback_summary.csv').set_index('method');names=['Error count','Current bad exposure','Single-action outcome','Full outcome','Paired impact'];fig,ax=plt.subplots(figsize=(4.55,2.7));ax.barh(['Error count','Bad exposure','Single action','Full outcome','Paired impact'],100*d.loc[names,'regret'],color=['.65','.65','#2b6b86','.65','.65']);ax.set_xlabel('First-action regret (pp)');save(fig,'partial_regret')
d=pd.read_csv(R/'results/process_http_contrasts.csv');fig,ax=plt.subplots(figsize=(4.55,2.9));ax.boxplot([100*d[d.type==x].net for x in ['error','delay+error','decoy']],tick_labels=['Error','Delay + error','Decoy'],showmeans=True);ax.axhline(0,color='.5',linestyle='--');ax.set_ylabel('Net recovery (pp)');save(fig,'process_http')
# Two actual-transfer experiments. Separate panels preserve differences in methods.
a=pd.read_csv(R/'results/http_transfer_summary.csv').set_index('method');b=pd.read_csv(R/'results/http_calibrated_summary.csv').set_index('method');names=['Error count','Current bad exposure','Local severity','Transferred impact model','Local calibrated ridge'];fig,ax=plt.subplots(figsize=(4.55,3.0));y=np.arange(len(names));ax.barh(y-.17,[100*a.loc[n,'regret'] if n in a.index else 0 for n in names],height=.3,label='Transfer test',color='.65');ax.barh(y+.17,[100*b.loc[n,'regret'] for n in names],height=.3,label='Calibration test',color='#2b6b86');ax.set_yticks(y,['Error count','Bad exposure','Severity','Source model','Local ridge']);ax.text(.3,4-.17,'not tested',va='center',fontsize=8);ax.set_xlabel('First-action regret (pp)');ax.legend(loc='lower right',fontsize=8);save(fig,'transfer_comparison')

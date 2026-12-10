"""Held-out topology evaluation with one randomly logged training action per episode."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from experiment import episode,FEATURES,RES,FIG,metrics
import pandas as pd,numpy as np,json
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib.pyplot as plt
SEEDS=(5801,5803,5807); N=160

def features(x):
 c=np.concatenate([x.mean(1),x.max(1)],1); xx=np.concatenate([x,np.zeros((len(x),1,x.shape[-1]))],1)
 return np.concatenate([xx,np.repeat(c[:,None,:],6,1),np.broadcast_to(np.array([0,0,0,0,0,1])[None,:,None],(len(x),6,1))],2)
def model(x,y):
 return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=1.,random_state=83).fit(x,y)
def main():
 d=pd.read_csv(RES/'features_targets.csv').sort_values(['topology','seed','episode','service']); m=pd.DataFrame(json.loads((RES/'episodes.json').read_text())).sort_values(['topology','seed','episode']); X=d[FEATURES].to_numpy().reshape(-1,5,len(FEATURES)); Y=d.target_5min.to_numpy().reshape(-1,5); b=np.array([x[1] for x in m.future_bad])/np.array([x[1] for x in m.future_requests]); outcome=np.column_stack([b[:,None]-Y,b]); F=features(X); K=m.topology.to_numpy(); rng=np.random.default_rng(20261210); log=rng.integers(0,6,len(X)); idx=np.arange(len(X)); rows=[]; pred=[]; counts=[]
 for k in range(3):
  tr=K!=k; train=np.where(tr)[0]; a=model(F[train,log[train]],outcome[train,log[train]]); full=model(F[tr].reshape(-1,F.shape[-1]),outcome[tr].ravel()); paired=model(X[tr].reshape(-1,X.shape[-1]),Y[tr].ravel())
  for seed in SEEDS:
   gen=np.random.default_rng(seed+100000*k); eps=[episode(gen,k,e) for e in range(N)]; z=np.stack([e[0] for e in eps]); y=np.stack([e[1][:,1] for e in eps]); meta=[e[2] for e in eps]; b0=np.array([e['future_bad'][1]/e['future_requests'][1] for e in meta]); o=np.column_stack([b0[:,None]-y,b0]); f=features(z); p=np.clip(a.predict(f.reshape(-1,f.shape[-1])).reshape(-1,6),0,1); pf=np.clip(full.predict(f.reshape(-1,f.shape[-1])).reshape(-1,6),0,1); pp=np.clip(paired.predict(z.reshape(-1,z.shape[-1])).reshape(-1,5),0,1); testlog=np.random.default_rng(seed+93000*k).integers(0,6,N); ix=np.arange(N); counts.append([k,seed,N,sum(e['requests'] for e in meta),sum(e['future_requests'][1] for e in meta)])
   scores={'Single-action outcome':p[:,5,None]-p[:,:5],'Full outcome':pf[:,5,None]-pf[:,:5],'Paired impact':pp,'Error count':z[:,:,10],'Current bad exposure':z[:,:,9]}
   for name,s in scores.items():
    choose=s.argmax(1); actual=o[ix,choose]; logobs=o[ix,testlog]; ips=6*(testlog==choose)*logobs; dr=p[ix,choose]+6*(testlog==choose)*(logobs-p[ix,testlog])
    for j in range(N):
     nd,top,reg,*_=metrics(y[j],s[j]); rows.append([k,seed,j,name,nd,top,reg,y[j,choose[j]],actual[j],ips[j],dr[j],int(testlog[j]==choose[j])]);
     for c in range(5): pred.append([k,seed,j,name,c,s[j,c],y[j,c],b0[j],testlog[j],logobs[j]])
 cols=['topology','seed','episode','method','ndcg3','top1','regret','gain','actual_bad','ips_bad','dr_bad','match']; r=pd.DataFrame(rows,columns=cols); r.to_csv(RES/'partial_feedback_episodes.csv',index=False); pd.DataFrame(pred,columns=['topology','seed','episode','method','candidate','score','target','factual_bad','logged_action','logged_bad']).to_csv(RES/'partial_feedback_predictions.csv',index=False); pd.DataFrame(counts,columns=['topology','seed','episodes','requests','future_requests']).to_csv(RES/'partial_feedback_counts.csv',index=False)
 pd.DataFrame({'topology':K,'episode':m.episode,'seed':m.seed,'action':log,'observed_bad':outcome[idx,log],'propensity':1/6}).to_csv(RES/'partial_feedback_training_log.csv',index=False)
 g=r.groupby(['topology','seed','method'])[['ndcg3','top1','regret','gain','actual_bad','ips_bad','dr_bad','match']].mean(); summ=g.groupby('method').mean(); summ.to_csv(RES/'partial_feedback_summary.csv'); g.to_csv(RES/'partial_feedback_streams.csv'); r.groupby(['topology','method'])[['ndcg3','regret','gain']].mean().to_csv(RES/'partial_feedback_topologies.csv')
 a=g.xs('Single-action outcome',level='method'); rng=np.random.default_rng(91); bi=rng.integers(0,len(a),(10000,len(a))); out=[]
 for name in scores:
  q=g.xs(name,level='method').reindex(a.index); v=(a-q).to_numpy(); lo,hi=np.quantile(v[bi].mean(1),[.025,.975],axis=0)
  for j,c in enumerate(a.columns):out.append([name,c,v[:,j].mean(),lo[j],hi[j]])
 pd.DataFrame(out,columns=['baseline','metric','difference','low','high']).to_csv(RES/'partial_feedback_ci.csv',index=False)
 names=['Error count','Current bad exposure','Single-action outcome','Full outcome','Paired impact']; short=['Error count','Bad exposure','Single action','Full outcome','Paired impact']; plt.rcParams.update({'font.size':10}); fig,ax=plt.subplots(figsize=(6.4,3.2)); ax.barh(short,100*summ.loc[names,'regret'],color=['.65','.65','#286887','.65','.65']); ax.set_xlabel('Mean first-action regret (percentage points)'); fig.tight_layout(); fig.savefig(FIG/'partial_regret.pdf'); fig.savefig(FIG/'partial_regret.png',dpi=200); plt.close(fig)
 fig,ax=plt.subplots(figsize=(6.4,3.2)); xx=np.arange(len(names))
 for off,c,label,mark in [(-.18,'actual_bad','Replay truth','o'),(0,'ips_bad','IPS','s'),(.18,'dr_bad','DR','^')]:ax.scatter(xx+off,100*summ.loc[names,c],label=label,marker=mark)
 ax.set_xticks(xx,short,rotation=20,ha='right'); ax.set_ylabel('Residual bad requests (%)'); ax.legend(ncol=3); fig.tight_layout(); fig.savefig(FIG/'partial_ope.pdf'); fig.savefig(FIG/'partial_ope.png',dpi=200); plt.close(fig); print(summ.to_string()); print('counts',np.sum(np.array(counts)[:,2:],axis=0))
if __name__=='__main__':main()

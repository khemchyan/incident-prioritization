"""Synthetic request-level experiment; not production measurements.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import json,time,platform
import numpy as np,pandas as pd,scipy,sklearn
from functools import lru_cache
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parent; RES=ROOT/'results'; FIG=ROOT/'figures'; RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
S=12; OBS=4; HORIZONS=(2,10,20); TRAIN=60; VALID=20; TEST=80; SEEDS=(1729,2718,3141)
ROUTES=[[[0,1,3,7],[0,1,4,8],[0,2,5,8,9],[0,2,6,10],[0,3,5,11],[0,4,6,9]],[[0,1,4,7,10],[0,2,4,8,10],[0,3,5,8,11],[0,1,6,9],[0,2,6,9,11],[0,3,7,10]],[[0,1,2,3,4],[0,1,5,6],[0,2,7,8],[0,3,9,10],[0,4,5,11],[0,6,7,10,11]]]
FEATURES=['error_rate','delay_excess','error_growth','delay_growth','utilization','trace_exposure','bad_trace_rate','exposure_x_error','exposure_x_delay','exposure_x_bad','log_error_count','trace_coverage','mean_path_length','overlap','arrival_growth','log_arrivals','static_centrality','exposure_growth','local_missing']
METHODS=['Error count','Local severity','Static centrality','Current bad exposure','Ridge','Random forest','HistGB','Rolling ridge','Equal ensemble','Frozen ensemble','No path features','AIM']
EXPERTS=['Ridge','Rolling ridge','HistGB']; NO_PATH=[0,1,2,3,4,10,11,14,15,18]
@lru_cache(maxsize=3)
def topology(k):
    A=np.zeros((6,S),bool); G=np.zeros((S,S))
    for r,p in enumerate(ROUTES[k]):
        A[r,p]=True
        for a,b in zip(p,p[1:]): G[a,b]=1
    T=G/np.maximum(G.sum(1,keepdims=True),1); T[G.sum(1)==0]=1/S; pr=np.full(S,1/S)
    for _ in range(100): pr=.15/S+.85*T.T@pr
    return A,pr

def episode(rng,k,ep):
    A,pr=topology(k); B=OBS+max(HORIZONS); regime=int(ep>=TRAIN+VALID+TEST//2)
    nf=int(rng.integers(2,5)); faults=rng.choice(np.arange(1,S),nf,replace=False); decoys=rng.choice(np.setdiff1d(np.arange(1,S),faults),5-nf,replace=False); cand=np.sort(np.r_[faults,decoys]); kinds=rng.integers(0,3,nf); profiles=rng.integers(0,3,nf); severity=rng.uniform(.25,1.,nf)
    base=rng.uniform(8,25,S); cap=rng.uniform(48,125,S); cap[0]=160; slo=A@base+rng.uniform(32,85,6)
    mix0=rng.dirichlet(np.array([3,2,2,2,1,1]) if not regime else np.array([1,1,2,2,3,3])); mix1=rng.dirichlet(np.ones(6)*1.5); load=rng.uniform(65,145); trend=rng.uniform(-.25,.55); sample=rng.choice([.15,.4,1.],p=[.2,.3,.5]); missing=rng.random(S)<.10
    ln,le,ld,util,tn,tb,tl,to=[np.zeros((OBS,S)) for _ in range(8)]; totals=np.zeros(OBS); traces=np.zeros(OBS); saved=np.zeros((B,5),int); requests=np.zeros(B,int); bad_total=np.zeros(B,int); healthy_total=np.zeros(B,int)
    for t in range(B):
        a=t/(B-1); shift=a*(.3 if not regime else .8); mix=(1-shift)*mix0+shift*mix1; n=max(20,rng.poisson(load*(1+trend*a)*rng.lognormal(0,.12))); routes=rng.choice(6,n,p=mix); mask=A[routes]; counts=mask.sum(0); rho=counts/cap; q=1+1.1*np.maximum(rho-.45,0)**2+1.8*np.maximum(rho-1,0)**2
        base_lat=rng.lognormal(np.log(base),.35,(n,S))*q; base_err=rng.random((n,S))<(.002+.008*np.maximum(rho-1,0)); add=np.zeros((n,S)); err=base_err.copy()
        for j,i in enumerate(faults):
            x=(t+1)/OBS
            if profiles[j]==0: mult=1. if not regime else max(.08,1.4-.16*x)
            elif profiles[j]==1: mult=min(2.3,.45+.48*x)
            else: mult=max(.06,1.4-.24*x) if not regime else max(.03,1.65-.54*x)
            level=severity[j]*mult*rng.lognormal(0,.18)
            if kinds[j] in (0,2): err[:,i]|=rng.random(n)<min(.92,.32*level)
            if kinds[j] in (1,2): add[:,i]=rng.lognormal(np.log(45*level+1),.55,n)*(1+.5*max(rho[i]-.7,0))
        lat=base_lat+add; E=err&mask; L=(lat*mask).sum(1); ec=E.sum(1); bad=(ec>0)|(L>slo[routes]); healthy=((base_err&mask).sum(1)>0)|((base_lat*mask).sum(1)>slo[routes]); requests[t]=n; bad_total[t]=bad.sum(); healthy_total[t]=healthy.sum()
        for j,i in enumerate(cand):
            cf=(ec-E[:,i]+(base_err[:,i]&mask[:,i])>0)|(L-add[:,i]*mask[:,i]>slo[routes]); saved[t,j]=np.sum(bad&~cf); assert not np.any(cf&~bad)
        if t<OBS:
            totals[t]=n; ln[t]=counts; le[t]=E.sum(0); ld[t]=((lat/base-1).clip(0,10)*mask).sum(0); util[t]=rho; select=rng.random(n)<sample; tm=mask[select]; traces[t]=select.sum(); tn[t]=tm.sum(0); tb[t]=(tm&bad[select,None]).sum(0); tl[t]=(tm*tm.sum(1)[:,None]).sum(0); to[t]=(tm*tm[:,cand].sum(1)[:,None]).sum(0)
    er=le/np.maximum(ln,1); de=ld/np.maximum(ln,1); ex=tn/np.maximum(traces[:,None],1); e=er.mean(0); d=de.mean(0); eg=er[2:].mean(0)-er[:2].mean(0); dg=de[2:].mean(0)-de[:2].mean(0); count=le.sum(0)
    for a in [e,d,eg,dg,count]: a[missing]=0
    exposure=tn.sum(0)/max(traces.sum(),1); br=tb.sum(0)/np.maximum(tn.sum(0),1)
    X=np.column_stack([e,d,eg,dg,util.mean(0),exposure,br,exposure*e,exposure*d,exposure*br,np.log1p(count),np.full(S,traces.sum()/totals.sum()),tl.sum(0)/np.maximum(tn.sum(0),1),to.sum(0)/np.maximum(tn.sum(0),1),np.full(S,(totals[2:].mean()-totals[:2].mean())/max(totals[:2].mean(),1)),np.full(S,np.log1p(totals.mean())),pr,ex[2:].mean(0)-ex[:2].mean(0),missing])[cand]
    Y=np.stack([saved[OBS:OBS+h].sum(0)/requests[OBS:OBS+h].sum() for h in HORIZONS],1)
    return X,Y,dict(candidates=cand.tolist(),faults=faults.tolist(),kinds=kinds.tolist(),profiles=profiles.tolist(),sample=float(sample),missing=int(missing[cand].sum()),regime=regime,requests=int(requests.sum()),future_requests=[int(requests[OBS:OBS+h].sum()) for h in HORIZONS],future_bad=[int(bad_total[OBS:OBS+h].sum()) for h in HORIZONS],future_healthy_bad=[int(healthy_total[OBS:OBS+h].sum()) for h in HORIZONS])

def fit_ridge(X,y):
    mu=X.mean(0); sd=np.maximum(X.std(0),1e-4); a=(X-mu)/sd; intercept=y.mean(); coef=np.linalg.solve(a.T@a+12*np.eye(a.shape[1]),a.T@(y-intercept))
    return lambda z: np.clip(((z-mu)/sd)@coef+intercept,0,1)
def metrics(y,p):
    order=np.argsort(-p,kind='stable'); ideal=np.sort(y)[::-1]; den=(ideal[:3]/np.log2(np.arange(2,5))).sum(); ndcg=(y[order[:3]]/np.log2(np.arange(2,5))).sum()/den if den>0 else np.nan; regret=ideal[0]-y[order[0]]; top=float(np.isclose(y[order[0]],ideal[0],atol=1e-12)); gain=y[order[0]]/ideal[0] if ideal[0]>0 else np.nan; r1=(y[:,None]>y[None,:]).sum(1)+.5*(y[:,None]==y[None,:]).sum(1); r2=(p[:,None]>p[None,:]).sum(1)+.5*(p[:,None]==p[None,:]).sum(1); r1=r1-r1.mean(); r2=r2-r2.mean(); denom=np.sqrt((r1@r1)*(r2@r2)); corr=(r1@r2)/denom if denom>0 else np.nan
    return ndcg,top,regret,gain,corr,np.mean(np.abs(y-p))
def stream(X,Y,meta,seed,k,h,delay=0,collect=False):
    y=Y[:,:,h]; tr=X[:TRAIN].reshape(-1,X.shape[-1]); ty=y[:TRAIN].ravel(); static=fit_ridge(tr,ty); no_path=fit_ridge(tr[:,NO_PATH],ty); rf=RandomForestRegressor(n_estimators=60,min_samples_leaf=5,random_state=seed,n_jobs=1).fit(tr,ty); gb=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=12,l2_regularization=1.,min_samples_leaf=12,random_state=seed).fit(tr,ty)
    rf_all=np.clip(rf.predict(X.reshape(-1,X.shape[-1])),0,1).reshape(len(X),5); gb_all=np.clip(gb.predict(X.reshape(-1,X.shape[-1])),0,1).reshape(len(X),5); cut=np.median(X[:TRAIN,:,15]); weights=np.ones((2,3))/3; frozen=None; pending=[]; rows=[]; pred_rows=[]; wr=[]
    for t in range(TRAIN,len(X)):
        matured=t-1-delay
        if matured>=TRAIN:
            pt,pe,g=pending[matured-TRAIN]; err=np.mean((pe-y[pt][None,:])**2,axis=1); v=weights[g]*np.exp(-80*err); weights[g]=.96*v/v.sum()+.04/3
        end=max(TRAIN,t-delay); start=max(0,end-40); rolling=fit_ridge(X[start:end].reshape(-1,X.shape[-1]),y[start:end].ravel()); z=X[t]; a=static(z); b=rolling(z); c=gb_all[t]; pe=np.stack([a,b,c]); g=int(z[0,15]>cut); pending.append((t,pe,g))
        if t==TRAIN+VALID: frozen=weights.copy()
        p={'Error count':z[:,10],'Local severity':z[:,0]+z[:,1]/(1+z[:,1]),'Static centrality':z[:,16],'Current bad exposure':z[:,9],'Ridge':a,'Random forest':rf_all[t],'HistGB':c,'Rolling ridge':b,'Equal ensemble':pe.mean(0),'Frozen ensemble':(frozen[g] if frozen is not None else weights[g])@pe,'No path features':no_path(z[:,NO_PATH]),'AIM':weights[g]@pe}
        if t<TRAIN+VALID: continue
        for method,v in p.items():
            rows.append([k,seed,h,t,delay,meta[t]['regime'],meta[t]['sample'],method,*metrics(y[t],v)])
            if collect:
                for j,s in enumerate(meta[t]['candidates']): pred_rows.append([k,seed,h,t,method,s,y[t,j],v[j]])
        wr.append([k,seed,h,t,delay,g,*weights[g]])
    return rows,pred_rows,wr
COLS=['topology','seed','horizon_index','episode','delay','regime','sample','method','ndcg3','top1','regret','gain','spearman','mae']
def main():
    tic=time.perf_counter(); rows=[]; preds=[]; weights=[]; records=[]; features=[]; delayrows=[]
    for k in range(3):
        for seed in SEEDS:
            rng=np.random.default_rng(seed+100000*k); eps=[episode(rng,k,e) for e in range(TRAIN+VALID+TEST)]; X=np.stack([e[0] for e in eps]); Y=np.stack([e[1] for e in eps]); meta=[e[2] for e in eps]
            for e,m in enumerate(meta):
                records.append(dict(topology=k,seed=seed,episode=e,**m))
                for j,s in enumerate(m['candidates']): features.append([k,seed,e,s,*X[e,j],*Y[e,j]])
            for h in range(3):
                r,p,w=stream(X,Y,meta,seed,k,h,collect=(h==1)); rows+=r; preds+=p; weights+=w
            r,_,w=stream(X,Y,meta,seed,k,1,delay=5); delayrows+=r; weights+=w
            print('completed',k,seed,flush=True)
    df=pd.DataFrame(rows,columns=COLS); dd=pd.DataFrame(delayrows,columns=COLS); w=pd.DataFrame(weights,columns=['topology','seed','horizon_index','episode','delay','group',*EXPERTS]); df.to_csv(RES/'episode_metrics.csv',index=False); dd.to_csv(RES/'delayed_metrics.csv',index=False); w.to_csv(RES/'weights.csv',index=False)
    pd.DataFrame(preds,columns=['topology','seed','horizon_index','episode','method','service','observed_target','prediction']).to_csv(RES/'predictions_5min.csv',index=False); pd.DataFrame(features,columns=['topology','seed','episode','service',*FEATURES,'target_1min','target_5min','target_10min']).to_csv(RES/'features_targets.csv',index=False); (RES/'episodes.json').write_text(json.dumps(records)); summary(df,dd,w,records)
    (RES/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),runtime_seconds=time.perf_counter()-tic),indent=2))
def summary(df,dd,w,records):
    d=df[df.horizon_index==1]; ms=['ndcg3','top1','regret','gain','spearman','mae']; mean=d.groupby('method')[ms].mean().reindex(METHODS); mean.loc[METHODS[:4],'mae']=np.nan; mean.to_csv(RES/'summary_5min.csv'); g=d.groupby(['topology','seed','method'])[ms].mean(); rng=np.random.default_rng(9881); streams=g.index.droplevel('method').unique(); idx=rng.integers(0,len(streams),(10000,len(streams))); ci=[]
    for m in METHODS:
        a=g.xs(m,level='method').reindex(streams).to_numpy(); b=np.nanmean(a[idx],axis=1)
        for j,s in enumerate(ms):
            if s=='mae' and m in METHODS[:4]: continue
            ci.append([m,s,*np.quantile(b[:,j],[.025,.975])])
    ci=pd.DataFrame(ci,columns=['method','metric','low','high']); ci.to_csv(RES/'confidence_intervals.csv',index=False); delta=[]
    for s in ['ndcg3','regret','mae']:
        for m in ['Ridge','Random forest','HistGB','Rolling ridge','Equal ensemble','Frozen ensemble','No path features','Current bad exposure']:
            if s=='mae' and m in METHODS[:4]: continue
            a=(g.xs('AIM',level='method')[s]-g.xs(m,level='method')[s]).reindex(streams).to_numpy(); lo,hi=np.quantile(a[idx].mean(1),[.025,.975]); delta.append([s,m,a.mean(),lo,hi])
    pd.DataFrame(delta,columns=['metric','baseline','difference','low','high']).to_csv(RES/'paired_differences.csv',index=False)
    for name,z,keys in [('horizons',df,['horizon_index','method']),('topologies',d,['topology','method']),('regimes',d,['regime','method']),('sampling',d,['sample','method']),('delay_summary',dd,['method'])]: z.groupby(keys)[ms].mean().to_csv(RES/(name+'.csv'))
    stats=dict(total_episodes=len(records),total_requests=sum(r['requests'] for r in records),test_episodes=sum(r['episode']>=TRAIN+VALID for r in records),test_future_requests_5min=sum(r['future_requests'][1] for r in records if r['episode']>=TRAIN+VALID),test_future_bad_5min=sum(r['future_bad'][1] for r in records if r['episode']>=TRAIN+VALID),test_future_healthy_bad_5min=sum(r['future_healthy_bad'][1] for r in records if r['episode']>=TRAIN+VALID),nonzero_test=int(d[d.method=='AIM'].ndcg3.notna().sum())); (RES/'counts.json').write_text(json.dumps(stats,indent=2)); print(mean.to_string(),stats,flush=True); plot(df,d,dd,w,mean,ci)
def plot(df,d,dd,w,mean,ci):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.bbox':'tight','axes.grid':True,'grid.alpha':.18})
    def save(fig,name): fig.savefig(FIG/(name+'.pdf')); fig.savefig(FIG/(name+'.png'),dpi=200); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,2.3)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,3)
    for x,t in [(0.25,'Observed prefix\n4 × 30 s'),(2.65,'Candidate features\nlocal + trace'),(5.05,'Adaptive mixture\n3 experts'),(7.45,'Rank by predicted\nrecoverable bad requests')]:
        ax.add_patch(FancyBboxPatch((x,1.5),2.15,.85,boxstyle='round,pad=.08',facecolor='#e8eef5',edgecolor='#46647e')); ax.text(x+1.075,1.925,t,ha='center',va='center',fontsize=9)
    for x in [2.4,4.8,7.2]: ax.annotate('',(x+.23,1.93),(x,1.93),arrowprops={'arrowstyle':'->'})
    ax.annotate('Matured paired-replay labels update the experts and mixture',xy=(6.1,1.44),xytext=(5.0,.45),ha='center',arrowprops={'arrowstyle':'->','connectionstyle':'arc3,rad=-.25'},fontsize=9); save(fig,'pipeline')
    fig,axs=plt.subplots(1,3,figsize=(8,2.35),sharey=True)
    for k,ax in enumerate(axs): ax.imshow(topology(k)[0],aspect='auto',cmap='Blues',vmin=0,vmax=1); ax.set_title(f'Topology {k+1}'); ax.set_xticks(range(0,12,2)); ax.set_xlabel('Service index'); ax.set_yticks(range(6)); ax.grid(False)
    axs[0].set_ylabel('Request route'); save(fig,'topologies')
    fig,ax=plt.subplots(figsize=(7.5,4.1)); order=mean.ndcg3.sort_values().index; vals=mean.loc[order,'ndcg3']; bounds=ci[ci.metric=='ndcg3'].set_index('method').loc[order]; ax.barh(order,vals,color=['#1f638c' if m=='AIM' else '#a4b5c4' for m in order],xerr=np.maximum(0,np.array([vals-bounds.low,bounds.high-vals])),capsize=2); ax.set_xlim(0,1.03); ax.set_xlabel('Mean NDCG@3 (95% stream-bootstrap interval)'); save(fig,'ranking')
    fig,ax=plt.subplots(figsize=(7,3)); sub=df.groupby(['horizon_index','method']).regret.mean()
    for m in ['AIM','HistGB','Rolling ridge','Ridge','Current bad exposure','Error count']: ax.plot([1,5,10],100*sub.xs(m,level='method').values,marker='o',label=m)
    ax.set(xlabel='Forecast horizon (minutes)',ylabel='Mean regret (percentage points)',xticks=[1,5,10]); ax.legend(ncol=2,fontsize=8); save(fig,'horizons')
    fig,ax=plt.subplots(figsize=(7,3)); sub=d.groupby(['episode','method']).ndcg3.mean().unstack()
    for m in ['AIM','HistGB','Rolling ridge','Equal ensemble']: ax.plot(np.arange(len(sub)),sub[m].rolling(15,min_periods=1).mean(),label=m)
    ax.axvline(TEST//2,color='black',linestyle='--',linewidth=1,label='Regime shift'); ax.set(xlabel='Test episode (15-episode trailing mean)',ylabel='NDCG@3',ylim=(0,1.03)); ax.legend(ncol=2,fontsize=8); save(fig,'drift')
    fig,ax=plt.subplots(figsize=(7,2.8)); z=w[(w.horizon_index==1)&(w.delay==0)].groupby('episode')[EXPERTS].mean(); ax.stackplot(np.arange(len(z)),z.T.values,labels=EXPERTS,alpha=.85); ax.axvline(TEST//2,color='black',linestyle='--',linewidth=1); ax.set(xlabel='Test episode',ylabel='Mean active-context weight',ylim=(0,1)); ax.legend(loc='upper center',ncol=3,fontsize=8); save(fig,'weights')
    fig,ax=plt.subplots(figsize=(7,3)); sub=d.groupby(['sample','method']).ndcg3.mean().unstack()
    for m in ['AIM','HistGB','Rolling ridge','No path features','Current bad exposure']: ax.plot(sub.index*100,sub[m],marker='o',label=m)
    ax.set(xlabel='Trace sampling probability (%)',ylabel='NDCG@3',ylim=(0,1.03)); ax.legend(ncol=2,fontsize=8); save(fig,'sampling')
    p=pd.read_csv(RES/'predictions_5min.csv'); fig,ax=plt.subplots(figsize=(6.6,3))
    for m in ['AIM','HistGB','Ridge','Rolling ridge']:
        z=p[p.method==m].copy(); z['bin']=pd.qcut(z.prediction,10,duplicates='drop'); z=z.groupby('bin',observed=True)[['prediction','observed_target']].mean(); ax.plot(z.prediction,z.observed_target,marker='o',label=m)
    mx=.25; ax.plot([0,mx],[0,mx],linestyle='--',color='gray'); ax.set(xlabel='Mean predicted recoverable fraction',ylabel='Mean observed fraction'); ax.legend(fontsize=8); save(fig,'calibration')
if __name__=='__main__': main()

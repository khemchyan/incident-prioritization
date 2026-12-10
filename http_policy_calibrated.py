"""Calibration follow-up: train on the previous 30 HTTP scenarios and test on 30 new scenarios in a local
multi-process nested-call application. Only previous HTTP scenarios are used for local calibration; none of the new scenarios is used for fitting.
Exploratory; not an external application or production test.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import asyncio,multiprocessing as mp,random,time,socket,json
from pathlib import Path
import numpy as np,pandas as pd,aiohttp
from aiohttp import web
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from process_http import get_ports,ROUTES
from experiment import fit_ridge
ROOT=Path(__file__).resolve().parent; RES=ROOT/'results'; FIG=ROOT/'figures'
SCENARIOS=30; N_PREFIX=32; N_FUTURE=48; REPS=2; SLO=25; CONC=6
FEATURES=['error_rate','delay_excess','trace_exposure','bad_trace_rate','exposure_x_error','exposure_x_delay','exposure_x_bad','mean_path_length','overlap']

def serve(i,ports):
 async def start(app):
  app['client']=aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10));yield;await app['client'].close()
 async def request(r):
  seq=list(map(int,r.query['path'].split(','))); req=int(r.query['rid']); bad=list(map(int,r.query['faults'].split(','))); fix=int(r.query['fix']); pos=seq.index(i); local_error=False; tick=time.perf_counter_ns()
  await asyncio.sleep(.001)
  if i in bad and i!=fix:
   v=random.Random(req*1009+i*3571).random()
   if i==bad[0]:local_error=v<.40
   else:await asyncio.sleep(.006+v*.008);local_error=v<.08
  own_ms=(time.perf_counter_ns()-tick)/1e6; traces=[[i,int(local_error),own_ms]]; fail=local_error
  if pos+1<len(seq):
   async with app['client'].get(f'http://127.0.0.1:{ports[seq[pos+1]]}/r',params=r.query) as resp:
    data=await resp.json();traces+=data['trace'];fail=fail or resp.status!=200
  return web.json_response({'trace':traces},status=503 if fail else 200)
 app=web.Application();app.cleanup_ctx.append(start);app.router.add_get('/r',request);web.run_app(app,host='127.0.0.1',port=ports[i],print=None,handle_signals=False,access_log=None)

async def run(ports):
 d=pd.read_csv(RES/'features_targets.csv');model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=1.,random_state=83).fit(d[FEATURES].to_numpy(),d.target_5min.to_numpy())
 training=pd.read_csv(RES/'http_transfer_predictions.csv'); training=training[training.method=='Transferred impact model']; local=fit_ridge(training[FEATURES].to_numpy(),training.target.to_numpy());
 rng=np.random.default_rng(44021);sem=asyncio.Semaphore(CONC);raw=[];pr=[];out=[];plans=[];cal=[]
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as cl:
  async def one(path,rid,faults,fix):
   async with sem:
    tick=time.perf_counter_ns()
    async with cl.get(f'http://127.0.0.1:{ports[path[0]]}/r',params={'path':','.join(map(str,path)),'rid':int(rid),'faults':','.join(map(str,faults)),'fix':int(fix)}) as resp:
     data=await resp.json();ms=(time.perf_counter_ns()-tick)/1e6;return (resp.status,ms,int(resp.status!=200 or ms>SLO),data['trace'])
  baseline=[]
  for i in range(6):
   obs=await asyncio.gather(*(one([i],j,[-2,-3],-1) for j in range(20)));v=[z[3][0][2] for z in obs];baseline.append(float(np.mean(v)));cal.extend([[i,j,ms] for j,ms in enumerate(v)])
  for sc in range(SCENARIOS):
   faults=rng.choice(np.arange(1,6),2,replace=False).tolist();dec=int(rng.choice([i for i in range(1,6) if i not in faults]));cand=sorted([*faults,dec]);actions=[-1,*cand];mix=rng.dirichlet(np.ones(5)*2); routes=rng.choice(5,N_PREFIX+N_FUTURE,p=mix);ids=rng.integers(1,2**28,N_PREFIX+N_FUTURE).tolist();plans.append({'scenario':sc,'faults':faults,'decoy':dec,'candidates':cand,'route_ids':routes.tolist(),'request_ids':ids,'route_mix':mix.tolist()})
   prefix=await asyncio.gather(*(one(ROUTES[routes[j]],ids[j],faults,-1) for j in range(N_PREFIX)))
   for j,z in enumerate(prefix):raw.append([sc,-1,-1,j,int(routes[j]),*z[:3],json.dumps(z[3])])
   X=[];freq=[];exposure=[];severity=[]
   for i in cand:
    sub=[(z, next(t for t in z[3] if t[0]==i)) for z in prefix if any(t[0]==i for t in z[3])];n=len(sub);err=sum(t[1] for z,t in sub);er=err/max(n,1);de=sum(min(10,max(0,t[2]/baseline[i]-1)) for z,t in sub)/max(n,1);ex=n/N_PREFIX;br=sum(z[2] for z,t in sub)/max(n,1);pl=sum(len(z[3]) for z,t in sub)/max(n,1);ov=sum(sum(t[0] in cand for t in z[3]) for z,t in sub)/max(n,1);X.append([er,de,ex,br,ex*er,ex*de,ex*br,pl,ov]);freq.append(err);exposure.append(ex*br);severity.append(er+de/(1+de))
   scores={'Transferred impact model':np.clip(model.predict(np.array(X)),0,1),'Error count':np.array(freq),'Current bad exposure':np.array(exposure),'Local severity':np.array(severity),'Local calibrated ridge':local(np.array(X))}
   targets=[]
   for rep in range(REPS):
    result={}
    for action in rng.permutation(actions):
     z=await asyncio.gather(*(one(ROUTES[routes[j]],ids[j],faults,int(action)) for j in range(N_PREFIX,N_PREFIX+N_FUTURE)));result[int(action)]=np.array([x[2] for x in z]);
     for j,x in enumerate(z,N_PREFIX):raw.append([sc,rep,int(action),j,int(routes[j]),*x[:3],json.dumps(x[3])])
    targets.append(np.array([(result[-1]-result[i]).mean() for i in cand]))
   y=np.mean(targets,axis=0)
   for name,score in scores.items():
    j=int(np.argmax(score));out.append([sc,name,cand[j],y[j],y.max()-y[j],int(np.isclose(y[j],y.max()))]);
    for q,i in enumerate(cand):pr.append([sc,name,i,score[q],y[q],*X[q]])
   if (sc+1)%10==0:print('completed scenario',sc+1,flush=True)
 df=pd.DataFrame(raw,columns=['scenario','rep','action','request','route','status','latency_ms','bad','trace']);df.to_csv(RES/'http_calibrated_requests.csv',index=False);pd.DataFrame(cal,columns=['service','request','local_ms']).to_csv(RES/'http_calibrated_calibration.csv',index=False);(RES/'http_calibrated_plans.json').write_text(json.dumps(plans));p=pd.DataFrame(pr,columns=['scenario','method','service','score','target',*FEATURES]);p.to_csv(RES/'http_calibrated_predictions.csv',index=False);a=pd.DataFrame(out,columns=['scenario','method','selected','gain','regret','top1']);a.to_csv(RES/'http_calibrated_metrics.csv',index=False);s=a.groupby('method')[['gain','regret','top1']].mean();s.to_csv(RES/'http_calibrated_summary.csv');tab=a.pivot(index='scenario',columns='method',values='regret');bt=np.random.default_rng(7901).integers(0,SCENARIOS,(10000,SCENARIOS));base=tab['Transferred impact model']; ci=[]
 for c in tab:
  dif=(base-tab[c]).to_numpy();lo,hi=np.quantile(dif[bt].mean(1),[.025,.975]);ci.append([c,dif.mean(),lo,hi])
 pd.DataFrame(ci,columns=['baseline','difference','low','high']).to_csv(RES/'http_calibrated_ci.csv',index=False)
 calls=int(sum(len(json.loads(x)) for x in df.trace)); stats={'scenarios':SCENARIOS,'prefix_per_scenario':N_PREFIX,'future_per_policy':N_FUTURE,'repetitions':REPS,'slo_ms':SLO,'concurrency':CONC,'end_user_executions':len(df),'service_calls':calls,'calibration_calls':len(cal),'prefix_executions':SCENARIOS*N_PREFIX,'future_executions':SCENARIOS*REPS*4*N_FUTURE,'baseline_local_ms':baseline,'negative_targets':int((p[p.method=='Transferred impact model'].target<0).sum())};(RES/'http_calibrated_counts.json').write_text(json.dumps(stats,indent=2));print(stats);print(s.to_string());print(pd.DataFrame(ci))
 plt.rcParams.update({'font.size':11});fig,ax=plt.subplots(figsize=(5.1,2.8));names=['Error count','Local severity','Current bad exposure','Transferred impact model','Local calibrated ridge'];labels=['Error count','Severity','Bad exposure','Transfer model','Local ridge'];ax.barh(labels,100*s.loc[names,'regret'],color=['.65','.65','.65','#286887','#59987d']);ax.set_xlabel('First-action regret (pp)');fig.tight_layout();fig.savefig(FIG/'http_calibrated_regret.pdf');fig.savefig(FIG/'http_calibrated_regret.png',dpi=200);plt.close(fig)
if __name__=='__main__':
 ports=get_ports();procs=[mp.Process(target=serve,args=(i,ports),daemon=True) for i in range(6)]
 for p in procs:p.start()
 try:
  for port in ports:
   for _ in range(100):
    try:
     with socket.create_connection(('127.0.0.1',port),timeout=.1):break
    except OSError:time.sleep(.05)
   else:raise RuntimeError('server not ready')
  asyncio.run(run(ports))
 finally:
  for p in procs:p.terminate()
  for p in procs:p.join()

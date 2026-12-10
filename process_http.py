"""Local multi-process HTTP validation. Six separate processes, nested service calls.
Synthetic workload, deterministic status faults, measured wall-clock latency. Not production.
"""
import asyncio, multiprocessing as mp, random, time, socket, json, os
from pathlib import Path
import numpy as np,pandas as pd,aiohttp
from aiohttp import web
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
ROUTES=[[0,1,3],[0,2,4],[0,1,5],[0,2,3,5],[0,4,5]]
def serve(i,ports):
 async def start(app):
  app['client']=aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
  yield
  await app['client'].close()
 async def request(r):
  seq=list(map(int,r.query['path'].split(','))); req=int(r.query['rid']); bad=list(map(int,r.query['faults'].split(','))); fix=int(r.query['fix']); pos=seq.index(i); fail=False
  await asyncio.sleep(.001)
  if i in bad and i!=fix:
   v=random.Random(req*1009+i*3571).random()
   if i==bad[0]: fail=v<.40
   else: await asyncio.sleep(.006+v*.008); fail=v<.08
  calls=1
  if pos+1<len(seq):
   async with app['client'].get(f'http://127.0.0.1:{ports[seq[pos+1]]}/r',params=r.query) as resp:
    data=await resp.json(); calls+=data['calls']; fail=fail or resp.status!=200
  return web.json_response({'calls':calls},status=503 if fail else 200)
 app=web.Application();app.cleanup_ctx.append(start);app.router.add_get('/r',request);web.run_app(app,host='127.0.0.1',port=ports[i],print=None,handle_signals=False,access_log=None)
def get_ports():
 ss=[]
 for _ in range(6):
  s=socket.socket();s.bind(('127.0.0.1',0));ss.append(s)
 p=[s.getsockname()[1] for s in ss]
 for s in ss:s.close()
 return p
async def run(ports):
 rng=np.random.default_rng(9017); rows=[]; plans=[]; sem=asyncio.Semaphore(6); SLO=35; N=48; reps=3; scenarios=12
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as cl:
  for sc in range(scenarios):
   faults=rng.choice(np.arange(1,6),2,replace=False).tolist(); dec=int(rng.choice([i for i in range(1,6) if i not in faults])); actions=[-1,*faults,dec]; mix=rng.dirichlet(np.ones(5)*2); routes=rng.choice(5,N,p=mix); ids=rng.integers(1,2**28,N).tolist(); plans.append({'scenario':sc,'faults':faults,'decoy':dec,'route_mix':mix.tolist(),'route_ids':routes.tolist(),'request_ids':ids})
   for rep in range(reps):
    for action in rng.permutation(actions):
     async def one(j):
      async with sem:
       rt=ROUTES[routes[j]]; tick=time.perf_counter_ns()
       async with cl.get(f'http://127.0.0.1:{ports[0]}/r',params={'path':','.join(map(str,rt)),'rid':ids[j],'faults':','.join(map(str,faults)),'fix':int(action)}) as res:
        b=await res.json(); latency=(time.perf_counter_ns()-tick)/1e6; return [sc,rep,int(action),j,int(routes[j]),res.status,latency,b['calls'],int(res.status!=200 or latency>SLO)]
     rows.extend(await asyncio.gather(*(one(j) for j in range(N))))
  df=pd.DataFrame(rows,columns=['scenario','rep','action','request','route','status','latency_ms','calls','bad']); df.to_csv(ROOT/'results/process_http_requests.csv',index=False); (ROOT/'results/process_http_plans.json').write_text(json.dumps(plans)); out=[]
  for (sc,rep),g in df.groupby(['scenario','rep']):
   f=g[g.action==-1].sort_values('request'); p=plans[sc]
   for action,h in g[g.action!=-1].groupby('action'):
    h=h.sort_values('request'); d=f.bad.to_numpy()-h.bad.to_numpy(); e=(f.status.to_numpy()!=200).astype(int)-(h.status.to_numpy()!=200).astype(int); out.append([sc,rep,action,'decoy' if action==p['decoy'] else ('error' if action==p['faults'][0] else 'delay+error'),d.mean(),e.mean(),(d==1).sum(),(d==-1).sum()])
  d=pd.DataFrame(out,columns=['scenario','rep','action','type','net','status_net','n10','n01']);d.to_csv(ROOT/'results/process_http_contrasts.csv',index=False); stats={'scenarios':scenarios,'repetitions':reps,'end_user_executions':len(df),'service_calls':int(df.calls.sum()),'slo_ms':SLO,'negative_contrasts':int((d.net<0).sum()),'processes':6,'groups':d.groupby('type')[['net','status_net']].agg(['mean','std']).to_dict()}; stats['groups']={str(k):v for k,v in stats['groups'].items()}; (ROOT/'results/process_http_summary.json').write_text(json.dumps(stats,indent=2)); print(stats); print(d.groupby('type')[['net','status_net']].mean())
  plt.rcParams.update({'font.size':10}); fig,ax=plt.subplots(figsize=(6.3,3.3)); groups=['error','delay+error','decoy']; vals=[d[d.type==x].net.to_numpy()*100 for x in groups]; ax.boxplot(vals,tick_labels=['Error','Delay + error','Decoy'],showmeans=True); ax.axhline(0,color='.5',linestyle='--');ax.set_ylabel('Paired net recovery (percentage points)');fig.tight_layout();fig.savefig(ROOT/'figures/process_http.pdf');fig.savefig(ROOT/'figures/process_http.png',dpi=200);plt.close(fig)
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

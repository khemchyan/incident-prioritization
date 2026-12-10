"""Loopback HTTP pilot: real sockets/elapsed times, controlled faults, no AIM training/test.
All services run as aiohttp servers in one Python event loop; this is NOT a deployed microservice cluster.
"""
import asyncio, json, time, random
from pathlib import Path
import aiohttp
from aiohttp import web
import numpy as np,pandas as pd
from experiment import ROUTES
ROOT=Path(__file__).resolve().parent; N=36; SLO=0.030; REPS=2; CONC=4
async def main():
    runners=[]; ports=[]; state={}; nservice=0
    async def handler(request):
        nonlocal nservice
        i=int(request.match_info['i']); j=int(request.query['r']); nservice+=1
        delay,err=state['base'][j,i]; fault_delay,fault_error=state['fault'][j,i]; restore=state['restore']==i
        await asyncio.sleep(float(delay+(0 if restore else fault_delay)))
        return web.Response(status=503 if err or (fault_error and not restore) else 200,text='x')
    for i in range(12):
        app=web.Application(); app.router.add_get('/{i}',handler); runner=web.AppRunner(app,access_log=None); await runner.setup(); site=web.TCPSite(runner,'127.0.0.1',0); await site.start(); runners.append(runner); ports.append(site._server.sockets[0].getsockname()[1])
    rows=[]; trace=[]; tic=time.perf_counter()
    try:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=CONC*12)) as client:
            async def request(j,path):
                start=time.perf_counter(); fail=False
                for i in path:
                    async with client.get(f'http://127.0.0.1:{ports[i]}/{i}',params={'r':j}) as response:
                        await response.read(); fail|=response.status!=200
                elapsed=time.perf_counter()-start
                return j,elapsed,fail,int(fail or elapsed>SLO)
            for k in range(3):
                for case in range(2):
                    rng=np.random.default_rng(20261210+100*k+case); faults=rng.choice(np.arange(1,12),2,replace=False); decoy=int(rng.choice(np.setdiff1d(np.arange(1,12),faults))); cand=sorted([*faults,decoy]); routeids=rng.choice(6,N,p=rng.dirichlet(np.ones(6)*2)); base=np.stack([rng.uniform(.001,.003,(N,12)),rng.random((N,12))<.003],axis=2); fault=np.zeros((N,12,2)); fault[:,faults[0],1]=rng.random(N)<.38; fault[:,faults[1],0]=rng.uniform(.007,.021,N); fault[:,faults[1],1]=rng.random(N)<.10
                    for rep in range(REPS):
                        order=[-1,*cand]; random.Random(17+case+10*k+100*rep).shuffle(order); outputs={}
                        for restore in order:
                            state.update(base=base,fault=fault,restore=restore); await asyncio.sleep(.02); out=[]
                            for start in range(0,N,CONC): out+=await asyncio.gather(*[request(j,ROUTES[k][routeids[j]]) for j in range(start,min(start+CONC,N))])
                            outputs[restore]=np.array(out); trace.extend([[k,case,rep,restore,int(j),lat,bool(fail),int(bad)] for j,lat,fail,bad in out])
                        f=outputs[-1];
                        for i in cand:
                            a=outputs[i]; b=f[:,3].astype(bool); c=a[:,3].astype(bool)
                            rows.append([k,case,rep,i,int(i in faults),int(b.sum()),int(c.sum()),int((b&~c).sum()),int((~b&c).sum()),float((b.sum()-c.sum())/N),float(np.median(f[:,1])*1000),float(np.median(a[:,1])*1000)])
    finally:
        for r in runners: await r.cleanup()
    df=pd.DataFrame(rows,columns=['topology','case','rep','candidate','injected','factual_bad','restored_bad','bad_to_good','good_to_bad','net_fraction','factual_median_ms','restored_median_ms']); df.to_csv(ROOT/'results/http_pilot.csv',index=False)
    pd.DataFrame(trace,columns=['topology','case','rep','restore','request','elapsed_seconds','failed_status','bad']).to_csv(ROOT/'results/http_requests.csv',index=False)
    p=df.pivot(index=['topology','case','candidate'],columns='rep',values='net_fraction'); best=[]
    for _,g in p.groupby(level=[0,1]): best.append(bool(set(g.index[g[0]==g[0].max()]) & set(g.index[g[1]==g[1].max()])))
    s=dict(scenarios=6,replicates=REPS,requests=len(trace),http_service_calls=nservice,slo_ms=30,concurrency=CONC,request_per_policy=N,injected_mean_net=float(df[df.injected==1].net_fraction.mean()),decoy_mean_net=float(df[df.injected==0].net_fraction.mean()),decoy_mean_absolute=float(df[df.injected==0].net_fraction.abs().mean()),negative_contrasts=int((df.net_fraction<0).sum()),top_candidate_agreement=sum(best),runtime_seconds=time.perf_counter()-tic,aiohttp=aiohttp.__version__); (ROOT/'results/http_summary.json').write_text(json.dumps(s,indent=2)); print(s)
if __name__=='__main__': asyncio.run(main())

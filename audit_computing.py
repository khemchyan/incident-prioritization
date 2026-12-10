"""Recalculate published counts and key metrics from archived results (not a replication)."""
from pathlib import Path
import json, numpy as np,pandas as pd
R=Path(__file__).resolve().parent/'results'
def close(a,b):assert np.allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True),(a,b)
old=json.loads((R/'counts.json').read_text()); eps=json.loads((R/'episodes.json').read_text());assert len(eps)==1440;assert sum(x['requests'] for x in eps)==3955808
m=pd.read_csv(R/'episode_metrics.csv');s=pd.read_csv(R/'summary_5min.csv').set_index('method');cols=['ndcg3','top1','regret','gain','spearman','mae'];z=m[m.horizon_index==1].groupby('method')[cols].mean();close(z.loc[s.index,cols[:-1]].to_numpy(),s[cols[:-1]].to_numpy()); close(z.loc['AIM','ndcg3'],.9125911292782479);close(z.loc['AIM','regret'],.023498466715625055)
new=pd.read_csv(R/'partial_feedback_counts.csv');assert new.episodes.sum()==1440;assert new.requests.sum()==3931111;assert new.future_requests.sum()==1607684
q=pd.read_csv(R/'partial_feedback_episodes.csv');p=pd.read_csv(R/'partial_feedback_summary.csv').set_index('method');keys=['ndcg3','top1','regret','gain','actual_bad','ips_bad','dr_bad','match'];close(q.groupby('method')[keys].mean().loc[p.index].to_numpy(),p[keys].to_numpy());assert len(q)==1440*5
h0=json.loads((R/'http_summary.json').read_text());h1=pd.read_csv(R/'process_http_requests.csv');assert len(h1)==6912;assert h1.calls.sum()==22116;assert h0['requests']==1728 and h0['http_service_calls']==7712
hh=0;cc=0
for prefix in ['http_transfer','http_calibrated']:
 d=pd.read_csv(R/(prefix+'_requests.csv'));m=pd.read_csv(R/(prefix+'_metrics.csv'));p=pd.read_csv(R/(prefix+'_predictions.csv'));s=pd.read_csv(R/(prefix+'_summary.csv')).set_index('method');counts=json.loads((R/(prefix+'_counts.json')).read_text()); assert len(d)==12480; calls=sum(len(json.loads(x)) for x in d.trace);assert calls==counts['service_calls'];hh+=len(d);cc+=calls
 assert len(pd.read_csv(R/(prefix+'_calibration.csv')))==120
 close(m.groupby('method')[['gain','regret','top1']].mean().loc[s.index].to_numpy(),s[['gain','regret','top1']].to_numpy())
 for (sc,method),g in p.groupby(['scenario','method']):
  j=g.loc[g.score.idxmax()];row=m[(m.scenario==sc)&(m.method==method)].iloc[0];close(j.target,row.gain);close(g.target.max()-j.target,row.regret)
  assert int(j.service)==int(row.selected)
assert hh+len(h1)+h0['requests']==33600;assert cc+int(h1.calls.sum())+h0['http_service_calls']==109229
print('PASS: 2,880 simulated episodes / 7,886,919 generated requests; 33,600 HTTP gateway/client executions / 109,229 service calls plus 240 calibration calls; primary and transfer summaries recomputed.')

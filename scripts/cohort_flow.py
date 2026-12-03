from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/"outputs/analysis/formal_v1"
A.mkdir(parents=True,exist_ok=True)
base=pd.read_csv(ROOT/'outputs/eligibility/flow.csv').set_index(['db','stage'])
tx=pd.read_csv(ROOT/'outputs/eligibility/transplant.csv').set_index(['db','stage'])
flow=[]
for db in ['mimiciv','eicu']:
    for label,typ,stage in [('Transfer screen with timely evidence','flow','timed_before_route_exclusions'),('Transfer route accepted','flow','route_accepted'),('After comfort-only exclusion','flow','primary'),('After transplant exclusion','tx','after_tx_screen')]:
        row=(base if typ=='flow' else tx).loc[(db,stage)]
        flow.append(dict(db=db,stage=label,n=int(row.n),events=int(row['events' if typ=='flow' else 'deaths'])))
for g in [flow[:4],flow[4:]]:
    for i,item in enumerate(g):
        item['removed_n']=0 if i==0 else g[i-1]['n']-item['n']
        item['removed_events']=0 if i==0 else g[i-1]['events']-item['events']
    assert (g[0]['n']-sum(i['removed_n'] for i in g),g[0]['events']-sum(i['removed_events'] for i in g))==(g[-1]['n'],g[-1]['events'])
pd.DataFrame(flow).to_csv(A/'cohort_flow.csv',index=False)

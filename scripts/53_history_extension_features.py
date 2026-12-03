"""Map the pre-specified clinical-background inputs; no outcome enters extraction."""
from pathlib import Path
from importlib import import_module
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor

src=import_module('50_transfer_history_support')
fetch=import_module('01_audit').fetch
R=src.ROOT
I=R/'data/internal/history_extension_v7'
O=R/'outputs/analysis/history_extension_v7'
NEW=['female','ascites_record','varices_record','history_unavailable']
PLAN=R/'docs/history_extension_protocol.md'

def extract(db):
    f=pd.read_pickle(R/f'data/internal/{db}_features_v1.pkl')[['adm','stop']]
    if db=='mimiciv':
        c='WITH cohort AS (SELECT * FROM unnest(%s::int[],%s::int[]) AS c(id,adm)) '
        args=(f.index.tolist(),f.adm.tolist())
        sex='SELECT DISTINCT stay_id id,gender sex FROM mimiciv_derived.icustay_detail WHERE stay_id=ANY(%s)'
    else:
        c='WITH cohort AS (SELECT * FROM unnest(%s::int[],%s::int[]) AS c(id,stop)) '
        args=(f.index.tolist(),f.stop.tolist())
        sex='SELECT patientunitstayid id,gender sex FROM eicu.patient WHERE patientunitstayid=ANY(%s)'
    h=fetch(db,c+src.history_query(db),args).set_index('id')
    s=fetch(db,sex,(f.index.tolist(),)).set_index('id')
    assert h.index.is_unique and h.index.isin(f.index).all() and s.index.is_unique and set(s.index)==set(f.index)
    x=pd.DataFrame(index=f.index)
    x['female']=s.sex.str.strip().str.lower().map({'female':1.,'f':1.,'male':0.,'m':0.})
    x['ascites_record']=x.index.isin(h.index[h.ascites]).astype(int)
    x['varices_record']=x.index.isin(h.index[h.varices]).astype(int)
    x['history_unavailable']=(~x.index.isin(h.index)).astype(int)
    b=pd.read_csv(R/'outputs/analysis/table1_v6/clinical_history_support.csv').query("db==@db and stratum=='All'").set_index('key')
    demo=pd.read_csv(R/'outputs/analysis/publication_v4/baseline_outcome.csv').query("db==@db and stratum=='All' and label=='Female sex'").iloc[0]
    assert int(x.female.sum())==int(demo.value.split()[0].replace(',','')) and x.female.count()==demo.observed
    assert len(h)==b.loc['history_source','n'] and x.ascites_record.sum()==b.loc['ascites','n'] and x.varices_record.sum()==b.loc['varices','n']
    assert x.loc[x.history_unavailable.eq(1),['ascites_record','varices_record']].sum().sum()==0
    x.to_pickle(I/(db+'_background.pkl'))
    return dict(db=db,n=len(x),female=int(x.female.sum()),sex_known=int(x.female.count()),history_source=len(h),
                no_source=len(x)-len(h),ascites=int(x.ascites_record.sum()),varices=int(x.varices_record.sum()),
                both=int((x.ascites_record*x.varices_record).sum()),
                source_no_positive=int(((x[['ascites_record','varices_record','history_unavailable']].sum(axis=1))==0).sum()))
if __name__=='__main__':
    I.mkdir(parents=True,exist_ok=True)
    O.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(2) as pool:summary=pd.DataFrame(list(pool.map(extract,['mimiciv','eicu'])))
    summary.to_csv(O/'coverage.csv',index=False)
    print(summary.to_string(index=False))

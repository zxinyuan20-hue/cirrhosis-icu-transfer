from pathlib import Path
from importlib import import_module
import pandas as pd
import numpy as np

m=import_module('01_audit')
D=m.D
O=m.ROOT/'outputs/model_v1'
O.mkdir(exist_ok=True,parents=True)
VITALS={'hr':(20,250),'map':(20,200),'rr':(3,85),'spo2':(50,100)}

def build(db):
    f=pd.read_pickle(D/(db+'_candidate.pkl'))
    ids=(f.index.tolist(),)
    if db=='mimiciv':
        demo=m.fetch(db,"SELECT DISTINCT stay_id id,least(90,admission_age) patient_age FROM mimiciv_derived.icustay_detail WHERE stay_id=ANY(%s)",ids)
        raw=pd.concat([pd.read_pickle(d/'mimiciv_chart.pkl') for d in [D,D/'additional']],ignore_index=True)
        chart=raw[raw.itemid.isin([220045,220052,220181,220210,220277])].copy()
        chart['name']=chart.itemid.map({220045:'hr',220052:'map',220181:'map',220210:'rr',220277:'spo2'})
        chart['priority']=chart.itemid.eq(220181).astype(int)
        chart=chart.rename(columns={'num':'value'})
    else:
        demo=m.fetch(db,"SELECT patientunitstayid id,CASE WHEN trim(age)='> 89' THEN 90 ELSE least(90,trim(age)::int) END patient_age FROM eicu.patient WHERE patientunitstayid=ANY(%s)",ids)
        raw=pd.read_pickle(D/'eicu_chart.pkl')
        chart=raw.melt(id_vars=['id','age'],value_vars=list(VITALS),var_name='name',value_name='value')
        chart['priority']=0
    assert demo.id.is_unique
    f=f.join(demo.set_index('id'),validate='one_to_one')
    assert f.patient_age.between(18,90).all()
    chart=chart[chart.id.isin(f.index)&chart.age.astype(float).between(0,1440)].copy()
    chart['value']=chart.value.astype(float)
    for name,(lo,hi) in VITALS.items():
        z=chart[chart.name.eq(name)&chart.value.between(lo,hi)].copy()
        z=z[z.age.eq(z.groupby('id').age.transform('min'))]
        z=z[z.priority.eq(z.groupby('id').priority.transform('min'))]
        v=z.groupby('id').value.median().reindex(f.index)
        assert v.notna().equals(f[name].astype(bool))
        f[name]=v
    f['icu_hours']=np.log1p(f.duration.astype(float)/60)
    for var in ['bili','inr','cr','bun','plt','wbc']:
        f['log_'+var]=np.log(f[var].astype(float))
    assert f.index.is_unique and f.adm.is_unique and f.event.notna().all() and f.person.notna().all()
    return f

if __name__=='__main__':
    rows=[]
    for db in ['mimiciv','eicu']:
        f=build(db);f.to_pickle(D/(db+'_features_v1.pkl'))
        rows.extend(dict(db=db,feature=k,n=len(f),observed=f[k].notna().sum(),median=f[k].median()) for k in
            ['patient_age','duration','hr','map','rr','spo2','alb','bili','inr','cr','na','bun','plt','wbc','hb'])
    pd.DataFrame(rows).to_csv(O/'feature_coverage.csv',index=False)

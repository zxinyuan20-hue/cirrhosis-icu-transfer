"""Read-only extraction of timing and unit summaries; reconcile last eligible lab values to frozen inputs."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
import v2_models as m
src=import_module('01_audit')
O=m.ROOT/'outputs/analysis/optimization_v9'
codes=['50885','51237','50912','50983','51265','51301','51222','51006','50862']
names=['total bilirubin','PT - INR','creatinine','sodium','platelets x 1000','WBC x 1000','Hgb','BUN','albumin']
keys=['bili','inr','cr','na','plt','wbc','hb','bun','alb']
bounds=[(.05,100),(.5,30),(.1,35),(90,200),(1,2000),(.05,300),(1,25),(1,350),(.3,7)]
def main():
    rows=[];vitals=[];evidence=[];info={}
    for db in ['mimiciv','eicu']:
        f=pd.read_pickle(m.D/(db+'_features_v1.pkl'))
        if db=='mimiciv':
            sql="""WITH c AS (SELECT * FROM unnest(%s::int[],%s::int[],%s::timestamp[],%s::timestamp[]) t(id,adm,ts,te))
            SELECT id,itemid::text name,lower(valueuom) unit,valuenum val,extract(epoch FROM(te-charttime))/60 age,
            extract(epoch FROM(te-storetime))/60 available FROM c JOIN mimiciv_hosp.labevents l ON c.adm=l.hadm_id
            WHERE itemid=ANY(%s) AND charttime BETWEEN greatest(ts,te-interval '48 hours') AND te AND valuenum>0"""
            args=(f.index.tolist(),f.adm.tolist(),f.start.tolist(),f.stop.tolist(),list(map(int,codes)))
            labels=codes
            chart=pd.concat([pd.read_pickle(p/'mimiciv_chart.pkl') for p in [m.D,m.D/'additional']])
            chart=chart[chart.itemid.isin([220045,220052,220181,220210,220277])].copy()
            chart['name']=chart.itemid.map({220045:'hr',220052:'map',220181:'map',220210:'rr',220277:'spo2'})
            chart['priority']=chart.itemid.eq(220181).astype(int);chart=chart.rename(columns={'num':'value'})
            evidence_cols=['prior','rad']
        else:
            sql="""WITH c AS (SELECT * FROM unnest(%s::int[],%s::int[]) t(id,te))
            SELECT id,labname name,lower(labmeasurenamesystem) unit,labresult val,te-labresultoffset age,te-labresultrevisedoffset available
            FROM c JOIN eicu.lab l ON c.id=l.patientunitstayid WHERE labname=ANY(%s) AND labresultoffset BETWEEN greatest(0,te-2880) AND te AND labresult>0"""
            args=(f.index.tolist(),f.stop.tolist(),names);labels=names
            chart=pd.read_pickle(m.D/'eicu_chart.pkl').melt(id_vars=['id','age'],value_vars=['hr','map','rr','spo2'],var_name='name',value_name='value')
            chart['priority']=0;evidence_cols=['dx','hx']
            info['eicu_people_at_multiple_hospitals']=int((f.groupby('person').site.nunique()>1).sum())
        raw=src.fetch(db,sql,args)
        for col in ['val','age','available']:raw[col]=raw[col].astype(float)
        for lab,key,(low,high) in zip(labels,keys,bounds):
            rawlab=raw[raw.name.eq(lab)];valid=rawlab[rawlab.val.between(low,high)]
            permitted=valid[valid.available.ge(0)]
            assert permitted.age.between(0,2880).all() and permitted.age.le(permitted.id.map(f.duration)).all()
            last=permitted[permitted.age.eq(permitted.groupby('id').age.transform('min'))]
            values=last.groupby('id').val.median().reindex(f.index)
            np.testing.assert_allclose(values,f[key].astype(float),atol=1e-10,rtol=0,equal_nan=True)
            rows.append(dict(db=db,feature=key,source=lab,unit='|'.join(sorted(permitted.unit.fillna('unitless / unspecified').unique())),low=low,high=high,in_window_positive_rows=len(rawlab),outside_range=len(rawlab)-len(valid),late_record_rows=valid.available.lt(0).sum(),missing_record_time=valid.available.isna().sum(),eligible_rows=len(permitted),observed_transfers=values.notna().sum(),matched_transfers=len(f),tied_last_transfers=(last.id.value_counts()>1).sum()))
        for key,(lo,hi) in {'hr':(20,250),'map':(20,200),'rr':(3,85),'spo2':(50,100)}.items():
            z=chart[chart.id.isin(f.index)&chart.name.eq(key)].copy()
            z['age']=z.age.astype(float);z['value']=z.value.astype(float)
            z=z[z.value.between(lo,hi)]
            assert z.age.between(0,1440).all() and z.age.le(z.id.map(f.duration)).all()
            last=z[z.age.eq(z.groupby('id').age.transform('min'))]
            last=last[last.priority.eq(last.groupby('id').priority.transform('min'))]
            values=last.groupby('id').value.median().reindex(f.index)
            np.testing.assert_allclose(values,f[key],equal_nan=True,atol=1e-10,rtol=0)
            vitals.append(dict(db=db,feature=key,low=lo,high=hi,observed=int(values.notna().sum()),matched=len(f)))
        assert f.patient_age.between(18,90).all() and np.allclose(f.icu_hours,np.log1p(f.duration/60))
        for k,g in f.groupby(evidence_cols):
            evidence.append(dict(db=db,first_source=bool(k[0]),second_source=bool(k[1]),n=len(g),events=g.event.sum()))
    for name,rs in [('lab_time_audit',rows),('vital_time_audit',vitals),('diagnostic_overlap',evidence)]:pd.DataFrame(rs).to_csv(O/(name+'.csv'),index=False)
    (O/'time_audit.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()

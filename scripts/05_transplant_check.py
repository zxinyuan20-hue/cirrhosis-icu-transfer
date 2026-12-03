from importlib import import_module
import pandas as pd
m=import_module('01_audit')
D=m.D;O=m.ROOT/'outputs/eligibility'
out=[]
for db in ['mimiciv','eicu']:
    f=pd.read_pickle(D/(db+'_audited.pkl'))
    f=f[f.primary].copy()
    if db=='mimiciv':
        k="""WITH c AS MATERIALIZED (SELECT * FROM unnest(%s::int[],%s::int[],%s::int[],%s::timestamp[],%s::timestamp[]) AS z(id,adm,person,t0,t)) """
        args=(f.index.tolist(),f.adm.tolist(),f.person.tolist(),f.start.tolist(),f.stop.tolist())
        q=""" SELECT DISTINCT c.id,'past_status' tag FROM c JOIN mimiciv_hosp.admissions a ON c.person=a.subject_id AND a.dischtime<c.t0
        JOIN mimiciv_hosp.diagnoses_icd d ON d.hadm_id=a.hadm_id WHERE trim(d.icd_code) IN ('V427','99682','Z944') OR trim(d.icd_code) LIKE 'T864%%'
        UNION SELECT DISTINCT c.id,CASE WHEN p.chartdate=c.t::date THEN 'same_day' ELSE 'procedure_before' END FROM c
        JOIN mimiciv_hosp.procedures_icd p ON p.subject_id=c.person
        WHERE (trim(p.icd_code) IN ('5051','5059') OR trim(p.icd_code) LIKE '0FY00Z%%') AND p.chartdate<=c.t::date
        UNION SELECT DISTINCT c.id,'current_status_only_check' FROM c JOIN mimiciv_hosp.diagnoses_icd d ON d.hadm_id=c.adm
        WHERE trim(d.icd_code) IN ('V427','99682','Z944') OR trim(d.icd_code) LIKE 'T864%%'"""
    else:
        k="""WITH c AS (SELECT * FROM unnest(%s::int[],%s::int[]) AS z(id,t)) """
        args=(f.index.tolist(),f.stop.tolist())
        q="""SELECT DISTINCT c.id,'past_status' tag FROM c JOIN eicu.pasthistory h ON h.patientunitstayid=c.id WHERE
        lower(h.pasthistorypath) LIKE '%%s/p liver transplant%%' AND h.pasthistoryoffset<=c.t AND h.pasthistoryenteredoffset<=c.t
        UNION SELECT DISTINCT c.id,'diagnosed' FROM c JOIN eicu.diagnosis d ON d.patientunitstayid=c.id
        WHERE d.diagnosisoffset<=c.t AND lower(d.diagnosisstring) ~ '(s/p liver transplant|recent liver transplant|liver-transplant rejection)'"""
    tx=m.fetch(db,k+q,args)
    known=f.index.isin(tx[~tx.tag.eq('current_status_only_check')].id)
    anysignal=f.index.isin(tx.id)
    for label,mask in [('before_or_same_day_tx',known),('after_tx_screen',~known),('all_available_tx_sensitivity',~anysignal)]:
        g=f[mask]
        out.append(dict(db=db,stage=label,n=len(g),deaths=int(g.event.sum()),patients=g.person.nunique(),sites=g.site.nunique(),four=int(g.four.sum()),deaths_four=int(g.loc[g.four,'event'].sum()),
            core=int(g.core.sum()),deaths_core=int(g.loc[g.core,'event'].sum()),four_core=int((g.four&g.core).sum()),
            deaths_four_core=int(g.loc[g.four&g.core,'event'].sum()),floor=int((~g.step).sum()),floor_deaths=int(g.loc[~g.step,'event'].sum())))
    f['transplant_flag']=known
    f[~known].to_pickle(D/(db+'_candidate.pkl'))
pd.DataFrame(out).to_csv(O/'transplant.csv',index=False)
print(pd.DataFrame(out).to_string(index=False))

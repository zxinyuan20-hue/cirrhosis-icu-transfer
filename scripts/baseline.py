"""Clinical characteristics at transfer, by database and outcome."""
from importlib import import_module
from pathlib import Path
import pandas as pd
fetch = import_module("01_audit").fetch
labels = {'patient_age':'Age, years','duration':'ICU length of stay, hours','hr':'Heart rate, beats/min','map':'Mean arterial pressure, mmHg','rr':'Respiratory rate, breaths/min','spo2':'Oxygen saturation, %','alb':'Albumin, g/dL','bili':'Total bilirubin, mg/dL','inr':'INR','cr':'Creatinine, mg/dL','na':'Sodium, mmol/L','bun':'Blood urea nitrogen, mg/dL','plt':'Platelets, thousand/µL','wbc':'White blood cells, thousand/µL','hb':'Hemoglobin, g/dL'}

def baseline(db, f):
    if db == 'mimiciv':
        query = """SELECT DISTINCT d.stay_id id,d.gender sex,s.sofa severity FROM mimiciv_derived.icustay_detail d LEFT JOIN mimiciv_derived.first_day_sofa s USING(stay_id) WHERE d.stay_id=ANY(%s)"""
    else:
        query = """WITH scores AS (SELECT patientunitstayid, max(apachescore) severity FROM eicu.apachepatientresult
          WHERE apacheversion='IVa' AND apachescore>=0 GROUP BY patientunitstayid HAVING count(DISTINCT apachescore)=1)
          SELECT p.patientunitstayid id,p.gender sex,s.severity FROM eicu.patient p LEFT JOIN scores s USING(patientunitstayid)
          WHERE p.patientunitstayid=ANY(%s)"""
    demo = fetch(db,query,(f.index.tolist(),)).set_index('id')
    assert demo.index.is_unique and set(f.index)==set(demo.index)
    f=f.join(demo)
    rows=[]
    def append(label,series,kind='continuous',population=None):
        offered=len(series) if population is None else population
        v=series.dropna()
        if kind=='continuous':
            lo,md,hi=v.astype(float).quantile([.25,.5,.75])
            value=f'{md:.1f} [{lo:.1f}, {hi:.1f}]'
        else:
            value=f'{int(v.sum()):,} ({100*v.mean():.1f}%)'
        rows.append(dict(db=db,label=label,value=value,observed=len(v),eligible=offered))
    f.duration=f.duration/60
    sex=f.sex.str.lower().map({'f':1,'female':1,'m':0,'male':0})
    append('Female sex',sex,'binary')
    for key,label in labels.items(): append(label,f[key])
    append('First-day SOFA in ICU stays ≥24 h' if db=='mimiciv' else 'APACHE IVa score in ICU stays ≥24 h',f.loc[f.duration.ge(24),'severity'])
    append('Transfer to step-down or telemetry',f.step,'binary')
    append('Full treatment documented',f.goals.eq('full'),'binary')
    append('Care goals undocumented or unclear',f.goals.eq('unknown'),'binary')
    append('Dialysis signal in 7 days preceding creatinine measurement',f.loc[f.four,'rrt_signal'],'binary')
    append('Death before hospital discharge',f.event,'binary')
    return rows
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/analysis/publication_v4"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for db in ["mimiciv", "eicu"]:
        f = pd.read_pickle(root / "data/internal" / (db + "_features_v1.pkl"))
        for name, subset in [("All", f), ("Survived", f[~f.event]), ("Died", f[f.event])]:
            rows.extend(dict(**r, stratum=name) for r in baseline(db, subset.copy()))
    pd.DataFrame(rows).to_csv(output / "baseline_outcome.csv", index=False)

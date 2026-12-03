"""Read-only description of the locked transfer cohorts. Export aggregate counts only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import pandas as pd
from database import connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/analysis/table1_v6'
LABELS = {
    'history_source':'Assessable history source',
    'diabetes':'Diabetes mellitus',
    'heart_failure':'Heart failure',
    'mi':'Prior myocardial infarction',
    'copd':'Chronic obstructive pulmonary disease',
    'renal':'Chronic renal impairment',
    'ascites':'Ascites',
    'varices':'Varices',
    'ett':'Endotracheal airway documented',
    'pressor':'Vasopressor infusion documented',
    'dialysis':'Dialysis or continuous kidney support documented',
    'air_source':'Airway documentation source',
    'inf_source':'Infusion documentation source',
    'procedure_source':'Dialysis documentation source'
}
HISTORY = list(LABELS)[1:8]
# Fixed clinical categories and source-specific coding. ICD codes have no punctuation.
ICD = {
    'diabetes':('^250','^E(0[89]|1[013])'),
    'heart_failure':('^428','^I50'),
    'mi':('^(410|412)','^(I21|I22|I252)'),
    'copd':('^(491|492|496)','^J4[34]'),
    'renal':('^585','^N18'),
    'ascites':('^7895','^(R18|K7031)'),
    'varices':('^(456[012])','^(I85|I864)')
}

HX = {
    'diabetes': '/(non-insulin dependent diabetes|insulin dependent diabetes)/',
    'heart_failure': '/congestive heart failure/',
    'mi': '/myocardial infarction/',
    'copd': '/copd/',
    'renal': '/renal (insufficiency|failure)/',
    'ascites': '/cirrhosis/ascites$',
    'varices': '/cirrhosis/varices$'
}

def history_query(db):
    if db == 'mimiciv':
        terms = [f"bool_or((d.icd_version=9 AND d.icd_code ~ '{a}') OR (d.icd_version=10 AND d.icd_code ~ '{b}')) AS {name}" for name,(a,b) in ICD.items()]
        return """SELECT c.id,true AS history_source,""" + ','.join(terms) + """
            FROM cohort c JOIN mimiciv_hosp.admissions cur ON cur.hadm_id=c.adm
            JOIN mimiciv_hosp.admissions past ON past.subject_id=cur.subject_id
                AND past.dischtime<cur.admittime AND past.hadm_id<>cur.hadm_id
            JOIN mimiciv_hosp.diagnoses_icd d ON d.hadm_id=past.hadm_id
            WHERE d.icd_code IS NOT NULL GROUP BY c.id"""
    terms = [f"bool_or(lower(h.pasthistorypath) ~ '{pattern}') AS {name}" for name,pattern in HX.items()]
    return "SELECT c.id,true AS history_source," + ','.join(terms) + """
        FROM cohort c JOIN eicu.pasthistory h ON h.patientunitstayid=c.id
        WHERE h.pasthistoryoffset<=c.stop AND h.pasthistoryenteredoffset<=c.stop
        AND (lower(h.pasthistorypath) LIKE '%%/organ systems/%%' OR
        lower(h.pasthistorypath) ~ '/past history obtain options/(performed|no health problems)$')
        GROUP BY c.id"""

def support_queries(db):
    if db == 'mimiciv':
        return [
            """SELECT c.id,true AS air_source,
            bool_or(lower(trim(t.value))='endotracheal tube') AS ett
            FROM cohort c JOIN mimiciv_icu.chartevents t ON t.stay_id=c.id AND t.itemid=226732
            WHERE t.charttime BETWEEN c.start AND c.stop AND t.storetime<=c.stop AND nullif(trim(t.value),'') IS NOT NULL GROUP BY c.id""",
            """SELECT c.id,true AS inf_source,bool_or(t.itemid IN (221906,221289,221749,222315,221662)
            AND t.rate>0 AND t.amount>0) AS pressor FROM cohort c JOIN mimiciv_icu.inputevents t ON t.stay_id=c.id
            WHERE t.starttime<=c.stop AND t.endtime>c.start AND t.storetime<=c.stop
            AND t.statusdescription IS DISTINCT FROM 'Rewritten' GROUP BY c.id""",
            """SELECT c.id,true AS procedure_source,bool_or(t.itemid IN (225441,225802,225803,225809,225805,225955)
            AND t.value>0) AS dialysis FROM cohort c JOIN mimiciv_icu.procedureevents t ON t.stay_id=c.id
            WHERE t.starttime BETWEEN c.start AND c.stop AND t.storetime<=c.stop
            AND t.statusdescription IS DISTINCT FROM 'Rewritten' GROUP BY c.id"""
        ]
    return [
        """SELECT id,true AS air_source,bool_or(positive) AS ett FROM (
        SELECT c.id,lower(trim(t.airwaytype)) IN ('oral ett','nasal ett','double-lumen tube') AS positive
        FROM cohort c JOIN eicu.respiratorycare t ON t.patientunitstayid=c.id
        WHERE t.respcarestatusoffset BETWEEN 0 AND c.stop AND nullif(trim(t.airwaytype),'') IS NOT NULL
        UNION ALL
        SELECT c.id,lower(trim(t.respchartvalue)) IN ('ett','oral endotracheal','nasal endotracheal','endotracheal tube')
        OR (lower(trim(t.respchartvaluelabel))='endotracheal tube placement' AND lower(trim(t.respchartvalue)) IN ('teeth','lip','gum'))
        OR (lower(trim(t.respchartvaluelabel)) IN ('endotracheal position at lip','secured at-ett') AND
        (CASE WHEN trim(t.respchartvalue) ~ '^[0-9]+([.][0-9]+)?$' THEN trim(t.respchartvalue)::numeric END) BETWEEN 10 AND 35)
        FROM cohort c JOIN eicu.respiratorycharting t ON t.patientunitstayid=c.id
        WHERE t.respchartoffset BETWEEN 0 AND c.stop AND t.respchartentryoffset<=c.stop
        AND lower(trim(t.respchartvaluelabel)) IN ('o2 device','retired o2 device','endotracheal tube placement','endotracheal position at lip','secured at-ett')
        AND nullif(trim(t.respchartvalue),'') IS NOT NULL
        UNION ALL
        SELECT c.id,min(t.intubated)=1 FROM cohort c JOIN eicu.apacheapsvar t ON t.patientunitstayid=c.id
        WHERE c.stop>=1440 AND t.intubated IN (0,1) GROUP BY c.id HAVING min(t.intubated)=max(t.intubated)
        ) airway GROUP BY id""",
        """SELECT c.id,true AS inf_source,bool_or(
        lower(trim(t.drugname)) ~ '^(norepinephrine|levophed|phenylephrine|neo-synephrine|vasopressin|epinephrine|adrenalin|dopamine)([^a-z]|$)'
        AND ((CASE WHEN trim(t.drugrate) ~ '^[0-9]*[.]?[0-9]+$' THEN trim(t.drugrate)::numeric END)>0 OR
        (CASE WHEN trim(t.infusionrate) ~ '^[0-9]*[.]?[0-9]+$' THEN trim(t.infusionrate)::numeric END)>0)) AS pressor
        FROM cohort c JOIN eicu.infusiondrug t ON t.patientunitstayid=c.id
        WHERE t.infusionoffset BETWEEN 0 AND c.stop GROUP BY c.id""",
        """SELECT c.id,true AS procedure_source,bool_or(lower(t.treatmentstring) ~
        '^renal[|]dialysis[|](hemodialysis|peritoneal dialysis|c a v h d|c v v h|c v v h d|sled|ultrafiltration [(]fluid removal only[)])([|]|$)') AS dialysis
        FROM cohort c JOIN eicu.treatment t ON t.patientunitstayid=c.id WHERE t.treatmentoffset BETWEEN 0 AND c.stop GROUP BY c.id"""
    ]

def summarize(db):
    f=pd.read_pickle(ROOT/f'data/internal/{db}_features_v1.pkl')
    scores=pd.read_pickle(ROOT/('data/internal/v2_development/'+('development_scores.pkl' if db=='mimiciv' else 'external_scores.pkl')))
    assert f.index.is_unique and f.index.equals(scores.index) and f.adm.is_unique
    query="WITH cohort AS MATERIALIZED (SELECT * FROM unnest(%s::int[],%s::int[],%s::timestamp[],%s::timestamp[]) AS x(id,adm,start,stop)) "
    args=(f.index.tolist(),f.adm.tolist(),f.start.tolist(),f.stop.tolist())
    if db=='eicu':
        query="WITH cohort AS MATERIALIZED (SELECT * FROM unnest(%s::int[],%s::int[]) AS x(id,stop)) "
        args=(f.index.tolist(),f.stop.tolist())
    fields=pd.DataFrame(index=f.index)
    with connect(db, options='-c default_transaction_read_only=on -c statement_timeout=300000') as con, con.cursor() as cur:
        for statement in [history_query(db),*support_queries(db)]:
            cur.execute(query+statement,args)
            part=pd.DataFrame(cur.fetchall(),columns=[c.name for c in cur.description]).set_index('id')
            assert part.index.is_unique and part.index.isin(f.index).all()
            fields=fields.join(part)
    fields=fields.eq(True)
    for sign,source in [('ett','air_source'),('pressor','inf_source'),('dialysis','procedure_source')]+[(s,'history_source') for s in HISTORY]:
        assert not (fields[sign] & ~fields[source]).any()
    rows=[]
    for stratum,mask in [('All',f.event.notna()),('Survived',~f.event.astype(bool)),('Died',f.event.astype(bool))]:
        for key,label in LABELS.items():
            eligible=mask & fields.history_source if key in HISTORY else mask
            n=int(fields.loc[eligible,key].sum())
            total=int(eligible.sum())
            rows.append(dict(db=db,stratum=stratum,key=key,label=label,n=n,denominator=total,cohort=int(mask.sum()),percent=100*n/total))
    return rows

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=pd.DataFrame(sum(list(pool.map(summarize,['mimiciv','eicu'])),[]))
    for _,part in result.groupby(['db','key']):
        v=part.set_index('stratum')[['n','denominator','cohort']]
        assert v.loc['All'].equals(v.loc[['Survived','Died']].sum())
    result.to_csv(OUT/'clinical_history_support.csv',index=False)
    print(result.loc[result.stratum=='All',['db','key','n','denominator']].to_string(index=False))

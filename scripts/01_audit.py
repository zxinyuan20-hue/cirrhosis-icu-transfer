from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from database import connect
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/internal'
D.mkdir(exist_ok=True,parents=True)
def fetch(db,q,args=None):
    with connect(db, options='-c default_transaction_read_only=on -c enable_nestloop=off -c statement_timeout=420000') as con, con.cursor() as cur:
        cur.execute(q,args)
        return pd.DataFrame(cur.fetchall(),columns=[x.name for x in cur.description])
def base(db):
    raw=(ROOT/'sql'/f'09_cirrhosis_posticu_{db}.sql').read_text(encoding='utf8')
    pre=raw.split(',\nobs AS')[0]
    if db=='mimiciv':
        pre=pre.replace('s.*,a.deathtime','s.*,a.deathtime').replace('c.stay_id,t.careunit','c.stay_id,t.careunit,t.intime wardtime').replace('SELECT c.*\nFROM c JOIN dest','SELECT c.*,dest.careunit,dest.wardtime\nFROM c JOIN dest')
        q=pre+""" SELECT stay_id id,hadm_id adm,subject_id person,1 site,intime start,outtime stop,wardtime,careunit unit,
        hospital_expire_flag=1 event,dischtime,deathtime FROM w"""
    else:
        # Expand the feasibility cohort to explicitly recorded past history. Compare with the original diagnosis route.
        prefix=raw.split(',w AS MATERIALIZED')[0]
        q=prefix+""", flags AS (
        SELECT p.patientunitstayid, bool_or(src='diagnosis') dx,bool_or(src='history') hx FROM st p
        JOIN (SELECT patientunitstayid,diagnosisoffset t,'diagnosis' src FROM eicu.diagnosis WHERE lower(diagnosisstring) LIKE '%with cirrhosis%'
        UNION ALL SELECT patientunitstayid,greatest(pasthistoryoffset,pasthistoryenteredoffset),'history' FROM eicu.pasthistory
        WHERE lower(pasthistorypath) LIKE '%/cirrhosis/%' AND pasthistoryenteredoffset IS NOT NULL) z USING(patientunitstayid)
        WHERE z.t<=p.unitdischargeoffset GROUP BY 1)
        SELECT s.patientunitstayid id,s.patienthealthsystemstayid adm,s.uniquepid person,s.hospitalid site,0 AS start,
        unitdischargeoffset stop,unitdischargelocation unit,hospitaldischargestatus='Expired' event,hospitaldischargeoffset dischtime,
        dx,hx FROM st s JOIN flags USING(patientunitstayid) WHERE (CASE WHEN trim(age)='> 89' THEN 90 WHEN trim(age)~'^[0-9]+$' THEN age::int END)>=18
        AND unitdischargestatus='Alive' AND unitdischargelocation IN ('Floor','Acute Care/Floor','Telemetry','Step-Down Unit (SDU)')
        AND hospitaldischargeoffset>unitdischargeoffset AND hospitaldischargestatus IN ('Expired','Alive')"""
    df=fetch(db,q)
    assert df.id.is_unique and df.adm.is_unique
    df.to_pickle(D/(db+'_base.pkl'))
    print(db,'base',len(df),int(df.event.sum()),flush=True)
def extract(db,kind):
    f=pd.read_pickle(D/(db+'_base.pkl'))
    file=D/(db+'_'+kind+'.pkl')
    if file.exists():return
    if db=='mimiciv':
        k="""WITH c AS MATERIALIZED (SELECT * FROM unnest(%s::int[],%s::int[],%s::int[],%s::timestamp[],%s::timestamp[]) AS x(id,adm,person,t0,t)) """
        args=(f.id.tolist(),f.adm.tolist(),f.person.tolist(),f.start.tolist(),f.stop.tolist())
        queries={
        'lab':"""SELECT c.id,l.itemid::text name,lower(l.valueuom) unit,l.valuenum val,extract(epoch from(c.t-l.charttime))/60 age FROM c JOIN mimiciv_hosp.labevents l ON l.hadm_id=c.adm WHERE l.itemid IN(50885,51237,50912,50983,51265,51301,51222,51006,50862) AND l.charttime BETWEEN greatest(c.t0,c.t-interval '48 hours') AND c.t AND l.storetime<=c.t AND l.valuenum>0""",
        'chart':"""SELECT c.id,b.itemid,lower(trim(b.value)) val,b.valuenum num,extract(epoch from(c.t-b.charttime))/60 age FROM c JOIN mimiciv_icu.chartevents b ON b.stay_id=c.id WHERE b.charttime BETWEEN c.t0 AND c.t AND b.storetime<=c.t AND (b.itemid IN(223758,228687,229784) OR (b.charttime>=c.t-interval '24 hours' AND b.itemid IN(220045,220052,220181,220210,220277)))""",
        'prior':"""SELECT DISTINCT c.id FROM c JOIN mimiciv_hosp.admissions a ON c.person=a.subject_id AND a.dischtime<c.t0 JOIN mimiciv_hosp.diagnoses_icd d ON d.hadm_id=a.hadm_id WHERE (icd_version=9 AND icd_code IN ('5712','5715','5716')) OR (icd_version=10 AND (icd_code LIKE 'K703%%' OR icd_code LIKE 'K743%%' OR icd_code LIKE 'K744%%' OR icd_code LIKE 'K745%%' OR icd_code LIKE 'K746%%'))""",
        'imaging':"""SELECT c.id,n.text FROM c JOIN mimiciv_note.radiology n ON n.hadm_id=c.adm WHERE n.charttime<=c.t AND n.storetime<=c.t AND lower(n.text) ~ '(cirrho|nodular liver)'""",
        'dial':"""SELECT DISTINCT c.id,p.itemid,extract(epoch from(c.t-p.starttime))/60 a,extract(epoch from(c.t-p.endtime))/60 b,extract(epoch from(c.t-p.storetime))/60 available FROM c JOIN mimiciv_icu.procedureevents p ON p.hadm_id=c.adm WHERE p.itemid IN (225441,225802,225803,225809,225805,225955) AND p.starttime<=c.t AND p.endtime>=c.t-interval '9 days' AND p.statusdescription IS DISTINCT FROM 'Rewritten'""",
        }
    else:
        k="""WITH c AS MATERIALIZED (SELECT * FROM unnest(%s::int[],%s::int[]) AS x(id,t)) """
        args=(f.id.tolist(),f.stop.tolist())
        queries={
        'lab':"""SELECT c.id,lower(l.labname) name,lower(l.labmeasurenamesystem) unit,l.labresult val,c.t-l.labresultoffset age FROM c JOIN eicu.lab l ON l.patientunitstayid=c.id WHERE l.labname IN('total bilirubin','PT - INR','creatinine','sodium','platelets x 1000','WBC x 1000','Hgb','BUN','albumin') AND l.labresultoffset BETWEEN greatest(0,c.t-2880) AND c.t AND l.labresultrevisedoffset<=c.t AND l.labresult>0""",
        'lim':"""SELECT c.id,lower(trim(g.cplitemvalue)) val,c.t-g.cplitemoffset age,g.activeupondischarge active FROM c JOIN eicu.careplangeneral g ON g.patientunitstayid=c.id WHERE g.cplgroup='Care Limitation' AND g.cplitemoffset<=c.t""",
        'eol':"""SELECT DISTINCT c.id FROM c JOIN eicu.careplaneol g ON g.patientunitstayid=c.id WHERE g.cpleoldiscussionoffset<=c.t""",
        'chart':"""SELECT c.id,c.t-v.chartoffset age,v.heartrate hr,v.respiratoryrate rr,v.spo2,coalesce(CASE WHEN v.ibp_mean BETWEEN 20 AND 200 THEN v.ibp_mean END,v.nibp_mean) map FROM c JOIN eicu.pivoted_vital v ON v.patientunitstayid=c.id WHERE v.chartoffset BETWEEN greatest(0,c.t-1440) AND c.t AND v.entryoffset<=c.t""",
        'dial':"""SELECT DISTINCT c.id,c.t-v.treatmentoffset a,lower(v.treatmentstring) val FROM c JOIN eicu.treatment v ON v.patientunitstayid=c.id WHERE v.treatmentoffset BETWEEN c.t-12960 AND c.t AND lower(v.treatmentstring) ~ '(dialysis|cvvh|crrt)'""",
        }
    x=fetch(db,k+queries[kind],args)
    if kind=='imaging':
        # Keep only conservative positive phrases in findings/impression, excluding uncertain/negated sentences.
        import re
        def supported(s):
            s=s.lower()
            body=re.split(r'\b(?:findings(?: and impression)?|impression|conclusion)\s*:',s,maxsplit=1)
            if len(body)<2:return False
            return any(re.search(r'\bcirrhotic (?:liver|morphology)|\b(?:hepatic|liver) cirrhosis\b|\bmorpholog(?:y|ic changes) (?:of|consistent with) cirrhosis',line) and not re.search(r'\b(?:no|without|not|cannot|possible|suspect\w*|question|suggest\w*|may|could|rule out|history)\b',line) for line in re.split(r'[.;\n]\s*',body[1]))
        x=x.loc[x.text.map(supported),['id']].drop_duplicates()
    x.to_pickle(file)
    print(db,kind,len(x),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(base,['mimiciv','eicu']))
    tasks=[('mimiciv',i) for i in ['lab','chart','prior','imaging','dial']]+[('eicu',i) for i in ['lab','lim','eol','chart','dial']]
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda x:extract(*x),tasks))

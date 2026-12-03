"""Build an independent pre-transfer documentary cohort, including admissions without current cirrhosis billing."""
from importlib import import_module
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
m=import_module('01_audit')
orig=m.D
extra=orig/'additional'
extra.mkdir(exist_ok=True)
def expanded():
    q=(m.ROOT/'sql/09_cirrhosis_posticu_mimiciv.sql').read_text(encoding='utf8')
    pre=q.split(',\nobs AS')[0]
    pre=pre.replace('FROM mimiciv_icu.icustays i JOIN ci USING(hadm_id) ORDER', 'FROM mimiciv_icu.icustays i ORDER')
    pre=pre.replace('s.*,a.deathtime','s.*,a.deathtime').replace('c.stay_id,t.careunit','c.stay_id,t.careunit,t.intime wardtime').replace('SELECT c.*\nFROM c JOIN dest','SELECT c.*,dest.careunit,dest.wardtime\nFROM c JOIN dest')
    # Retrieve only ward admissions with a prior completed coded hospitalization or a timely radiology hint.
    q=pre+""", prior AS MATERIALIZED (SELECT a.subject_id,min(a.dischtime) first_known
      FROM mimiciv_hosp.admissions a JOIN ci USING(hadm_id) GROUP BY 1),
    rad AS MATERIALIZED (SELECT DISTINCT w.stay_id FROM w JOIN mimiciv_note.radiology n ON n.hadm_id=w.hadm_id
      AND n.charttime<=w.outtime AND n.storetime<=w.outtime WHERE lower(n.text) LIKE '%cirrho%')
    SELECT w.stay_id id,w.hadm_id adm,w.subject_id person,1 site,w.intime start,w.outtime stop,w.wardtime,w.careunit unit,
       w.hospital_expire_flag=1 event,w.dischtime,w.deathtime,(pr.first_known<w.intime) IS TRUE prior
    FROM w LEFT JOIN prior pr USING(subject_id) LEFT JOIN rad USING(stay_id)
    WHERE pr.first_known<w.intime OR rad.stay_id IS NOT NULL"""
    broad=m.fetch('mimiciv',q)
    old=pd.read_pickle(orig/'mimiciv_base.pkl')
    candidates=broad[~broad.id.isin(old.id)].copy()
    assert candidates.id.is_unique
    candidates.to_pickle(extra/'mimiciv_base.pkl')
    m.D=extra
    m.extract('mimiciv','imaging')
    imgs=pd.read_pickle(extra/'mimiciv_imaging.pkl')
    eligible=candidates[candidates.prior|candidates.id.isin(imgs.id)].copy()
    eligible[eligible.prior][['id']].to_pickle(extra/'mimiciv_prior.pkl')
    eligible.to_pickle(extra/'mimiciv_base.pkl')
    print('timed evidence adds outside index billing',len(eligible),eligible.event.sum(),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda s:m.extract('mimiciv',s),['lab','chart','dial']))
if __name__=='__main__':expanded()

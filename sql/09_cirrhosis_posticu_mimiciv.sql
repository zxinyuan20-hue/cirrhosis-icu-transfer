WITH ci AS (SELECT DISTINCT d.hadm_id
FROM mimiciv_hosp.diagnoses_icd d
WHERE (icd_version=9 AND icd_code IN ('5712','5715','5716')) OR (icd_version=10 AND (icd_code LIKE 'K703%' OR icd_code LIKE 'K743%' OR icd_code LIKE 'K744%' OR icd_code LIKE 'K745%' OR icd_code LIKE 'K746%'))),
stay AS (SELECT DISTINCT ON(hadm_id) i.*
FROM mimiciv_icu.icustays i JOIN ci USING(hadm_id) ORDER BY hadm_id,intime,stay_id),
a AS (SELECT DISTINCT hadm_id,deathtime,dischtime,hospital_expire_flag
FROM mimiciv_hosp.admissions),c AS MATERIALIZED (SELECT s.*,a.deathtime,a.dischtime,a.hospital_expire_flag
FROM stay s JOIN a USING(hadm_id)
WHERE a.dischtime>s.outtime AND (a.deathtime IS NULL OR a.deathtime>s.outtime) AND EXISTS(SELECT 1
FROM mimiciv_derived.icustay_detail d
WHERE d.stay_id=s.stay_id AND d.admission_age>=18)),
dest AS (SELECT DISTINCT ON(c.stay_id) c.stay_id,t.careunit
FROM c JOIN mimiciv_hosp.transfers t USING(hadm_id)
WHERE t.intime>=c.outtime AND t.intime<c.outtime+interval '6 hours' AND t.careunit IS NOT NULL ORDER BY c.stay_id,t.intime,t.transfer_id),
w AS MATERIALIZED (SELECT c.*
FROM c JOIN dest USING(stay_id)
WHERE careunit IN ('Medicine','Med/Surg','Medicine/Cardiology','Neurology','Hematology/Oncology','Vascular','Transplant','Med/Surg/GYN','Med/Surg/Trauma','Cardiac Surgery','Surgery/Trauma','Neurosurgery','Cardiology','Surgery','Hematology/Oncology Intermediate','Medicine/Cardiology Intermediate','Cardiology Surgery Intermediate','Neuro Intermediate','Surgery/Pancreatic/Biliary/Bariatric','Thoracic Surgery','Neuro Surgical Intermediate','Neuro Stepdown','Obstetrics Postpartum')),
obs AS (SELECT w.stay_id,count(distinct l.itemid) n
FROM w JOIN mimiciv_hosp.labevents l USING(hadm_id)
WHERE l.charttime BETWEEN greatest(w.intime,w.outtime-interval '48 hours') AND w.outtime AND l.storetime<=w.outtime AND l.valuenum>0 AND l.itemid IN(50885,51237,50912,50983)
GROUP BY 1) SELECT count(*) n,sum(hospital_expire_flag) events,count(*) FILTER(WHERE obs.n=4),sum(hospital_expire_flag) FILTER(WHERE obs.n=4)
FROM w LEFT JOIN obs USING(stay_id);

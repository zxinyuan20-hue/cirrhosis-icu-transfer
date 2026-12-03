WITH st AS (SELECT DISTINCT ON(patienthealthsystemstayid) p.*
FROM eicu.patient p ORDER BY patienthealthsystemstayid,unitvisitnumber,patientunitstayid),w AS MATERIALIZED (SELECT s.*
FROM st s
WHERE (CASE WHEN trim(age)='> 89' THEN 90 WHEN trim(age)~'^[0-9]+$' THEN age::int END)>=18 AND unitdischargestatus='Alive' AND unitdischargelocation IN ('Floor','Acute Care/Floor','Telemetry','Step-Down Unit (SDU)') AND hospitaldischargeoffset>unitdischargeoffset AND hospitaldischargestatus IN ('Expired','Alive') AND EXISTS(SELECT 1
FROM eicu.diagnosis d
WHERE d.patientunitstayid=s.patientunitstayid AND d.diagnosisoffset<=s.unitdischargeoffset AND lower(d.diagnosisstring) LIKE '%with cirrhosis%')),
obs AS (SELECT w.patientunitstayid,count(distinct lower(l.labname)) n
FROM w JOIN eicu.lab l USING(patientunitstayid)
WHERE l.labresultoffset BETWEEN greatest(0,w.unitdischargeoffset-2880) AND w.unitdischargeoffset AND l.labresultrevisedoffset<=w.unitdischargeoffset AND l.labresult>0 AND lower(l.labname) IN ('total bilirubin','pt - inr','creatinine','sodium')
GROUP BY 1) SELECT count(*) n,count(*) FILTER(WHERE hospitaldischargestatus='Expired') events,count(*) FILTER(WHERE obs.n=4),count(*) FILTER(WHERE obs.n=4 AND hospitaldischargestatus='Expired'),count(distinct hospitalid)
FROM w LEFT JOIN obs USING(patientunitstayid);

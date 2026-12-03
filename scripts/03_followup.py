from importlib import import_module
m=import_module('01_audit')
import pandas as pd
f=pd.read_pickle(m.D/'eicu_base.pkl')
q="""WITH first AS (SELECT * FROM eicu.patient WHERE patientunitstayid=ANY(%s))
SELECT a.patientunitstayid id,min(a.hospitaladmitoffset-b.hospitaladmitoffset-a.unitdischargeoffset) gap,
bool_or(b.hospitaldischargestatus IN ('Alive','Expired') AND lower(b.hospitaldischargestatus)<>lower(a.hospitaldischargestatus)) conflict
FROM first a JOIN eicu.patient b ON a.patienthealthsystemstayid=b.patienthealthsystemstayid AND a.patientunitstayid<>b.patientunitstayid
GROUP BY 1"""
m.fetch('eicu',q,(f.id.tolist(),)).to_pickle(m.D/'eicu_follow.pkl')
unit=m.fetch('eicu','SELECT patientunitstayid id,unitstaytype,unittype,unitvisitnumber FROM eicu.patient WHERE patientunitstayid=ANY(%s)',(f.id.tolist(),))
unit.to_pickle(m.D/'eicu_index_units.pkl')
q="""WITH a AS (SELECT * FROM eicu.patient WHERE patientunitstayid=ANY(%s))
SELECT DISTINCT a.patientunitstayid id,b.unitstaytype typ,b.unitadmitsource source FROM a JOIN eicu.patient b USING(patienthealthsystemstayid)
WHERE a.patientunitstayid<>b.patientunitstayid AND a.hospitaladmitoffset-b.hospitaladmitoffset-a.unitdischargeoffset<=0"""
m.fetch('eicu',q,(f.id.tolist(),)).to_pickle(m.D/'eicu_immediate.pkl')

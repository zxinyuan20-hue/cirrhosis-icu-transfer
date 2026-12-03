"""Grouped recalibration with patient overlap purged; patient-cluster sensitivity for discrimination."""
from importlib import import_module
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
v=import_module('62_optimization_v9')
m=v.m
def main():
    f=pd.read_pickle(m.D/'eicu_features_v1.pkl')
    p=pd.read_pickle(m.I/'external_scores.pkl')
    v.calibration(f,p.B15)
    vals=[]
    for w in v.support.boot_weights(f.person,m.SEED+88):
        vals.append(np.vstack([v.ev.weighted(f.event.to_numpy(int),p[name].to_numpy(),w,False)['auc'] for name in ['B15','B6','C']]))
    a,b,c=np.column_stack(vals)
    rows=[]
    for name,s in [('Full',a),('Full minus bedside',a-b),('Compact minus full',c-a)]:
        lo,hi=np.quantile(s[1:],[.025,.975]);rows.append(dict(comparison=name,point=s[0],lo=lo,hi=hi))
    v.save('patient_cluster_sensitivity',rows)
if __name__=='__main__':
    with threadpool_limits(1):main()

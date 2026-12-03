"""Fit the paired supplementary ridge comparison on v2 folds; lock before external scoring."""
from importlib import import_module
import json
import sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import v2_models as m

src=import_module('53_history_extension_features')
ev=import_module('24_evaluate_v2')
I,O=src.I,src.O
BASE,EXT='B15','Background'
def matrix(f,db):
    h=pd.read_pickle(I/(db+'_background.pkl'))
    assert f.index.equals(h.index) and list(h)==src.NEW
    return f[m.F].join(h,validate='one_to_one').to_numpy(float)

def develop():
    f,orig,y,groups=m.load_dev()
    x=matrix(f,'mimiciv')
    hist=json.loads((m.O/'development_lock.json').read_text())
    assert m.digest(m.I/'development_scores.pkl')==hist['oof_hash']
    scores=pd.read_pickle(m.I/'development_scores.pkl')
    assert f.index.equals(scores.index)
    preds=pd.DataFrame(index=f.index,columns=[BASE,EXT],dtype=float)
    outer=m.splits(y,groups,5,m.SEED)
    outer.append((np.arange(len(f)),np.array([],int)))
    rows=[]
    for k,(train,test) in enumerate(outer,1):
        if len(test):assert (scores.fold.iloc[test]==k).all()
        inner=m.splits(y[train],groups[train],4,m.SEED+k)
        for name,inputs in [(BASE,orig),(EXT,x)]:
            trials=[]
            for strength in m.CS:
                inner_pred=np.empty(len(train))
                for j,(a,b) in enumerate(inner):
                    idx=train[a]
                    fit=m.fit('Ridge',{'C':strength},inputs[idx],y[idx],groups[idx],m.SEED+100*k+j)
                    inner_pred[b]=m.predict(fit,inputs[train[b]])
                trials.append((strength,m.metrics(y[train],inner_pred)))
            strength,best=min(trials,key=lambda pair:(-pair[1]['auc'],pair[1]['brier']))
            fit=m.fit('Ridge',{'C':strength},inputs[train],y[train],groups[train],m.SEED+k)
            rows.append(dict(fold=k,model=name,C=strength,inner_auc=best['auc'],inner_brier=best['brier']))
            if len(test):preds.loc[f.index[test],name]=m.predict(fit,inputs[test])
            elif name==EXT:joblib.dump(fit,I/'background_ridge.joblib')
            else:
                locked=joblib.load(m.I/'B15_full.joblib')
                np.testing.assert_allclose(m.predict(fit,orig),m.predict(locked,orig),rtol=0,atol=1e-12)
    assert preds.notna().all().all()
    np.testing.assert_allclose(preds[BASE],scores.B15,rtol=0,atol=1e-12)
    preds.to_pickle(I/'development.pkl')
    pd.DataFrame(rows).to_csv(O/'fold_tuning.csv',index=False)
    m.save(O/'development_lock.json',dict(features=m.F+src.NEW,model_hash=m.digest(I/'background_ridge.joblib'),
          base_model_hash=m.digest(m.I/'B15_full.joblib'),plan_hash=m.digest(src.PLAN),oof_hash=m.digest(I/'development.pkl'),
          development_inputs=m.digest(I/'mimiciv_background.pkl'),fold_hash=m.digest(m.I/'folds.pkl'),C=rows[-1]['C']))

def evaluate():
    lock=json.loads((O/'development_lock.json').read_text())
    for key,file in [('model_hash',I/'background_ridge.joblib'),('oof_hash',I/'development.pkl'),('base_model_hash',m.I/'B15_full.joblib'),('plan_hash',src.PLAN)]:
        assert m.digest(file)==lock[key]
    res=[]
    for db in ['mimiciv','eicu']:
        f=pd.read_pickle(m.D/(db+'_features_v1.pkl'))
        if db=='mimiciv':preds=pd.read_pickle(I/'development.pkl')
        else:
            expected=pd.read_pickle(m.I/'external_scores.pkl')
            assert f.index.equals(expected.index)
            preds=pd.DataFrame(index=f.index)
            preds[BASE]=m.predict(joblib.load(m.I/'B15_full.joblib'),f[m.F].to_numpy(float))
            np.testing.assert_allclose(preds[BASE],expected.B15,rtol=0,atol=1e-12)
            preds[EXT]=m.predict(joblib.load(I/'background_ridge.joblib'),matrix(f,db))
            preds.to_pickle(I/'external.pkl')
        assert preds.index.equals(f.index)
        y=f.event.to_numpy(int)
        clusters=(f.person if db=='mimiciv' else f.site).to_numpy()
        keys,idx=np.unique(clusters,return_inverse=True)
        rng=np.random.default_rng(m.SEED+88)
        store={BASE:[],EXT:[]}
        for block in range(41):
            w=np.ones((1,len(f))) if block==0 else rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),50)[:,idx].astype(float)
            for model in preds:
                store[model].append(ev.weighted(y,preds[model].to_numpy(),w))
        for metric in ['auc','ap','brier','shift','slope','mean_risk']:
            values={k:np.concatenate([chunk[metric] for chunk in store[k]]) for k in preds}
            values['Difference']=values[EXT]-values[BASE]
            for k,arr in values.items():
                assert len(arr)==2001 and np.isfinite(arr).all()
                lo,hi=np.quantile(arr[1:],[.025,.975])
                res.append(dict(db=db,group=k,metric=metric,point=arr[0],lo=lo,hi=hi,n=len(y),events=y.sum(),clusters=len(keys)))
        for name in preds:
            lookup={r['metric']:r['point'] for r in res if r['db']==db and r['group']==name}
            np.testing.assert_allclose([lookup['shift'],lookup['slope']],ev.cal_old(y,preds[name].to_numpy()),atol=1e-7)
            for metric,p in m.metrics(y,preds[name]).items():np.testing.assert_allclose(lookup[metric],p,atol=1e-12)
    report=pd.DataFrame(res)
    prev=pd.read_csv(m.ROOT/'outputs/analysis/validation_v2/performance.csv').query("model=='B15'").set_index(['db','metric'])
    for row in report.query("group=='B15'").itertuples():
        np.testing.assert_allclose([row.point,row.lo,row.hi],prev.loc[(row.db,row.metric),['point','lo','hi']].to_numpy(float),rtol=0,atol=1e-10)
    report.to_csv(O/'paired_performance.csv',index=False)
    print(report.query("db=='eicu'").round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):
        if sys.argv[1]=='develop':develop()
        elif sys.argv[1]=='evaluate':evaluate()
        else:raise ValueError('Expected develop or evaluate.')

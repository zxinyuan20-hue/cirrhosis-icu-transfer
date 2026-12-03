"""Freeze development inputs and fold manifest, check preprocessing, run one outer-fold smoke test."""
from v2_models import *
from importlib.metadata import version
from threadpoolctl import threadpool_limits

def run():
    f,x,y,g=load_dev()
    outer=splits(y,g,5,SEED)
    rows=[]
    for k,(a,b) in enumerate(outer,1):
        for j,(c,d) in enumerate(splits(y[a],g[a],4,SEED+k),1):
            rows.extend((k,j,int(i),'inner_validation') for i in a[d])
        rows.extend((k,0,int(i),'outer_test') for i in b)
    manifest=pd.DataFrame(rows,columns=['outer','inner','row','role'])
    manifest.to_pickle(I/'folds.pkl')
    expected=pd.read_csv(ROOT/'specifications/development_folds_summary.csv')
    for row in expected.itertuples():
        a,b=outer[row.outer-1]
        ids=b
        if row.inner:
            c,d=splits(y[a],g[a],4,SEED+row.outer)[row.inner-1]
            ids=a[c if row.split=='inner_training' else d]
        assert (len(ids),len(np.unique(g[ids])),y[ids].sum())==(row.admissions,row.patients,row.events)
    input_lock={'dataset':digest(D/'mimiciv_features_v1.pkl'),'protocol':digest(ROOT/'docs/development_protocol.md'),
         'ordered_features':F,'seed':SEED,'folds':digest(I/'folds.pkl'),'defaults':DEFAULT,'ridge_C':CS,
         'packages':{k:version(k) for k in ['numpy','pandas','scikit-learn','xgboost','lightgbm','catboost','optuna']},
         'rank_forest':{'trees':64,'max_depth':4,'min_samples_leaf':12,'max_features':.7,'patient_bootstraps':30,'oob_permutations_per_feature':1},
         'full_inner_seed':20261208}
    save(O/'input_lock.json',input_lock)
    a,b=outer[0];result=[]
    for name,params in DEFAULT.items():
        model=fit(name,params,x[a],y[a],g[a],SEED+1)
        base=model.base if name=='SVM' else model
        np.testing.assert_allclose(base.steps[0][1].statistics_,np.nanmedian(x[a],axis=0))
        score=predict(model,x[b])
        assert score.shape==(len(b),)
        result.append({'family':name,'training':len(a),'held_out':len(b),'events':int(y[b].sum()),'valid_probabilities':len(score),'status':'passed'})
    pd.DataFrame(result).to_csv(O/'smoke_test.csv',index=False)
    print('PASS: nine families, five outer/four inner group manifests, median isolation, held-out scores.',flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run()

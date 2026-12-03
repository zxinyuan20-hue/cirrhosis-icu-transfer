"""Patient-bootstrap permutation ranking and nested one-SE ridge compression. No external inputs."""
from v2_models import *
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed
import sys
def rank(x,y,g,seed):
    rng=np.random.default_rng(seed)
    unique,idx=np.unique(g,return_inverse=True)
    order=np.arange(len(y))
    scores=[]
    for cycle in range(30):
        counts=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
        a=np.repeat(order,counts[idx]);b=order[counts[idx]==0]
        assert not np.intersect1d(g[a],g[b]).size and np.unique(y[b]).size==2
        imp=SimpleImputer(strategy='median').fit(x[a])
        tree=RandomForestClassifier(n_estimators=64,max_depth=4,min_samples_leaf=12,max_features=.7,n_jobs=1,random_state=seed+cycle)
        tree.fit(imp.transform(x[a]),y[a]);v=imp.transform(x[b])
        stack=np.tile(v,(x.shape[1]+1,1)).reshape(x.shape[1]+1,len(v),x.shape[1])
        for j in range(x.shape[1]):stack[j+1,:,j]=rng.permutation(v[:,j])
        pred=tree.predict_proba(stack.reshape(-1,x.shape[1]))[:,1].reshape(len(F)+1,-1)
        auc=np.array([roc_auc_score(y[b],q) for q in pred])
        scores.append(auc[0]-auc[1:])
    avg=np.mean(scores,axis=0)
    return np.argsort(-avg,kind='stable'),avg
def run_fold(k):
    f,x,y,g=load_dev()
    if k<=5:a,b=splits(y,g,5,SEED)[k-1]
    else:a=np.arange(len(f));b=np.array([],int)
    z=x[a];v=y[a];groups=g[a]
    out=[]
    for j,(c,d) in enumerate(splits(v,groups,4,SEED+k),1):
        ranking,_=rank(z[c],v[c],groups[c],SEED+100*k+j)
        for n in [6,8,10,12,15]:
            cols=ranking[:n]
            for strength in CS:
                estimator=fit('Ridge',{'C':strength},z[c][:,cols],v[c],groups[c],SEED+k)
                auc=roc_auc_score(v[d],predict(estimator,z[d][:,cols]))
                out.append((j,n,strength,auc))
    trials=pd.DataFrame(out,columns=['inner','k','strength','auc'])
    table=trials.groupby(['k','strength']).auc.agg(['mean','sem']).reset_index()
    best=table.sort_values(['mean','k','strength'],ascending=[False,True,True]).iloc[0]
    eligible=table[table['mean']>=best['mean']-best['sem']]
    min_k=int(eligible.k.min())
    # Within the smallest acceptable prefix, prefer highest mean AUROC, then strongest penalty.
    chosen=eligible[eligible.k==min_k].sort_values(['mean','strength'],ascending=[False,True]).iloc[0]
    ranking,importance=rank(z,v,groups,SEED+100*k+9)
    cols=ranking[:min_k]
    p={'C':float(chosen.strength)}
    model=fit('Ridge',p,z[:,cols],v,groups,SEED+k)
    rec={'family':'Ridge','params':p,'features':[F[j] for j in cols],'ranking':[F[j] for j in ranking],
         'mean_importance':dict(zip(F,importance)),'one_se_cut':float(best['mean']-best['sem'])}
    if len(b):
        pd.DataFrame({'C':predict(model,x[b][:,cols])},index=f.index[b]).to_pickle(I/f'compact_{k}.pkl')
    else:joblib.dump(model,I/'compact_full.joblib')
    trials.to_csv(O/f'compact_inner_{k}.csv',index=False)
    save(O/f'compact_{k}.json',rec)
    print('Compact fold',k,'retained',min_k,flush=True)
def worker(k):
    with threadpool_limits(1):run_fold(k)
if __name__=='__main__':
    assert len(pd.read_csv(O/'smoke_test.csv'))==9
    Parallel(n_jobs=4)(delayed(worker)(k) for k in range(1,7))

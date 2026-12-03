"""Score frozen models; paired cluster bootstrap conditional on predictions, with tie-adjusted budgets."""
from v2_models import *
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from importlib import import_module
from numpy import divide
V=ROOT/'outputs/analysis/validation_v2'
V.mkdir(parents=True,exist_ok=True)
LABELS=['B6','B15','M15','C']
cal_old=import_module('historical_metrics').cal
def ratios(a,b):
    return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b!=0)
def weighted(y,p,w,full=True):
    # Descending score bins; AP and AUC use exactly the same tie semantics as sklearn.
    ix=np.argsort(-p,kind='stable')
    vals=p[ix];yy=y[ix]
    starts=np.r_[0,np.flatnonzero(np.diff(vals))+1]
    ww=w[:,ix]
    pos=np.add.reduceat(ww*yy,starts,axis=1)
    neg=np.add.reduceat(ww*(1-yy),starts,axis=1)
    tp=np.cumsum(pos,axis=1);fp=np.cumsum(neg,axis=1)
    ne=tp[:,-1];nn=fp[:,-1];n=ne+nn
    auc=ratios((neg*(tp-pos/2)).sum(1),ne*nn)
    ap=ratios((pos*np.nan_to_num(ratios(tp,tp+fp))).sum(1),ne)
    out={'auc':auc,'ap':ap,'brier':(w@(p-y)**2)/n}
    if not full:return out
    z=logit(p.clip(1e-8,1-1e-8))
    intercept=np.zeros(len(w));shift=intercept.copy();slope=np.ones(len(w))
    for _ in range(10):
        pp=expit(intercept[:,None]+slope[:,None]*z)
        res=w*(y-pp);h=w*pp*(1-pp)
        h0=h.sum(1);h1=h@z;h2=h@(z*z);det=h0*h2-h1*h1
        u=res.sum(1);v=res@z
        intercept+=ratios(u*h2-v*h1,det);slope+=ratios(v*h0-u*h1,det)
        pp=expit(shift[:,None]+z)
        shift+=ratios((w*(y-pp)).sum(1),(w*pp*(1-pp)).sum(1))
    out.update(mean_risk=(w@p)/n,observed=ne/n,shift=shift,slope=slope)
    return out
def evaluate(db,f,pred):
    y=f.event.to_numpy(int);groups=(f.site if db=='eicu' else f.person).to_numpy()
    _,idx=np.unique(groups,return_inverse=True);ng=idx.max()+1
    rng=np.random.default_rng(SEED+88)
    chunks=[np.ones((1,len(y)))]
    data={n:{} for n in pred}
    for cycle in range(41):
        w=chunks[0] if cycle==0 else rng.multinomial(ng,np.full(ng,1/ng),size=50)[:,idx].astype(float)
        for n in pred:
            out=weighted(y,pred[n].to_numpy(float),w,n in LABELS)
            for k,v in out.items():data[n].setdefault(k,[]).append(v)
    rows=[];diffs=[]
    for n in pred:
        for k,parts in data[n].items():
            s=np.concatenate(parts);data[n][k]=s
            assert np.isfinite(s).all()
            lo,hi=np.quantile(s[1:],[.025,.975])
            rows.append(dict(db=db,model=n,metric=k,point=s[0],lo=lo,hi=hi,n=len(y),events=y.sum()))
        for k,v in metrics(y,pred[n]).items():np.testing.assert_allclose(data[n][k][0],v,atol=1e-10)
        if n in LABELS:
            shift,slope=cal_old(y,pred[n].to_numpy())
            np.testing.assert_allclose([data[n]['shift'][0],data[n]['slope'][0]],[shift,slope],atol=1e-7)
    for a,b in [('M15','B15'),('B15','B6'),('C','M15'),('C','B15')]:
        for k in ['auc','ap','brier']:
            s=data[a][k]-data[b][k];lo,hi=np.quantile(s[1:],[.025,.975])
            diffs.append(dict(db=db,comparison=a+' minus '+b,metric=k,point=s[0],lo=lo,hi=hi))
    return rows,diffs
def operational(f,p,lock):
    y=f.event.to_numpy(int)
    rows=[];dca=[];bands=[]
    for name in LABELS:
        s=p[name].to_numpy()
        for kind,ts in [('capacity',[.1,.2,.3]),('threshold',[.05,.1,lock['models'][name]['threshold'],.2])]:
            for t in ts:
                if kind=='capacity':
                    k=int(np.floor(len(s)*t));cut=np.sort(s)[-k]
                    flag=(s>cut).astype(float)+(s==cut)*(k-(s>cut).sum())/(s==cut).sum()
                else:flag=(s>=t).astype(float)
                count=flag.sum();hit=flag@y;miss=y.sum()-hit
                rows.append(dict(model=name,kind=kind,value=t,flagged=count,tp=hit,fn=miss,fp=count-hit,sensitivity=hit/y.sum(),ppv=hit/count))
        for t in np.linspace(.05,.2,31):
            flag=s>=t
            dca.append(dict(model=name,threshold=t,model_nb=((flag@y.astype(float))-(flag@(1-y).astype(float))*t/(1-t))/len(y),all_nb=y.mean()-(1-y.mean())*t/(1-t),none_nb=0))
        for j,(_,cells) in enumerate(pd.DataFrame({'p':s,'y':y}).groupby(pd.qcut(s,5,duplicates='drop'),observed=True),1):
            bands.append(dict(model=name,quintile=j,n=len(cells),events=cells.y.sum(),predicted=cells.p.mean(),observed=cells.y.mean()))
    pd.DataFrame(rows).to_csv(V/'external_workload.csv',index=False)
    pd.DataFrame(dca).to_csv(V/'external_dca.csv',index=False)
    pd.DataFrame(bands).to_csv(V/'external_calibration_quintiles.csv',index=False)
def run():
    lock=json.loads((O/'development_lock.json').read_text())
    assert digest(I/'development_scores.pkl')==lock['oof_hash']
    f=pd.read_pickle(D/'eicu_features_v1.pkl');p=pd.DataFrame(index=f.index)
    assert f.index.is_unique and len(f)==3198 and f.event.sum()==196
    for name,spec in lock['models'].items():
        path=I/spec['model_file'];assert digest(path)==spec['sha256']
        model=joblib.load(path);p[name]=predict(model,f[spec['features']].to_numpy(float))
    p.to_pickle(I/'external_scores.pkl')
    if lock['models']['M15']['sha256']==lock['models']['B15']['sha256']:np.testing.assert_array_equal(p.M15,p.B15)
    operational(f,p,lock)
    dev,_,_,_=load_dev()
    q=pd.read_pickle(I/'development_scores.pkl').drop(columns='fold')
    assert q.index.equals(dev.index)
    rows,diffs=evaluate('mimiciv',dev,q)
    a,b=evaluate('eicu',f,p);rows.extend(a);diffs.extend(b)
    pd.DataFrame(rows).to_csv(V/'performance.csv',index=False)
    pd.DataFrame(diffs).to_csv(V/'paired.csv',index=False)
    print(pd.DataFrame(rows).query("db=='eicu' and metric in ['auc','ap','mean_risk']").round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()

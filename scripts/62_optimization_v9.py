"""Post hoc v9 comparisons. Only aggregate results leave data/internal."""
import json
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import v2_models as m
ev=import_module('24_evaluate_v2')
support=import_module('25_support_v2')
O=m.ROOT/'outputs/analysis/optimization_v9'
O.mkdir(exist_ok=True,parents=True)
def save(name, rows):
    pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
def augmented(f, base):
    return np.column_stack((f[m.F[:base]],f[m.F[6:]].notna().astype(float)))
def develop(dev, ext, p, q):
    y=dev.event.to_numpy(int);g=dev.person.to_numpy()
    trials=[]
    for label,width in [('B',6),('D',15)]:
        x=augmented(dev,width)
        for k,(t,v) in enumerate(m.splits(y,g,5,m.SEED)+[(np.arange(len(y)),[])],1):
            inner=m.splits(y[t],g[t],4,m.SEED+k)
            if len(v):assert p.fold.iloc[v].eq(k).all()
            scores=[]
            for c in m.CS:
                s=np.empty(len(t))
                for a,b in inner:
                    fit=m.fit('Ridge',{'C':c},x[t[a]],y[t[a]],g[t[a]],m.SEED+k)
                    s[b]=m.predict(fit,x[t[b]])
                stats=m.metrics(y[t],s);scores.append((-stats['auc'],stats['brier'],c))
            c=min(scores)[2];fit=m.fit('Ridge',{'C':c},x[t],y[t],g[t],m.SEED+k)
            trials.append(dict(model=label,fold=k,C=c))
            if len(v):p.loc[p.index[v],label]=m.predict(fit,x[v])
            else:q[label]=m.predict(fit,augmented(ext,width))
    save('tuning',trials)
def evaluate(db,f,p,pairs):
    y=f.event.to_numpy(int); groups=f.site if db=='eicu' else f.person
    series={k:{} for k in p}
    for w in support.boot_weights(groups,m.SEED+88):
        for k in p:
            raw=ev.weighted(y,p[k].to_numpy(float),w)
            raw['oe']=ev.ratios(w@y,w@p[k].to_numpy(float))
            for metric,v in raw.items():series[k].setdefault(metric,[]).append(v)
    arr={k:{met:np.concatenate(v) for met,v in data.items()} for k,data in series.items()}
    for a,b in pairs:arr[a+' minus '+b]={met:arr[a][met]-arr[b][met] for met in arr[a] if met!='observed'}
    rows=[]
    for k,data in arr.items():
        for met,v in data.items():
            assert np.isfinite(v).all()
            lo,hi=np.quantile(v[1:],[.025,.975]);rows.append(dict(db=db,model=k,metric=met,point=v[0],lo=lo,hi=hi))
    return rows
def calibration(f,p):
    y=f.event.to_numpy(int);z=logit(p.to_numpy());g=f.site.to_numpy()
    predictions=pd.DataFrame({'Original':p,'Offset':np.nan,'Joint':np.nan})
    rows=[]
    for k,(t,v) in enumerate(m.splits(y,g,5,m.SEED),1):
        removed=np.isin(f.person.iloc[t],f.person.iloc[v])
        t=t[~removed]
        assert not set(f.person.iloc[t]).intersection(f.person.iloc[v])
        a=brentq(lambda a:sum(expit(z[t]+a)-y[t]),-15,15)
        fit=LogisticRegression(penalty=None,tol=1e-11,max_iter=2000).fit(z[t,None],y[t])
        b=fit.coef_[0,0];c=fit.intercept_[0]
        predictions.loc[f.index[v],'Offset']=expit(a+z[v])
        predictions.loc[f.index[v],'Joint']=expit(c+b*z[v])
        rows.append(dict(fold=k,n_holdout=len(v),events=y[v].sum(),hospitals=len(set(g[v])),training_rows_purged=int(removed.sum()),offset=a,joint_intercept=c,joint_slope=b))
    save('recalibration_folds',rows)
    save('recalibration',evaluate('eicu',f,predictions,[('Offset','Original'),('Joint','Original')]))
    rows=[]
    for model in predictions:
        for band,sub in predictions[model].groupby(pd.qcut(predictions[model],10,labels=False)):
            rows.append(dict(model=model,decile=band+1,predicted=sub.mean(),observed=f.event.loc[sub.index].mean(),n=len(sub)))
    save('calibration_plot',rows)
def workload(f,p):
    rows=[];diffs=[];bythr=[]
    for subset,frame in [('All',f),('Full therapy',f[f.goals=='full'])]:
        for q in [.1,.2,.3]:
            sites=[]
            for site,sub in frame.groupby('site'):
                n=len(sub);k=int(np.floor(q*n))
                counts=dict(n=n,events=sub.event.sum(),slots=k)
                for model in ['B15','C','B6']:
                    order=p.loc[sub.index,model].sort_index().sort_values(ascending=False,kind='stable').index
                    counts[model]=sub.event.loc[order[:k]].sum()
                sites.append(counts)
            h=pd.DataFrame(sites);zero=h.slots.eq(0)
            rng=np.random.default_rng(m.SEED+91)
            w=np.vstack((np.ones(len(h)),rng.multinomial(len(h),np.full(len(h),1/len(h)),size=2000)))
            sens={}
            for model in ['B15','C','B6']:
                hit=w@h[model];s=hit/(w@h.events);ppv=hit/(w@h.slots);sens[model]=s
                rows.append(dict(subset=subset,q=q,model=model,n=h.n.sum(),events=h.events.sum(),sites=len(h),slots=h.slots.sum(),hits=hit[0],sensitivity=s[0],sens_lo=np.quantile(s[1:],.025),sens_hi=np.quantile(s[1:],.975),ppv=ppv[0],ppv_lo=np.quantile(ppv[1:],.025),ppv_hi=np.quantile(ppv[1:],.975),zero_sites=zero.sum(),zero_n=h.n[zero].sum(),zero_events=h.events[zero].sum()))
            for base in ['C','B6']:
                d=sens['B15']-sens[base]
                diffs.append(dict(subset=subset,q=q,comparison='B15 minus '+base,delta=d[0],lo=np.quantile(d[1:],.025),hi=np.quantile(d[1:],.975)))
    threshold=json.loads((m.O/'development_lock.json').read_text())['models']['M15']['threshold']
    for t in [.05,.10,threshold,.20]:
        flag=p.B15.ge(t);by=flag.groupby(f.site).mean()
        bythr.append(dict(threshold=t,slots=flag.sum(),hits=f.event[flag].sum(),site_p25=by.quantile(.25),site_median=by.median(),site_p75=by.quantile(.75)))
    save('capacity',rows);save('capacity_pairs',diffs);save('fixed_thresholds',bythr)
def main():
    dev,_,_,_=m.load_dev();ext=pd.read_pickle(m.D/'eicu_features_v1.pkl')
    p=pd.read_pickle(m.I/'development_scores.pkl').copy();q=pd.read_pickle(m.I/'external_scores.pkl').copy()
    assert dev.index.equals(p.index) and ext.index.equals(q.index)
    develop(dev,ext,p,q); rows=[];goals=[];coverage=[]
    for db,f,s in [('mimiciv',dev,p),('eicu',ext,q)]:
        s=s[['B6','B','B15','D','C']].rename(columns={'B6':'A','B15':'C15','C':'Compact'})
        rows.extend(evaluate(db,f,s,[('B','A'),('D','B'),('D','C15'),('Compact','C15')]))
        spec=json.loads((m.O/'development_lock.json').read_text())['models']['C']['features']
        for cols,label in [(spec,'Compact'),(m.F,'Full')]:
            coverage.append(dict(db=db,model=label,n=len(f),complete=f[cols].notna().all(axis=1).sum()))
        sg=f.goals.replace({'no_escalation':'limited','other_limit':'limited'})
        for cat,g in f.groupby(sg):
            risk=s.C15.loc[g.index];goals.append(dict(db=db,group=cat,n=len(g),events=g.event.sum(),observed=g.event.mean(),predicted=risk.mean(),oe=g.event.sum()/risk.sum(),auc=m.metrics(g.event,risk)['auc']))
    save('missingness_and_compact',rows);save('care_goals',goals);save('panel_coverage',coverage)
    calibration(ext,q.B15);workload(ext,q)
    base=pd.read_csv(ev.V/'paired.csv').query("comparison=='C minus B15'").set_index(['db','metric'])
    now=pd.DataFrame(rows).query("model=='Compact minus C15'").set_index(['db','metric'])
    np.testing.assert_allclose(now.loc[base.index,['point','lo','hi']],base[['point','lo','hi']],atol=1e-10)
if __name__=='__main__':
    with threadpool_limits(1):main()

"""Prespecified supporting analyses and explanation for the locked v2 model."""
from v2_models import *
from importlib import import_module
from threadpoolctl import threadpool_limits
from scipy.special import expit
import warnings
ev=import_module('24_evaluate_v2')
V=ev.V
def read(path):return json.loads(path.read_text(encoding='utf8'))
def boot_weights(groups,seed):
    _,idx=np.unique(groups,return_inverse=True);n=idx.max()+1;rng=np.random.default_rng(seed)
    yield np.ones((1,len(groups)))
    for _ in range(40):yield rng.multinomial(n,np.full(n,1/n),50)[:,idx].astype(float)
def summary(values):
    a=np.concatenate(values);lo,hi=np.nanquantile(a[1:],[.025,.975])
    return {'point':a[0],'lo':lo,'hi':hi}
def assemble(method,f,p,groups):
    y=f.event.to_numpy(int);p=np.asarray(p)
    sets={}
    for w in boot_weights(groups,12091):
        out=ev.weighted(y,p,w,False)
        out.update(oe=ev.ratios(w@y,w@p))
        for name,value in out.items():sets.setdefault(name,[]).append(value)
    return [dict(subset=method,n=len(f),events=y.sum(),metric=n,**summary(s)) for n,s in sets.items()]
def monitoring_ci(f,s,threshold):
    y=f.event.to_numpy(int)
    order=np.argsort(-s,kind='stable');vals=s[order]
    starts=np.r_[0,np.flatnonzero(np.diff(vals))+1];sets={}
    for w in boot_weights(f.site,SEED+411):
        tot=w.sum(1);events=w@y
        counts=np.add.reduceat(w[:,order],starts,axis=1)
        pos=np.add.reduceat(w[:,order]*y[order],starts,axis=1)
        end=np.cumsum(counts,axis=1)
        for kind,points in [('capacity',[.1,.2,.3]),('threshold',[.05,.10,threshold,.20])]:
            for t in points:
                if kind=='capacity':
                    num=np.floor(t*tot)
                    used=np.clip(ev.ratios(num[:,None]-end+counts,counts),0,1)
                    hit=(np.nan_to_num(used)*pos).sum(1)
                else:
                    flag=(s>=t).astype(float);num=w@flag;hit=w@(flag*y)
                for metric,z in {'sensitivity':ev.ratios(hit,events),'ppv':ev.ratios(hit,num)}.items():sets.setdefault((kind,t,metric),[]).append(z)
    return [dict(kind=k[0],value=k[1],metric=k[2],**summary(v)) for k,v in sets.items()]
def main():
    dev,x,y,g=load_dev();ext=pd.read_pickle(D/'eicu_features_v1.pkl')
    q=pd.read_pickle(I/'development_scores.pkl');p=pd.read_pickle(I/'external_scores.pkl')
    lock=read(O/'development_lock.json');assert ext.index.equals(p.index)
    ex=ext[F].to_numpy(float);xe=ext.event.to_numpy(int)
    iterative_oof=pd.Series(index=dev.index,dtype=float)
    for k,(a,b) in enumerate(splits(y,g,5,SEED),1):
        rec=read(O/f'selection_{k}.json')['specs']['M15']
        model=fit(rec['family'],rec['params'],x[a],y[a],g[a],SEED+k,iterative=True)
        iterative_oof.iloc[b]=predict(model,x[b])
    rec=lock['models']['M15']
    model=fit(rec['family'],rec['params'],x,y,g,SEED+6,iterative=True)
    iterative_ext=predict(model,ex)
    rows=[];melds=[];calbins=[];imp_delta=[]
    for db,f,s,group,alt in [('mimiciv',dev,q.M15,dev.person,iterative_oof),('eicu',ext,p.M15,ext.site,iterative_ext)]:
        if db=='mimiciv':
            order=f.sort_values(['start','adm'],kind='stable')
            time24=(f.dischtime-f.stop).dt.total_seconds().gt(86400)
        else:
            order=f.assign(key=f.adm.astype(str).map(lambda v:hashlib.sha256(('v2-patient-'+v).encode()).hexdigest())).sort_values('key')
            time24=(f.dischtime-f.stop).gt(1440)
        single=f.index.isin(order.drop_duplicates('person').index)
        masks={'one_admission':single,'floor':~f.step,'strict_evidence':f.prior if db=='mimiciv' else f.dx,
               'at_24h':time24,'full_goals':f.goals.eq('full'),'unknown_goals':f.goals.eq('unknown'),'limited_goals':~f.goals.isin(['unknown','full'])}
        for name,mask in masks.items():
            result=assemble(name,f[mask],s[mask],group[mask])
            rows.extend(dict(db=db,**v) for v in result)
        rows.extend(dict(db=db,**v) for v in assemble('iterative_imputer',f,alt,group))
        change={}
        for w in boot_weights(group,12091):
            a=ev.weighted(f.event.to_numpy(int),np.asarray(alt),w,False)
            b=ev.weighted(f.event.to_numpy(int),s.to_numpy(),w,False)
            for n in a:change.setdefault(n,[]).append(a[n]-b[n])
        imp_delta.extend(dict(db=db,metric=n,**summary(v)) for n,v in change.items())
        band=pd.qcut(s,5,labels=False,duplicates='drop')
        for j in np.unique(band):
            mask=band.eq(j);h=f[mask];vv=[]
            for w in boot_weights(group[mask],9102):vv.append((w@h.event.to_numpy(int))/w.sum(1))
            calbins.append(dict(db=db,quintile=j+1,predicted=s[mask].mean(),n=len(h),events=h.event.sum(),**summary(vv)))
        historical=import_module('historical_metrics').meld
        for subset,mask in [('four_labs',f.four),('dialysis_determined',f.dial_independent_or_proven)]:
            h=f[mask];base=s[mask].to_numpy(); yy=h.event.to_numpy(int)
            for nm,flag in [('confirmed',h.confirmed_rule),('any_signal',h.confirmed_rule|h.rrt_signal)]:
                ms=historical(h,flag).to_numpy()
                assert np.isfinite(ms).all()
                store=[]
                for w in boot_weights(group[mask],481):store.append(ev.weighted(yy,base,w,False)['auc']-ev.weighted(yy,ms,w,False)['auc'])
                melds.append(dict(db=db,subset=subset,rule=nm,n=len(h),events=yy.sum(),model_auc=roc_auc_score(yy,base),score_auc=roc_auc_score(yy,ms),**summary(store)))
    pd.DataFrame(rows).to_csv(V/'sensitivity.csv',index=False)
    pd.DataFrame(imp_delta).to_csv(V/'imputation_differences.csv',index=False)
    pd.DataFrame(calbins).to_csv(V/'M15_calibration_intervals.csv',index=False)
    pd.DataFrame(melds).to_csv(V/'meld_comparison.csv',index=False)
    pd.DataFrame(monitoring_ci(ext,p.M15.to_numpy(),rec['threshold'])).to_csv(V/'M15_workload_intervals.csv',index=False)
    h=pd.DataFrame({'site':ext.site,'y':xe,'p':p.M15})
    hospitals=[]
    for _,t in h.groupby('site'):
        pairs=t.y.sum()*(len(t)-t.y.sum())
        concordance=roc_auc_score(t.y,t.p)*pairs if pairs else 0
        hospitals.append((len(t),t.y.sum(),t.p.sum(),pairs,concordance))
    stats=np.array(hospitals);acc=[]
    for w in boot_weights(np.arange(len(stats)),837):
        a=w@stats;acc.append(ev.ratios(a[:,4],a[:,3]))
    loo=(xe.sum()-stats[:,1])/(p.M15.sum()-stats[:,2])
    save(V/'within_hospital.json',dict(sites=len(stats),comparable=int((stats[:,3]>0).sum()),pairs=int(stats[:,3].sum()),**summary(acc),loo_oe=[min(loo),max(loo)]))
    assert rec['family']=='Ridge'
    linear=joblib.load(I/rec['model_file']);imp,sc,lr=[step for _,step in linear.steps]
    contribution=sc.transform(imp.transform(x))*lr.coef_[0]
    table=pd.DataFrame({'feature':F,'median_transformed':imp.statistics_,'mean':sc.mean_,'sd':sc.scale_,'beta':lr.coef_[0],
                        'mean_absolute_log_odds_contribution':np.abs(contribution).mean(0)})
    table.to_csv(V/'linear_explanation.csv',index=False)
    save(V/'linear_intercept.json',{'intercept':float(lr.intercept_[0])})
    verify=expit(sc.transform(imp.transform(ex))@lr.coef_[0]+lr.intercept_[0])
    np.testing.assert_allclose(p.M15,verify,atol=1e-12,rtol=0)
    devscore=expit(contribution.sum(1)+lr.intercept_[0])
    positions=[np.abs(devscore-np.quantile(devscore,percent)).argmin() for percent in [.1,.5,.9]]
    local=pd.DataFrame(contribution[positions],columns=F,index=dev.index[positions]);local['probability']=devscore[positions]
    local.to_pickle(I/'restricted_local_explanations.pkl')
    print('Completed sensitivity, paired imputation, MELD, workload, same-hospital and model reconstruction checks.')
if __name__=='__main__':
    with threadpool_limits(1):main()

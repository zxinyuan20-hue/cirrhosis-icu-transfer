"""Post hoc paired analyses on fixed probabilities. All intervals are paired cluster resampling."""
from v2_models import *
from importlib import import_module
from threadpoolctl import threadpool_limits
ev=import_module('24_evaluate_v2')
V=ROOT/'outputs/analysis/publication_v3';V.mkdir(parents=True,exist_ok=True)
def weights(groups,seed):
    _,idx=np.unique(groups,return_inverse=True);n=idx.max()+1
    rng=np.random.default_rng(seed)
    yield np.ones((1,len(idx)))
    for _ in range(40):yield rng.multinomial(n,np.ones(n)/n,size=50)[:,idx].astype(float)
def summary(z):
    a=np.concatenate(z);assert np.isfinite(a).all()
    lo,hi=np.quantile(a[1:],[.025,.975])
    return {'point':a[0],'lo':lo,'hi':hi}
def pick(score,w,quota):
    ix=np.argsort(-score,kind='stable')
    starts=np.r_[0,1+np.flatnonzero(np.diff(score[ix]))]
    mass=np.add.reduceat(w[:,ix],starts,axis=1)
    before=np.cumsum(mass,axis=1)-mass
    frac=np.divide(quota[:,None]-before,mass,out=np.zeros_like(mass),where=mass>0).clip(0,1)
    flag=np.empty_like(w);flag[:,ix]=np.repeat(frac,np.diff(np.r_[starts,len(ix)]),axis=1)
    np.testing.assert_allclose((flag*w).sum(1),quota)
    return flag
def budgets(f,p):
    y=f.event.to_numpy(int);series={};cross=[]
    for i,w in enumerate(weights(f.site,20261214)):
        events=w@y
        for t in [.1,.2,.3]:
            quota=np.floor(w.sum(1)*t)
            flags={n:pick(p[n].to_numpy(),w,quota) for n in ['M15','B6','C']}
            for b in ['B6','C']:
                a=flags['M15'];bb=flags[b];hit=(w*a)@y;other=(w*bb)@y
                if i==0:
                    assert np.isin(a,[0,1]).all() and np.isin(bb,[0,1]).all()
                    ca=a[0].astype(bool);cb=bb[0].astype(bool)
                    for group,mask in [('both',ca&cb),('full_only',ca&~cb),('other_only',cb&~ca),('neither',~ca&~cb)]:
                        cross.append(dict(capacity=t,reference=b,group=group,n=mask.sum(),deaths=y[mask].sum()))
                for metric,value in {'sensitivity':(hit-other)/events,'ppv':(hit-other)/quota}.items():
                    series.setdefault((t,b,metric),[]).append(value)
    pd.DataFrame(cross).to_csv(V/'capacity_overlap.csv',index=False)
    pd.DataFrame([dict(capacity=k[0],comparison='M15 minus '+k[1],metric=k[2],**summary(v)) for k,v in series.items()]).to_csv(V/'capacity_paired.csv',index=False)
def main():
    results=[]
    for db in ['mimiciv','eicu']:
        f=pd.read_pickle(D/(db+'_features_v1.pkl'))
        p=pd.read_pickle(I/('development_scores.pkl' if db=='mimiciv' else 'external_scores.pkl'))
        assert p.index.equals(f.index)
        if db=='mimiciv':order=f.sort_values(['start','adm'],kind='stable')
        else:
            order=f.assign(key=f.adm.astype(str).map(lambda z:hashlib.sha256(('v2-patient-'+z).encode()).hexdigest())).sort_values('key')
            budgets(f,p)
        masks={'all':f.event.notna(),'ward':~f.step,'diagnostic_evidence':f.prior if db=='mimiciv' else f.dx,
               'one_per_patient':f.index.isin(order.drop_duplicates('person').index),'four_labs':f.four,'incomplete_labs':~f.four}
        for subset,mask in masks.items():
            h=f[mask];q=p.loc[h.index];y=h.event.to_numpy(int)
            group=h.person if db=='mimiciv' else h.site
            store={}
            for w in weights(group,20261290):
                vals={n:ev.weighted(y,q[n].to_numpy(),w,False) for n in ['B6','B15','C','M15']}
                for a,b in [('B15','B6'),('C','M15')]:
                    for metric in ['auc','ap','brier']:store.setdefault((a+' minus '+b,metric),[]).append(vals[a][metric]-vals[b][metric])
            for (label,metric),data in store.items():
                results.append(dict(db=db,subset=subset,n=len(h),events=y.sum(),comparison=label,metric=metric,**summary(data)))
    out=pd.DataFrame(results)
    # Use existing primary intervals as the sole authority for all-patient rows in publication assets.
    master=pd.read_csv(ev.V/'paired.csv').set_index(['db','comparison','metric'])
    for i,row in out[out.subset=='all'].iterrows():
        ref=master.loc[(row.db,row.comparison,row.metric)]
        np.testing.assert_allclose(row.point,ref.point,atol=1e-12)
        out.loc[i,['point','lo','hi']]=ref[['point','lo','hi']].to_numpy()
    out.to_csv(V/'subgroup_paired.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):main()

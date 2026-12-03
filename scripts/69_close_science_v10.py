"""Aggregate transplant timing, score verification and descriptive smooth calibration."""
import ast,json
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import v2_models as m
R=m.ROOT;O=R/'outputs/analysis/final_v10';P=R/'outputs/publication/final_v10'
for d in (O,P):d.mkdir(exist_ok=True,parents=True)
def transplants():
    src=import_module('01_audit')
    tree=ast.parse((R/'scripts/05_transplant_check.py').read_text(encoding='utf8'))
    branch=next(s for s in next(s for s in tree.body if isinstance(s,ast.For)).body if isinstance(s,ast.If))
    rows=[]
    for db in ['mimiciv','eicu']:
        f=pd.read_pickle(m.D/(db+'_audited.pkl')).query('primary')
        env=dict(f=f,db=db);exec(compile(ast.Module(body=[branch],type_ignores=[]),'queries','exec'),env)
        q=env['q']
        if db=='mimiciv':
            q+=" UNION SELECT DISTINCT c.id,'after_same_admission' FROM c JOIN mimiciv_hosp.procedures_icd p ON p.hadm_id=c.adm WHERE (trim(p.icd_code) IN ('5051','5059') OR trim(p.icd_code) LIKE '0FY00Z%%') AND p.chartdate>c.t::date"
        z=src.fetch(db,env['k']+q,env['args'])
        tags={k:set(g.id) for k,g in z.groupby('tag')}
        excluded=set.union(set(),*(tags.get(k,set()) for k in ['procedure_before','past_status','same_day','diagnosed']))
        assert set(f.index)-excluded==set(pd.read_pickle(m.D/(db+'_features_v1.pkl')).index)
        tags['excluded_union']=excluded
        tags['sole_same_day']=tags.get('same_day',set())-tags.get('procedure_before',set())-tags.get('past_status',set())
        for tag,ids in tags.items():rows.append(dict(db=db,tag=tag,admissions=len(ids),events=int(f.loc[list(ids),'event'].sum())))
    pd.DataFrame(rows).to_csv(O/'transplant.csv',index=False)
def basis(z,k):
    a,b,c=k
    h=lambda t:np.maximum(z-t,0)**3
    return np.column_stack((np.ones(len(z)),z,(h(a)-(c-a)/(c-b)*h(b)+(b-a)/(c-b)*h(c))/(c-a)**2))
def curve(y,p,grp):
    z=logit(p);k=np.quantile(z,[.1,.5,.9]);grid=np.linspace(*np.quantile(z,[.025,.975]),80);X=basis(z,k);G=basis(grid,k)
    _,idx=np.unique(grp,return_inverse=True);n=idx.max()+1;rng=np.random.default_rng(1203);curves=[]
    for j in range(501):
        w=np.ones(len(y)) if j==0 else np.bincount(rng.integers(n,size=n),minlength=n)[idx]
        b=np.array([0.,1.,0.])
        for _ in range(30):
            pp=expit(X@b);h=w*pp*(1-pp)
            delta=np.linalg.solve((X.T*h)@X,X.T@(w*(y-pp)));b+=delta
            if max(abs(delta))<1e-7:break
        else:continue
        curves.append(expit(G@b))
    assert len(curves)==501
    return expit(grid),curves[0],*np.quantile(curves[1:],[.025,.975],axis=0)
def main(plot_only=False):
    if not plot_only:transplants()
    meld=import_module('historical_metrics').meld
    old=pd.read_csv(R/'outputs/analysis/validation_v2/meld_comparison.csv'); specs=pd.read_csv(R/'outputs/analysis/optimization_v9/recalibration_folds.csv')
    fig,axes=plt.subplots(2,2,figsize=(8.2,7.4)); rows=[]
    for db,which in [('mimiciv','development'),('eicu','external')]:
        f=pd.read_pickle(m.D/(db+'_features_v1.pkl'));s=pd.read_pickle(m.I/(which+'_scores.pkl'))
        for r in old[old.db==db].itertuples():
            h=f[f.four if r.subset=='four_labs' else f.dial_independent_or_proven]
            flag=h.confirmed_rule | ((r.rule=='any_signal') & h.rrt_signal)
            np.testing.assert_allclose(roc_auc_score(h.event,meld(h,flag)),r.score_auc,atol=1e-12)
        series={'Development · outer holdout':s.M15} if db=='mimiciv' else {'External · frozen':s.M15}
        if db=='eicu':
            for title in ['Intercept update','Joint update']:series[title]=np.zeros(len(f))
            for (_,b),r in zip(m.splits(f.event.to_numpy(int),f.site.to_numpy(),5,m.SEED),specs.itertuples()):
                z=logit(s.M15.iloc[b]);series['Intercept update'][b]=expit(r.offset+z);series['Joint update'][b]=expit(r.joint_intercept+r.joint_slope*z)
        for title,p in series.items():
            x,est,lo,hi=curve(f.event.to_numpy(float),np.asarray(p),f.person if db=='mimiciv' else f.site)
            ax=axes.flat[len(rows)//80];ax.plot([0,max(x)*100],[0,max(x)*100],':',color='gray',label='Ideal')
            ax.fill_between(x*100,lo*100,hi*100,color='#bbdcdb',label='Pointwise 95% CI');ax.plot(x*100,est*100,color='#116861',label='Spline fit')
            ax.plot(np.quantile(p,np.arange(.1,1,.1))*100,np.zeros(9),'|',color='#4f5963',label='Risk deciles')
            ax.set(title=title,xlabel='Predicted mortality (%)',ylabel='Observed mortality (%)');ax.legend(fontsize=8);ax.spines[['top','right']].set_visible(False)
            rows.extend(dict(strategy=title,risk=a,estimate=b,lo=c,hi=d) for a,b,c,d in zip(x,est,lo,hi))
    handles,labels=axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat:ax.get_legend().remove()
    fig.tight_layout(rect=(0,.055,1,1));fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.savefig(P/'FigureS8.pdf');fig.savefig(P/'FigureS8.png',dpi=400);fig.savefig(P/'FigureS8.svg');fig.savefig(P/'FigureS8.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
    pd.DataFrame(rows).to_csv(O/'smooth_calibration.csv',index=False)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--plot-only',action='store_true')
    with threadpool_limits(1):main(parser.parse_args().plot_only)


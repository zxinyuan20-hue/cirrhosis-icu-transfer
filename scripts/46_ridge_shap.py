"""Explain the locked linear predictor with full-development independent-masker SHAP."""
from importlib import import_module
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.special import expit
import shap
v=import_module('45_simd_legends');g=v.g
neg='#2078b3';pos='#bc3265';ink=g.ink
cmap=LinearSegmentedColormap.from_list('value',[neg,'#7283b8','#b35e9a',pos])
qcols=['#2175a4','#5895b0','#78878f','#ba7692','#ac2c59']
groups={'Age + ICU stay':['patient_age','icu_hours'],'Vital signs':['hr','map','rr','spo2'],'Liver tests':['alb','log_bili','log_inr'],'Renal / sodium':['log_cr','log_bun','na'],'Blood counts':['log_plt','log_wbc','hb']}
def explain():
    pipeline=joblib.load(g.I/'v2_development/M15_full.joblib')
    coef=g.coef
    X={db:f[coef.index].to_numpy(float) for db,f in g.features.items()}
    z={db:pipeline[:-1].transform(x) for db,x in X.items()}
    expl=shap.LinearExplainer(pipeline[-1],shap.maskers.Independent(z['mimiciv'],max_samples=len(z['mimiciv'])))
    base=float(expl.expected_value);phi={};probs={};errors={}
    for db in g.dbs:
        vals=expl(z[db]).values;pred=pipeline.predict_proba(X[db])[:,1]
        np.testing.assert_allclose(vals,(z[db]-z['mimiciv'].mean(0))*coef.beta.to_numpy(),rtol=0,atol=1e-12)
        restored=expit(vals.sum(axis=1)+base);errors[db]=float(np.max(np.abs(restored-pred)))
        np.testing.assert_allclose(restored,pred,rtol=0,atol=1e-12)
        if db=='eicu':np.testing.assert_allclose(restored,g.scores[db].M15,rtol=0,atol=1e-12)
        phi[db]=pd.DataFrame(vals,columns=coef.index,index=g.features[db].index);probs[db]=pred
    np.testing.assert_allclose(phi['mimiciv'].abs().mean(),coef.mean_absolute_log_odds_contribution,rtol=0,atol=1e-12)
    stats={'mode':'interventional, independent masker','package_version':shap.__version__,'background_n':len(z['mimiciv']),'base_log_odds':base,'max_probability_reconstruction_error':errors}
    (v.A/'shap_validation.json').write_text(json.dumps(stats,indent=2))
    return base,phi,probs
def stack(x):
    # Within each narrow x-bin distribute the marks symmetrically, retaining every SHAP x-coordinate.
    bins=np.digitize(x,np.linspace(-1.75,1.75,162))
    counts=np.bincount(bins);out=np.zeros(len(x));rng=np.random.default_rng(273)
    for k in np.unique(bins):
        ids=np.flatnonzero(bins==k);rng.shuffle(ids);n=len(ids)
        if n>1:out[ids]=np.linspace(-1,1,n)*.37*np.sqrt(n/counts.max())
    return out
def color_values(raw,ref):
    good=np.sort(ref[np.isfinite(ref)])
    rank=(np.searchsorted(good,raw,'left')+np.searchsorted(good,raw,'right'))/(2*len(good))
    rgba=cmap(rank);rgba[~np.isfinite(raw)]=[.66,.68,.69,.95];return rgba
def water(ax,values,base,lim=None):
    ranking=values.abs().sort_values(ascending=False).index[:5];delta=values.loc[ranking].tolist()+[values.drop(ranking).sum()]
    labs=[g.varmap[k] for k in ranking]+['Other 10 (net)'];path=np.r_[base,base+np.cumsum(delta)]
    if lim is None:lim=(min(path)-.31,max(path)+.32)
    ax.set_xlim(*lim);ax.set_ylim(5.6,-.65);ax.set_yticks(range(6),labels=labs,fontsize=7.2);ax.tick_params(axis='y',length=0,pad=3)
    for i,dx in enumerate(delta):
        start,end=path[i:i+2];col=pos if dx>0 else neg
        ax.barh(i,abs(dx),left=min(start,end),height=.56,color=col,edgecolor='none',zorder=2)
        if i<5:ax.plot([end,end],[i+.28,i+.72],ls=':',color='#80949a',lw=.65)
        ax.text(1.015,i,f'{dx:+.2f}'.replace('-','−'),transform=ax.get_yaxis_transform(),va='center',ha='left',size=7.2,color=col)
    ax.axvline(base,c='#849498',lw=.75,ls=':',zorder=0);ax.spines['left'].set_visible(False);ax.set_xlabel('Cumulative model output (log odds)',fontsize=7.6)
    return path[-1]
def plot(db,base,phi,probs):
    s=phi[db];order=phi['mimiciv'].abs().mean().sort_values(ascending=False).index
    nn=len(s);risk=probs[db];f=plt.figure(figsize=(9.25,10.1),facecolor='white')
    name='MIMIC-IV' if db=='mimiciv' else 'eICU'
    f.text(.035,.968,'SHAP explanation of mortality risk at ICU transfer',fontsize=15,weight='bold',color=ink)
    f.text(.035,.944,f'{name}  ·  {nn:,} transfers  ·  locked 15-predictor ridge model',fontsize=9,color=g.gray)
    ax=f.add_axes([.166,.575,.302,.292]);bx=f.add_axes([.641,.575,.302,.292])
    for axis,title in [(ax,'A   Global importance'),(bx,'B   Distribution of signed SHAP values')]:axis.set_title(title,loc='left',fontsize=10.4,weight='bold',pad=10)
    ys=np.arange(len(order))[::-1];imp=s.abs().mean().loc[order];ax.barh(ys,imp,color='#397c99',height=.62)
    for y,n in zip(ys,imp):ax.text(n+.005,y,f'{n:.3f}',size=7.1,va='center')
    ax.set(yticks=ys,yticklabels=[g.varmap[k] for k in order],ylim=(-.65,14.65),xlim=(0,max(.36,imp.max()+.06)),xlabel='Mean absolute SHAP value (log odds)')
    ax.tick_params(axis='y',length=0,labelsize=8);ax.spines['left'].set_visible(False)
    bx.axvline(0,c='#7a898e',ls=':',lw=.85,zorder=0)
    for i,k in enumerate(order):
        value=s[k].to_numpy();raw=g.features[db][k].to_numpy(float);ref=g.features['mimiciv'][k].to_numpy(float)
        ix=np.random.default_rng(91+i).permutation(nn)
        bx.scatter(value[ix],(ys[i]+stack(value))[ix],s=2.4,color=color_values(raw,ref)[ix],alpha=.86,edgecolors='none',rasterized=True)
    bx.set(ylim=ax.get_ylim(),yticks=ys,yticklabels=[],xlim=(-1.8,1.8),xlabel='SHAP value (log odds)');bx.tick_params(axis='y',length=0)
    bx.spines['left'].set_visible(False)
    f.text(.615,.913,'Predictor value',fontsize=8,va='center')
    grad=f.add_axes([.715,.909,.111,.010]);grad.imshow(np.linspace(0,1,100)[None,:],aspect='auto',cmap=cmap);grad.axis('off')
    f.text(.715,.898,'Low',fontsize=7.2,ha='left');f.text(.826,.898,'High',fontsize=7.2,ha='right')
    f.legend(handles=[Patch(color='#aaadaf',label='Imputed')],loc='center left',bbox_to_anchor=(.84,.913),borderaxespad=0,fontsize=7.5,handlelength=1)
    f.text(.035,.510,'C   Accumulation of contributions by predicted-risk fifth',fontsize=10.5,weight='bold')
    f.text(.035,.487,'Starting point is the mean development log odds. Each line follows the group mean as predictor blocks are added.',fontsize=8)
    cx=f.add_axes([.12,.333,.76,.128]);idx=pd.qcut(pd.Series(risk,index=s.index),5,labels=False)
    avg=s.groupby(idx).mean();assert sorted(sum(groups.values(),[]))==sorted(s.columns)
    for i in range(5):
        terms=[avg.loc[i,ks].sum() for ks in groups.values()];seq=np.r_[base,base+np.cumsum(terms)]
        cx.plot(range(6),seq,marker=['o','s','D','^','v'][i],ms=3.8,lw=1.5,color=qcols[i],label=f'Q{i+1}'+(' (lowest)' if i==0 else ' (highest)' if i==4 else ''))
    cx.set(xticks=range(6),xticklabels=['Baseline',*groups],ylabel='Mean log odds');cx.grid(axis='y',color='#dbe3e6',lw=.5)
    cx.legend(loc='lower center',bbox_to_anchor=(.50,1.01),ncol=5,fontsize=7.25,borderaxespad=0,columnspacing=1.2,handlelength=1.4)
    f.text(.035,.262,'Risk-group waterfalls',fontsize=10.5,weight='bold')
    f.legend(handles=[Patch(color=pos,label='Raises modeled risk'),Patch(color=neg,label='Lowers modeled risk'),line_base()],loc='center left',bbox_to_anchor=(.28,.266),ncol=3,fontsize=7.8,handlelength=1.5,borderaxespad=0)
    dx=f.add_axes([.166,.083,.302,.136]);ex=f.add_axes([.641,.083,.302,.136])
    allpaths=[]
    for i in [0,4]:
        z=avg.loc[i];ks=z.abs().nlargest(5).index
        allpaths.extend(np.r_[base,base+np.cumsum([*z[ks],z.drop(ks).sum()])])
    limits=(min(allpaths)-.10,max(allpaths)+.10)
    for axis,i,panel in [(dx,0,'D'),(ex,4,'E')]:
        endpoint=water(axis,avg.loc[i],base,limits);n=int((idx==i).sum())
        axis.set_title(f'{panel}   Q{i+1}  ·  {n:,} transfers  ·  end {endpoint:.2f}',loc='left',fontsize=9.2,weight='bold',pad=8)
        np.testing.assert_allclose(endpoint,base+s[idx==i].sum(axis=1).mean(),atol=1e-12)
    f.text(.035,.024,'A–B share the development feature order. D–E show signed group-mean contributions; their sum plus baseline gives the end log odds.',fontsize=7.6)
    # The middle trajectory spans both columns. The gradient is a color key, not a data panel.
    v.publish(f,'Figure6' if db=='mimiciv' else 'FigureS6',[[ax,bx],[cx],[dx,ex]])
def line_base():return Line2D([],[],ls=':',c='#849498',label='Baseline log odds')
if __name__=='__main__':
    base,phi,probs=explain()
    for db in g.dbs:plot(db,base,phi,probs)
    pd.DataFrame({db:phi[db].abs().mean() for db in g.dbs}).sort_values('mimiciv',ascending=False).to_csv(v.A/'global_mean_absolute_shap.csv')

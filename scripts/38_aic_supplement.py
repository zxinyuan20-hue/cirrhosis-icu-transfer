"""Supplementary figures for the ICU transfer prediction study."""
from importlib import import_module
g=import_module('37_aic_figures')
from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.metrics import roc_curve,precision_recall_curve
from matplotlib.lines import Line2D
fig,txt,strip,panel,forest,mark,save,ci=g.fig,g.txt,g.strip,g.panel,g.forest,g.mark,g.save,g.ci
def external():
    f=fig(4.65);a=panel(f,.085,.34,.365,.50,'A   External ROC');b=panel(f,.59,.34,.365,.50,'B   External precision–recall')
    s=g.scores['eicu'];y=g.features['eicu'].event
    for k,label in g.modelnames.items():
        fp,tp,_=roc_curve(y,s[k]);pr,rec,_=precision_recall_curve(y,s[k])
        a.plot(fp,tp,c=g.mc[k],ls=g.ls[k],lw=1.4,label=label);b.step(rec,pr,where='post',c=g.mc[k],ls=g.ls[k],lw=1.2)
    a.plot([0,1],[0,1],ls=':',lw=.7,c=g.gray);b.axhline(y.mean(),ls=':',lw=.7,c=g.gray)
    a.set(xlabel='False-positive rate',ylabel='Sensitivity');b.set(xlabel='Recall',ylabel='Precision')
    f.legend(*a.get_legend_handles_labels(),ncol=3,loc='upper center',fontsize=8)
    strip(f,.205,'External cohort   |   3,198 transfers and 196 subsequent deaths')
    for i,k in enumerate(g.modelnames):
        x=.025+i*.325;txt(f,x,.147,g.modelnames[k],8.3,True)
        for j,met in enumerate(['auc','ap']):txt(f,x,.091-j*.047,('AUROC   ' if j==0 else 'AP           ')+ci(g.perf.loc['eicu',k,met]),7.6)
    save(f,'FigureS1')
def compression():
    f=fig(5.25);ax=panel(f,.09,.275,.36,.55,'A   Performance by model size');bx=panel(f,.58,.275,.36,.55,'B   Variable retention')
    t=pd.read_csv(g.D/'compact_inner_6.csv').groupby(['k','strength']).auc.agg(['mean','sem']).reset_index();z=t.loc[t.groupby('k')['mean'].idxmax()].sort_values('k')
    final=json.loads((g.D/'compact_6.json').read_text());cut=final['one_se_cut']
    ax.errorbar(z.k,z['mean'],yerr=z['sem'],fmt='o-',ms=4.5,lw=1.1,color=g.teal,capsize=3)
    ax.axhline(cut,ls='--',c=g.gray,lw=.85);ax.set(xticks=z.k,xlabel='Number of predictors',ylabel='Mean inner-fold AUROC');ax.grid(axis='y',lw=.4,color=g.rule)
    ranks=final['ranking'];fr=pd.read_csv(g.D/'feature_retention.csv').pivot(index='feature',columns='fold',values='retained')
    bx.set(xlim=(-.45,5.5),ylim=(14.5,-.5),yticks=np.arange(15),yticklabels=[g.varmap[k] for k in ranks],xticks=range(6),xticklabels=['1','2','3','4','5','Full'],xlabel='Training partition');bx.tick_params(axis='y',length=0,labelsize=7)
    for i,k in enumerate(ranks):
        for j in range(6):
            value=fr.loc[k,j+1] if j<5 else k in final['features']
            bx.scatter(j,i,s=15,marker='s',color=(g.teal if value else '#e3e9ea'))
    strip(f,.132,'Full-development selection')
    txt(f,.026,.077,f'One-SE cutoff  {cut:.3f}',8.4,True);txt(f,.344,.077,'Selected size  8 of 15',8.4,True);txt(f,.68,.077,'Inverse penalty  C = 0.02',8.4,True)
    txt(f,.026,.027,'Error bars show one standard error. Filled teal squares indicate selected predictors.',7.5)
    save(f,'FigureS2')
def contributions():
    f=fig(6.1);p=g.coef.sort_values('mean_absolute_log_odds_contribution',ascending=False)
    left=.052;right=.976;xs=[.269,.577];b=.18;h=.64
    for j,x in enumerate(xs):txt(f,x,.929,chr(65+j)+'   '+g.dbnames[j],10,True,color=g.co[j]);txt(f,x,.875,'Contribution to log odds',8)
    txt(f,.025,.875,'Predictor',8.4,True);txt(f,.81,.875,'Ridge coefficient',8.4,True)
    for j,db in enumerate(g.dbs):
        a=forest(f,xs[j],b,.205,h,(-.82,.82),[-.6,0,.6]);a.axvline(0,c=g.gray,ls=':',lw=.8)
        x=g.features[db][p.index].fillna(p.median_transformed);z=((x-p['mean'])/p.sd)*p.beta
        for i,(k,r) in enumerate(p.iterrows()):
            q=z[k].quantile([.1,.25,.5,.75,.9]);y=(14.5-i)/15
            assert max(abs(q))<.82
            a.plot([q.iloc[0],q.iloc[4]],[y,y],c=g.co[j],lw=.7);a.plot([q.iloc[1],q.iloc[3]],[y,y],c=g.co[j],lw=3)
            a.scatter(q.iloc[2],y,s=12,marker=g.sym[j],color=g.ink,zorder=4)
            if j==0:txt(f,.025,b+y*h,g.varmap[k],8);txt(f,.84,b+y*h,f'{r.beta:+.3f}'.replace('-','−'),8)
    strip(f,.092,'Distribution across transfers for the same locked 15-variable ridge model')
    txt(f,.025,.039,'Thin line: 10th–90th percentiles. Thick line: interquartile range. Marker: median. Coefficients are per training SD.',7.6)
    save(f,'FigureS3')
def decision():
    f=fig(4.85);a=panel(f,.095,.355,.36,.48,'A   Including reference strategies');b=panel(f,.598,.355,.36,.48,'B   Model strategies in detail')
    d=pd.read_csv(g.V/'external_dca.csv')
    for ax in [a,b]:
        for k,label in g.modelnames.items():
            s=d[d.model==k];ax.plot(s.threshold*100,s.model_nb*100,c=g.mc[k],ls=g.ls[k],lw=1.5,label=label)
        if ax==a:ax.plot(s.threshold*100,s.all_nb*100,ls='-.',c='#859597',lw=.9,label='Review all')
        ax.axhline(0,c='#84949a',lw=.8);ax.set(xlabel='Review threshold (%)',ylabel='Net benefit per 100 transfers',xticks=[5,10,15,20])
    f.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=4,fontsize=8)
    strip(f,.224,'Net benefit per 100 external transfers')
    for i,k in enumerate(g.modelnames):
        y=.161-i*.048;txt(f,.024,y,g.modelnames[k],8,True)
        for j,t in enumerate([.05,.10,.15,.20]):
            s=d[(d.model==k)&np.isclose(d.threshold,t)].iloc[0];txt(f,.23+j*.185,y,f'{s.model_nb*100:.2f} at {t:.0%}',7.8)
    save(f,'FigureS4')
def subgroups():
    f=fig(4.8);s=pd.read_csv(g.N/'subgroup_paired.csv');s=s[(s.metric=='auc')&(s.comparison=='B15 minus B6')].set_index(['db','subset'])
    labs=['All admissions','Ward transfers','Stricter evidence','One stay / person','Four tests available','Four tests incomplete'];keys=['all','ward','diagnostic_evidence','one_per_patient','four_labs','incomplete_labs']
    cols=[.302,.689];nums=[.445,.832];h=.49;b=.24
    for j,db in enumerate(g.dbs):
        x=cols[j];txt(f,x-.09,.93,chr(65+j)+'   '+g.dbnames[j],10,True,color=g.co[j]);txt(f,x-.091,.83,'N / deaths',7.6,True);txt(f,nums[j],.83,'ΔAUROC (95% CI)',7.5,True)
        ax=forest(f,x,b,.13,h,(-.05,.20),[-.05,0,.1,.2]);ax.set_xticks([-.05,0,.1,.2],['−.05','0','.10','.20']);ax.axvline(0,c=g.gray,ls=':',lw=.8)
        for i,key in enumerate(keys):
            r=s.loc[db,key];y=(5.5-i)/6
            if j==0:txt(f,.016,b+h*y,labs[i],7.8,i==0)
            txt(f,x-.093,b+h*y,f'{int(r.n):,} / {int(r.events)}',7.3)
            mark(ax,r,y,g.co[j],g.sym[j]);txt(f,nums[j],b+h*y,ci(r),7.05)
    strip(f,.121,'Paired AUROC increment from adding nine laboratory values to the six bedside variables')
    txt(f,.02,.055,'Four tests: bilirubin, INR, creatinine and sodium. Subset intervals are descriptive. See Table S5 for compact-model differences.',7.3)
    save(f,'FigureS5')
if __name__=='__main__':external();compression();contributions();decision();subgroups()

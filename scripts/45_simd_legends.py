"""Recompose the v4 plots at final physical size with explicit semantic legends."""
from pathlib import Path
from importlib import import_module
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
g=import_module('37_aic_figures')
s=import_module('38_aic_supplement')
R=g.ROOT;P=R/'outputs/publication/final_v10';A=R/'outputs/audit/publication_v5'
P.mkdir(parents=True,exist_ok=True);A.mkdir(parents=True,exist_ok=True)
def line(text,color,style='-',marker=None):
    return Line2D([],[],label=text,color=color,ls=style,marker=marker,lw=1.45,ms=4)
def fill(text,color,alpha=1):return Patch(label=text,facecolor=color,alpha=alpha,edgecolor='none')
g.mc['B6']='#776486'
g.ls['B6']=(0,(4,2,1,2))
coh=[line('MIMIC-IV',g.teal,'-','o'),line('eICU',g.orange,'--','s')]
zero=line('Zero difference',g.gray,':')
mods=[line(label,g.mc[k],g.ls[k]) for k,label in g.modelnames.items()]
title={
'Figure1':'Cohort assembly and the ICU transfer landmark',
'Figure2':'Candidate algorithms and selection across training partitions',
'Figure3':'Paired model comparisons across cohorts',
'Figure4':'Discrimination, calibration and net benefit at ICU transfer',
'Figure5':'Identifying deaths at a fixed ward-review capacity',
'FigureS1':'External discrimination of the three transfer models',
'FigureS2':'Selection and stability of the compact predictor set',
'FigureS3':'Distribution of signed contributions to the locked model',
'FigureS4':'Net benefit of risk-guided review in eICU',
'FigureS5':'Increment from laboratory measures across clinical subsets'}
keys={
'Figure1':[],
'Figure2':[[line('Shortlisted on the full development set',g.teal,'-','o'),line('Other candidate', '#657b87','-','o'),line('Whiskers: 95% patient-cluster CI',g.gray,'-')]],
'Figure3':[[*coh,zero,line('Bars: paired 95% cluster CI',g.gray,'-')]],
'Figure4':[[line('MIMIC-IV development (out of fold)',g.teal),line('eICU external validation',g.orange,'--'),fill('A–B: pointwise 95% CI',g.teal,.22)]],
'Figure5':[[line(label,g.mc[k],g.ls[k],{'B6':'^','M15':'o','C':'s'}[k]) for k,label in g.modelnames.items()]],
'FigureS1':[mods,[line('ROC diagonal: chance',g.gray,':'),line('PR horizontal: mortality prevalence (6.13%)',g.gray,':')]],
'FigureS2':[[line('Mean AUROC ± 1 SE',g.teal,'-','o'),line('One-SE cutoff',g.gray,'--'),fill('Retained',g.teal),fill('Omitted','#e3e9ea')]],
'FigureS3':[[*coh,line('Thin: P10–P90',g.gray),Line2D([],[],color=g.gray,lw=3.2,label='Thick: IQR'),line('Marker: median',g.ink,'None','o')]],
'FigureS4':[[*mods,line('Review all','#859597','-.'),line('Review none (zero)','#84949a')]],
'FigureS5':[[*coh,zero,line('Bars: paired 95% cluster CI',g.gray)]]}
def publish(f,name,rows=None):
    f.canvas.draw()
    f.savefig(P/(name+'.pdf'),format='pdf',dpi=320)
    f.savefig(P/(name+'.svg'),format='svg',dpi=320)
    f.savefig(P/(name+'.png'),format='png',dpi=600)
    f.savefig(P/(name+'.tiff'),format='tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)
def plate(f,name):
    for leg in list(f.legends):leg.remove()
    # Leave the native panel scales and text sizes intact when reserving a legend rail.
    w,h=f.get_size_inches();extra=.45+len(keys[name])*.24
    trim={'Figure5':.45,'FigureS1':.31,'FigureS2':.39,'FigureS4':.33}.get(name,0)
    height=h+extra-trim;scale=h/height;f.set_size_inches(w,height)
    for ax in f.axes:
        x,y,ww,hh=ax.get_position().bounds;ax.set_position([x,y*scale,ww,hh*scale])
    for tx in f.texts:
        x,y=tx.get_position();tx.set_position((x,y*scale))
    for art in f.artists:
        if isinstance(art,Rectangle):
            art.set_y(art.get_y()*scale);art.set_height(art.get_height()*scale)
        elif isinstance(art,Line2D) and art.get_transform() is f.transFigure:
            art.set_ydata(np.asarray(art.get_ydata())*scale)
    f.text(.025,1-.22/height,title[name],ha='left',va='center',weight='bold',fontsize=13.2,color=g.ink)
    for i,handles in enumerate(keys[name]):
        f.legend(handles=handles,loc='center left',bbox_to_anchor=(.019,1-(.46+.22*i)/height),ncol=len(handles),handlelength=1.9,handletextpad=.55,columnspacing=1.45,fontsize=8.3,borderaxespad=0)
    f.add_artist(Line2D([.024,.976],[(h-trim+.04)/height]*2,transform=f.transFigure,color='#a7b8bd',lw=.6))
    nr=2 if name in ['Figure3','Figure4'] else len(f.axes)
    publish(f,name,[f.axes[i:i+nr] for i in range(0,len(f.axes),nr)])
def validated_curves():
    from sklearn.metrics import roc_curve,precision_recall_curve
    f=g.fig(7.55)
    a,b,c,d=[g.panel(f,x,y,.36,.247,t) for x,y,t in [(.093,.676,'A   Receiver operating characteristic'),(.585,.676,'B   Precision–recall'),(.093,.253,'C   Agreement by risk fifth'),(.585,.253,'D   Net benefit of review')]]
    for j,db in enumerate(g.dbs):
        y=g.features[db].event.to_numpy();p=g.scores[db].M15.to_numpy();col=g.co[j];ls=['-','--'][j]
        fp,tp,_=roc_curve(y,p);prec,rec,_=precision_recall_curve(y,p)
        z=pd.read_csv(R/f'outputs/analysis/publication_v4/{db}_curve_intervals.csv')
        for ax,lo,hi in [(a,'roc_lo','roc_hi'),(b,'pr_lo','pr_hi')]:ax.fill_between(z.grid,z[lo],z[hi],color=col,alpha=.13,lw=0)
        a.plot(fp,tp,c=col,ls=ls,lw=1.55);b.step(rec,prec,where='post',c=col,ls=ls,lw=1.35)
        v=g.cal[g.cal.db==db];c.errorbar(v.predicted*100,v.point*100,yerr=[(v.point-v.lo)*100,(v.hi-v.point)*100],fmt=g.sym[j]+ls,ms=4.2,color=col,capsize=2.4,lw=1.2)
        q=np.linspace(.05,.2,31);rate=y.mean()
        nb=[((y*(p>=t)).sum()-(1-y)[p>=t].sum()*t/(1-t))*100/len(y) for t in q]
        d.plot(q*100,nb,c=col,ls=ls,lw=1.55);d.plot(q*100,(rate-(1-rate)*q/(1-q))*100,c=col,ls=':',lw=1)
    a.plot([0,1],[0,1],c=g.gray,ls=':',lw=.85);c.plot([0,34],[0,34],c=g.gray,ls=':',lw=.85);d.axhline(0,c='#61757a',ls='-.',lw=.9)
    for ax,x,y in [(a,'False-positive rate','Sensitivity'),(b,'Recall','Precision'),(c,'Mean predicted mortality (%)','Observed mortality (%)'),(d,'Review threshold (%)','Net benefit per 100 transfers')]:
        ax.set(xlabel=x,ylabel=y);ax.grid(axis='y',color='#d6dfe1',lw=.42)
    for ax in [a,b]:ax.set(xlim=(0,1),ylim=(0,1.02))
    c.set(xlim=(0,34),ylim=(0,34));d.set_xticks([5,10,15,20])
    def symbol(x,y,handle,label):
        handle.set_data([x,x+.030],[y,y]);handle.set_transform(f.transFigure);f.add_artist(handle)
        g.txt(f,x+.039,y,label,7.9)
    symbol(.093,.967,line('',g.gray,':'),'Chance discrimination')
    g.txt(f,.585,.967,'Pointwise band over recall 0.05–0.95',7.8)
    for x,m,label in [(.093,'auc','AUROC'),(.585,'ap','AP')]:
        for j,db in enumerate(g.dbs):
            z=g.perf.loc[db,'M15',m]
            g.txt(f,x,.592-.026*j,f'{g.dbnames[j]}   {label} {z.point:.3f}  ({z.lo:.3f}, {z.hi:.3f})',8.1,color=g.co[j])
    symbol(.093,.160,line('',g.gray,':'),'Ideal calibration')
    g.txt(f,.093,.132,'Circles / squares: risk fifths with 95% CI',7.8)
    symbol(.585,.160,line('',g.gray,':'),'Review all, by cohort')
    symbol(.585,.132,line('',g.gray,'-.'),'Review none')
    g.strip(f,.091,'Deaths / transfers by predicted-risk fifth, Q1 (lowest) to Q5 (highest)',.031)
    for j,db in enumerate(g.dbs):
        yy=.056-j*.031;g.txt(f,.027,yy,g.dbnames[j],8,True,color=g.co[j])
        for i,r in enumerate(g.cal[g.cal.db==db].itertuples()):g.txt(f,.22+i*.162,yy,f'{r.events} / {r.n}',8,ha='center')
    plate(f,'Figure4')
def run():
    # The v4 builders supply the original artists; output routing applies only in this process.
    g.save=plate;s.save=plate
    for func in [g.flow,g.screen,g.contrasts,validated_curves,g.capacity,s.external,s.compression,s.contributions,s.decision,s.subgroups]:func()
if __name__=='__main__':run()

"""Cirrhosis ICU transfer. Render the AIC-style plates from frozen cohort/score files."""
from pathlib import Path
import json,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,precision_recall_curve
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'outputs/publication/aic_v4';A=ROOT/'outputs/audit/publication_v4'
V=ROOT/'outputs/analysis/validation_v2';D=ROOT/'outputs/analysis/development_v2';N=ROOT/'outputs/analysis/publication_v3'
I=ROOT/'data/internal';P.mkdir(exist_ok=True,parents=True);A.mkdir(exist_ok=True,parents=True)
ink='#173543';teal='#14776f';orange='#a25727';gray='#51656d';rule='#c6d3d4';band='#eaf0f0';navy='#284c66'
mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#82979d','xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'legend.frameon':False,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.major.size':3,'ytick.major.size':3})
dbs=['mimiciv','eicu']; dbnames=['MIMIC-IV','eICU'];co=[teal,orange];sym=['o','s']
features={db:pd.read_pickle(I/(db+'_features_v1.pkl')) for db in dbs}
scores={db:pd.read_pickle(I/'v2_development'/name) for db,name in zip(dbs,['development_scores.pkl','external_scores.pkl'])}
for db in dbs:assert features[db].index.equals(scores[db].index)
perf=pd.read_csv(V/'performance.csv').set_index(['db','model','metric']);paired=pd.read_csv(V/'paired.csv').set_index(['db','comparison','metric'])
cal=pd.read_csv(V/'M15_calibration_intervals.csv');wl=pd.read_csv(V/'external_workload.csv')
coef=pd.read_csv(V/'linear_explanation.csv').set_index('feature')
variables=['Age','ICU duration','Heart rate','Mean arterial pressure','Respiratory rate','Oxygen saturation','Albumin','Total bilirubin','INR','Creatinine','Sodium','Blood urea nitrogen','Platelets','White blood cells','Hemoglobin']
varmap=dict(zip(coef.index,variables))
modelnames={'B6':'Bedside (6)','M15':'Full (15)','C':'Compact (8)'};mc={'B6':gray,'M15':navy,'C':'#976237'};ls={'B6':':','M15':'-','C':'--'}
def fig(h):return plt.figure(figsize=(8.4,h),facecolor='white')
def txt(f,x,y,s,size=8,bold=False,**kw):
    return f.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',va='center',**kw)
def strip(f,y,s,h=.043):
    f.add_artist(Rectangle((.014,y-h/2),.972,h,transform=f.transFigure,fc=band,ec='none',zorder=-1));txt(f,.024,y,s,8.4,True)
def ci(r,d=3):
    return (f'{r.point:.{d}f}  ({r.lo:.{d}f}, {r.hi:.{d}f})').replace('-','−')
def panel(f,x,y,w,h,title):
    ax=f.add_axes([x,y,w,h]);ax.set_title(title,loc='left',fontweight='bold',pad=8,fontsize=10,color=ink);return ax
def forest(f,x,y,w,h,lim,ticks):
    ax=f.add_axes([x,y,w,h]);ax.set_xlim(*lim);ax.set_xticks(ticks);ax.set_ylim(0,1);ax.set_yticks([]);ax.set_facecolor('none');ax.spines['left'].set_visible(False);return ax
def mark(ax,r,y,c,m):
    ax.errorbar(r.point,y,xerr=[[r.point-r.lo],[r.hi-r.point]],fmt=m,ms=4,elinewidth=1,capsize=2,color=c)
def save(f,name):
    f.canvas.draw()
    f.savefig(P/(name+'.pdf'),format='pdf')
    f.savefig(P/(name+'.svg'),format='svg')
    f.savefig(P/(name+'.png'),format='png',dpi=600)
    f.savefig(P/(name+'.tiff'),format='tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)
def flow():
    f=fig(5.65);data=pd.read_csv(ROOT/'outputs/analysis/formal_v1/cohort_flow.csv')
    for j,db in enumerate(dbs):
        ax=f.add_axes([.025+.495*j,.24,.457,.69]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');g=data[data.db==db].reset_index(drop=True)
        ax.text(.5,1.045,dbnames[j]+'  |  '+['Development','External validation'][j],ha='center',weight='bold',size=11,color=co[j])
        def box(y,title,value):
            ax.add_patch(Rectangle((.007,y),.986,.135,fc='white',ec='#819397',lw=.85))
            ax.text(.5,y+.092,title,ha='center',va='center',size=8.5)
            ax.text(.5,y+.038,value,ha='center',va='center',weight='bold',size=9.3)
        box(.83,'Transfers screened with timely cirrhosis evidence',f"{g.n[0]:,} admissions")
        ax.annotate('',xy=(.055,.445),xytext=(.055,.83),arrowprops=dict(arrowstyle='-|>',lw=.8,color=gray))
        ax.text(.11,.774,'Sequential exclusions',weight='bold')
        for k,(y,lab) in enumerate(zip([.704,.632,.560],['Ineligible transfer route','Comfort-only care','Liver transplant'])):
            ax.text(.11,y,lab);ax.text(.95,y,f'{g.removed_n.iloc[k+1]:,}',ha='right')
        n=len(features[db]);ev=int(features[db].event.sum());box(.305,'Alive at transfer to ward or step-down care',f'{n:,} admissions  ·  {features[db].person.nunique():,} patients')
        ax.plot([.5,.5],[.305,.245],color=gray,lw=.8);ax.plot([.25,.75],[.245,.245],color=gray,lw=.8)
        for x,num,tag in [(0.25,ev,'In-hospital death'),(.75,n-ev,'Discharged alive')]:
            ax.annotate('',xy=(x,.192),xytext=(x,.245),arrowprops=dict(arrowstyle='-|>',lw=.7,color=gray))
            ax.text(x,.133,tag,ha='center');ax.text(x,.06,f'{num:,} ({num/n:.1%})',ha='center',weight='bold',color=co[j],size=10)
    strip(f,.233,'Information available at ICU transfer')
    for x,s,b in [(.035,'Prior 48 h','Last laboratory result'),(.282,'Prior 24 h','Last vital signs'),(.515,'ICU departure','Prediction time'),(.74,'Rest of admission','Hospital discharge or death')]:
        txt(f,x,.155,s,8.9,True);txt(f,x,.105,b,8)
    txt(f,.026,.035,'Measurement windows start no earlier than ICU admission. Death after ICU readmission is included.',7.5)
    save(f,'Figure1')
def screen():
    f=fig(5.7);g=perf.xs(('mimiciv',),level=('db',));names=['Ridge','ElasticNet','GAM','RF','ExtraTrees','XGBoost','LightGBM','CatBoost','SVM']
    names.sort(key=lambda n:-g.loc['screen_'+n,'auc'].point)
    labels={'RF':'Random forest','ElasticNet':'Elastic net','GAM':'Additive logistic','Ridge':'Ridge logistic','ExtraTrees':'Extra Trees','SVM':'RBF-SVM'}
    xo=[.218,.468,.718];b=.34;h=.42
    strip(f,.943,'A    Nine fixed starting configurations evaluated on the same held-out admissions')
    txt(f,.023,.859,'Algorithm',8.5,True)
    for x,s in zip(xo,['AUROC','Average precision','Brier score']):txt(f,x,.859,s,8.7,True)
    txt(f,.925,.859,'Finalist',8.3,True,ha='center')
    axes=[forest(f,x,b,.125,h,lim,ticks) for x,lim,ticks in zip(xo,[(.70,.85),(.21,.43),(.06,.087)],[[.70,.77,.84],[.22,.32,.42],[.06,.07,.08]])]
    for i,n in enumerate(names):
        y=(8.5-i)/9;Y=b+y*h;c=teal if n in ['Ridge','GAM','CatBoost'] else '#657b87'
        txt(f,.023,Y,labels.get(n,n),8.3,n=='Ridge')
        for ax,x,k,d in zip(axes,xo,['auc','ap','brier'],[3,3,4]):
            r=g.loc['screen_'+n,k];mark(ax,r,y,c,'o');txt(f,x+.135,Y,f'{r.point:.{d}f}',7.8)
        txt(f,.925,Y,'Yes' if n in ['Ridge','GAM','CatBoost'] else '—',7.8,ha='center',color=c)
    strip(f,.215,'B    Family selected within each outer training partition and on the full development cohort')
    wins=pd.read_csv(D/'fold_winners.csv')
    for i,r in wins.iterrows():
        x=.035+i*.162;txt(f,x,.148,'Full cohort' if r['fold']=='full' else 'Fold '+str(r['fold']),8.4,True);txt(f,x,.097,labels.get(r.winner,r.winner),8,color=teal if i==5 else gray)
    txt(f,.023,.031,'Bars show 95% patient-cluster intervals. Finalists entered tuning on all development admissions.',7.5)
    save(f,'Figure2')
def contrasts():
    f=fig(6.45);cols=[.263,.643];nums=[.403,.783];w=.124
    for j,x in enumerate(cols):txt(f,x,.961,chr(65+j)+'   '+dbnames[j],10.5,True,color=co[j]);txt(f,x,.918,['2,269 transfers · 206 deaths','3,198 transfers · 196 deaths'][j],8)
    blocks=[('Discrimination','auc',(-.055,.15),[-.05,0,.05,.10],3),('Average precision','ap',(-.09,.22),[-.05,0,.10,.20],3),('Probability error','brier',(-.011,.006),[-.01,-.005,0,.005],4)]
    contrasts=['M15 minus B15','B15 minus B6','C minus M15'];lines=['Selected − full ridge','With labs − bedside','Compact − full']
    for i,(section,k,lim,ticks,dc) in enumerate(blocks):
        top=.844-i*.268;b=top-.168;h=.15
        strip(f,top,section+'    |    '+{'auc':'ΔAUROC','ap':'ΔAP','brier':'ΔBrier score'}[k],.040)
        for j,(db,x) in enumerate(zip(dbs,cols)):
            ax=forest(f,x,b,w,h,lim,ticks);ax.axvline(0,ls=':',lw=.8,color=gray)
            ax.tick_params(axis='x',labelsize=7,pad=2)
            if k=='ap':ax.set_xticks([-.05,0,.10,.20],['−.05','0','.10','.20'])
            if k=='brier':ax.set_xticks([-.01,0,.005],['−.010','0','.005'])
            for t,comp in enumerate(contrasts):
                y=(2.5-t)/3;r=paired.loc[db,comp,k]
                if j==0:txt(f,.025,b+y*h,lines[t],8)
                mark(ax,r,y,co[j],sym[j]);txt(f,nums[j],b+y*h,ci(r,dc) if not (j==1 and t==0) else '0  (identical scores)',7.6)
    txt(f,.024,.030,'Paired differences (95% CI). Lower Brier scores indicate smaller prediction error.',7.6)
    save(f,'Figure3')
def envelopes(y,s,cluster):
    order=np.argsort(-s,kind='stable');y=y[order];s=s[order]
    starts=np.r_[0,1+np.flatnonzero(np.diff(s))]
    sites,group=np.unique(np.asarray(cluster)[order],return_inverse=True)
    rng=np.random.default_rng(241201);grid=np.linspace(.05,.95,91)
    roc=[];precision=[]
    for _ in range(2000):
        w=np.bincount(rng.integers(len(sites),size=len(sites)),minlength=len(sites))[group]
        tp=np.r_[0,np.cumsum(np.add.reduceat(w*y,starts))];fp=np.r_[0,np.cumsum(np.add.reduceat(w*(1-y),starts))]
        tpr=tp/tp[-1];fpr=fp/fp[-1]
        roc.append(np.interp(grid,fpr,tpr))
        at=np.searchsorted(tpr,grid,side='left')
        precision.append(tp[at]/(tp[at]+fp[at]))
    return grid,np.quantile(roc,[.025,.975],axis=0),np.quantile(precision,[.025,.975],axis=0)
def validation():
    f=fig(7.0);axes=[panel(f,x,y,.365,.266,t) for x,y,t in [(.088,.635,'A   ROC curves'),(.594,.635,'B   Precision–recall curves'),(.088,.231,'C   Calibration by fifth of risk'),(.594,.231,'D   Decision curves')]]
    a,b,c,d=axes
    for j,db in enumerate(dbs):
        y=features[db].event.to_numpy(int);s=scores[db].M15.to_numpy();col=co[j];style=['-','--'][j];name=dbnames[j]
        fp,tp,_=roc_curve(y,s);pr,rec,_=precision_recall_curve(y,s)
        grid,roc_band,pr_band=envelopes(y,s,features[db]['person' if j==0 else 'site'])
        agg=ROOT/'outputs/analysis/publication_v4';agg.mkdir(exist_ok=True)
        pd.DataFrame({'grid':grid,'roc_lo':roc_band[0],'roc_hi':roc_band[1],'pr_lo':pr_band[0],'pr_hi':pr_band[1]}).to_csv(agg/(db+'_curve_intervals.csv'),index=False)
        a.fill_between(grid,*roc_band,color=col,alpha=.10,lw=0);b.fill_between(grid,*pr_band,color=col,alpha=.10,lw=0)
        a.plot(fp,tp,color=col,ls=style,lw=1.35,label=f'{name}   {perf.loc[db,"M15","auc"].point:.3f}')
        b.step(rec,pr,where='post',color=col,ls=style,lw=1.15,label=f'{name}   {perf.loc[db,"M15","ap"].point:.3f}')
        g=cal[cal.db==db];c.errorbar(g.predicted*100,g.point*100,yerr=[(g.point-g.lo)*100,(g.hi-g.point)*100],fmt=sym[j]+style,color=col,capsize=2.5,ms=4,lw=1,label=name)
        t=np.linspace(.05,.20,31);nb=[((y*(s>=q)).sum()-(1-y)[s>=q].sum()*q/(1-q))/len(y) for q in t]
        d.plot(t*100,np.array(nb)*100,color=col,ls=style,lw=1.35,label=name);d.plot(t*100,100*(y.mean()-(1-y.mean())*t/(1-t)),color=col,lw=.8,ls=':')
    a.plot([0,1],[0,1],ls=':',c=gray,lw=.85);c.plot([0,34],[0,34],ls=':',c=gray,lw=.85);d.axhline(0,color=gray,lw=.75)
    for ax,x,y in [(a,'False-positive rate','Sensitivity'),(b,'Recall','Precision'),(c,'Mean predicted mortality (%)','Observed mortality (%)'),(d,'Review threshold (%)','Net benefit per 100 transfers')]:
        ax.set(xlabel=x,ylabel=y);ax.grid(axis='y',color=rule,lw=.4,alpha=.65)
    for ax in [a,b]:ax.set(xlim=(0,1),ylim=(0,1.02))
    for x,m,met in [(.088,'AUROC','auc'),(.594,'AP','ap')]:
        txt(f,x,.561,f'{m}     MIMIC-IV  {perf.loc["mimiciv","M15",met].point:.3f}     eICU  {perf.loc["eicu","M15",met].point:.3f}',7.8)
    c.set(xlim=(0,34),ylim=(0,34));d.set_xticks([5,10,15,20])
    f.legend([Line2D([],[],color=teal),Line2D([],[],color=orange,ls='--'),Line2D([],[],color=gray,ls=':')],['MIMIC-IV (out of fold)','eICU (external)','Dotted decision curves: review all'],ncol=3,loc='upper center',fontsize=8.1)
    strip(f,.126,'Observed deaths / transfers across fifths of predicted risk (lowest to highest)',.033)
    for j,db in enumerate(dbs):
        Y=.090-j*.040;txt(f,.032,Y,dbnames[j],8,True,color=co[j])
        for i,r in enumerate(cal[cal.db==db].itertuples()):txt(f,.192+i*.157,Y,f'{r.events} / {r.n}',8,ha='center')
    save(f,'Figure4')
def capacity():
    f=fig(6.1);q=wl[wl.kind=='capacity'];ax=panel(f,.095,.57,.362,.285,'A   Deaths identified');bx=panel(f,.596,.57,.362,.285,'B   Yield of review')
    for k,lab in modelnames.items():
        g=q[q.model==k]
        for a,metric in [(ax,'sensitivity'),(bx,'ppv')]:a.plot(g.value*100,g[metric]*100,marker={'B6':'^','M15':'o','C':'s'}[k],color=mc[k],ls=ls[k],label=lab,lw=1.4,ms=4.5)
    for a,y in [(ax,'Sensitivity (%)'),(bx,'Positive predictive value (%)')]:
        a.set(xlabel='Transfers reviewed (%)',ylabel=y,xticks=[10,20,30],xlim=(8,32));a.grid(axis='y',color=rule,lw=.45)
    f.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.992),ncol=3,fontsize=8)
    strip(f,.445,'C    Deaths identified at equal workload in eICU')
    cross=pd.read_csv(N/'capacity_overlap.csv');diff=pd.read_csv(N/'capacity_paired.csv')
    xs=[.027,.195,.355,.459,.573,.689,.80]
    for x,s in zip(xs,['Reviewed','Comparator','Both','Full only','Other only','Neither','ΔSensitivity, pp (95% CI)']):txt(f,x,.383,s,7.5,True)
    for i,(cap,k) in enumerate((c,k) for c in [.1,.2,.3] for k in ['B6','C']):
        Y=.333-i*.047;r=cross[(cross.capacity==cap)&(cross.reference==k)].set_index('group');d=diff[(diff.capacity==cap)&(diff.comparison=='M15 minus '+k)&(diff.metric=='sensitivity')].iloc[0]
        vals=[f'{int(cap*100)}%  ({int(3198*cap)})' if k=='B6' else '',modelnames[k]]+[str(r.loc[g,'deaths']) for g in ['both','full_only','other_only','neither']]+[ci(d[['point','lo','hi']]*100,1)]
        for x,s in zip(xs,vals):txt(f,x,Y,s,8,cap==.2)
    txt(f,.025,.025,'Each row partitions all 196 deaths. Sensitivity differences compare the full model with the indicated comparator.',7.5)
    save(f,'Figure5')
if __name__=='__main__':flow();screen();contrasts();validation();capacity()

from importlib import import_module
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
q=import_module('45_simd_legends');R=q.R;q.P=R/'outputs/publication/final_v10';q.A=R/'outputs/audit/final_v10';q.A.mkdir(parents=True,exist_ok=True)
V=R/'outputs/analysis/validation_v2';N=R/'outputs/analysis/optimization_v9'
def main():
    base=pd.read_csv(V/'paired.csv').rename(columns={'comparison':'model'})
    extra=pd.read_csv(N/'missingness_and_compact.csv');data=pd.concat([base,extra]).set_index(['model','db','metric'])
    fig,axes=plt.subplots(1,3,figsize=(9.5,4.15),sharey=True)
    fig.subplots_adjust(left=.235,right=.985,top=.86,bottom=.22,wspace=.20)
    keys=['M15 minus B15','B15 minus B6','C minus B15','B minus A','D minus B','D minus C15']
    labels=['Selection − full ridge','Laboratories − bedside','Compact − full ridge','Availability − bedside','Values given availability','Availability given values']
    for ax,metric,title in zip(axes,['auc','ap','brier'],['A   AUROC','B   Average precision','C   Brier score']):
        for i,(db,color,mark) in enumerate([('mimiciv',q.g.teal,'o'),('eicu',q.g.orange,'s')]):
            rows=data.loc[[(key,db,metric) for key in keys]];x=rows.point.to_numpy()
            ax.errorbar(x,np.arange(6)+(i-.5)*.22,xerr=[x-rows.lo,rows.hi-x],fmt=mark,ms=4,color=color,lw=1.2,capsize=2,label=['MIMIC-IV','eICU'][i])
        ax.axvline(0,color='#888888',ls=':',lw=1);ax.axhline(2.5,color='#ced6d9',lw=.8);ax.set_title(title,loc='left',weight='bold');ax.set_xlabel('Paired difference')
    axes[0].set_yticks(range(6),labels);axes[0].invert_yaxis();fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center')
    q.publish(fig,'Figure3',[list(axes)])
    cap=pd.read_csv(N/'capacity.csv').query("subset=='All'");pooled=pd.read_csv(V/'external_workload.csv').query("kind=='capacity'")
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.8),sharey=True);fig.subplots_adjust(left=.09,right=.98,top=.85,bottom=.25,wspace=.20)
    for ax,source,title,slots in zip(axes,[pooled,cap],['A   Pooled ranking','B   Ranking within hospital'],[[319,639,959],[246,570,883]]):
        for model,key,label,marker,col in [('M15','B15','Full (15)','o',q.g.navy),('C','C','Compact (8)','s',q.g.orange),('B6','B6','Bedside (6)','^','#776486')]:
            sub=source[source.model==(model if ax==axes[0] else key)]
            ax.plot([10,20,30],sub.sensitivity*100,marker=marker,color=col,label=label)
        ax.set_title(title,loc='left',weight='bold');ax.set(xticks=[10,20,30],xticklabels=[f'{x}%\n{n} slots' for x,n in zip([10,20,30],slots)],ylim=(0,85),xlim=(8,32))
    axes[0].set_ylabel('Subsequent deaths identified (%)');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center')
    q.publish(fig,'Figure5',[list(axes)])
if __name__=='__main__':main()

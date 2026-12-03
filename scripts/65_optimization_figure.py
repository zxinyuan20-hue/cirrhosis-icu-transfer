"""Draw eICU calibration and within-hospital capacity from aggregate v9 results."""
from importlib import import_module
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
q=import_module('45_simd_legends')
R=q.R
q.P=R/'outputs/publication/final_v10'
q.A=R/'outputs/audit/optimized_v9'
for directory in [q.P,q.A]:directory.mkdir(exist_ok=True,parents=True)
O=R/'outputs/analysis/optimization_v9'
def main():
    f,axes=plt.subplots(1,2,figsize=(8.4,3.8))
    f.subplots_adjust(left=.09,right=.975,bottom=.27,top=.82,wspace=.36)
    left,right=axes
    for ax,title in zip(axes,['A   Calibration in held-out hospitals','B   Within-hospital review capacity']):
        ax.set_title(title,loc='left',fontsize=10,weight='bold',pad=12)
    cal=pd.read_csv(O/'calibration_plot.csv')
    left.plot([0,32],[0,32],color='#77848c',ls=':',lw=1,label='Perfect calibration')
    for model,label,marker,color in [('Original','Frozen','o',q.g.navy),('Offset','Intercept update','s',q.g.orange),('Joint','Joint update','^',q.g.teal)]:
        sub=cal[cal.model==model]
        left.plot(sub.predicted*100,sub.observed*100,marker=marker,color=color,label=label,lw=1.1,ms=3.8)
    left.set(xlabel='Mean predicted risk (%)',ylabel='Observed mortality (%)',xlim=(0,32),ylim=(0,32),xticks=[0,10,20,30],yticks=[0,10,20,30])
    right.set(xlabel='Nominal hospital quota (%)',ylabel='Deaths identified (%)',xticks=[10,20,30],ylim=(0,85),xlim=(7,33))
    cap=pd.read_csv(O/'capacity.csv').query("subset=='All'")
    for i,(model,label,marker,color) in enumerate([('B15','Full (15)','o',q.g.navy),('C','Compact (8)','s',q.g.orange),('B6','Bedside (6)','^','#776486')]):
        sub=cap[cap.model==model];s=sub.sensitivity.to_numpy()*100
        right.errorbar(100*sub.q+(i-1)*.7,s,yerr=[s-sub.sens_lo*100,sub.sens_hi*100-s],color=color,marker=marker,label=label,lw=1.1,ms=4,capsize=2)
    for ax in axes:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.28),ncol=2,fontsize=7.3,handlelength=1.6,columnspacing=1.15)
    q.publish(f,'FigureS7',[list(axes)])
if __name__=='__main__':main()

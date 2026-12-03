"""Cohort and ascertainment audit. Publish aggregated tables; do not fit a prediction model here."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/internal';O=ROOT/'outputs/eligibility';O.mkdir(parents=True,exist_ok=True)
labmap={'50885':'bili','51237':'inr','50912':'cr','50983':'na','51265':'plt','51301':'wbc','51222':'hb','51006':'bun','50862':'alb',
 'total bilirubin':'bili','pt - inr':'inr','creatinine':'cr','sodium':'na','platelets x 1000':'plt','wbc x 1000':'wbc','hgb':'hb','bun':'bun','albumin':'alb'}
bounds={'bili':(.05,100),'inr':(.5,30),'cr':(.1,35),'na':(90,200),'plt':(1,2000),'wbc':(.05,300),'hb':(1,25),'bun':(1,350),'alb':(.3,7)}
def read(db,part):return pd.read_pickle(D/(db+'_'+part+'.pkl'))
def together(part):
    return pd.concat([read('mimiciv',part),pd.read_pickle(D/'additional'/('mimiciv_'+part+'.pkl'))],ignore_index=True)
flow=[];coverage=[];status=[];bygroup=[];rrt=[]
for db in ['mimiciv','eicu']:
    mimic=db=='mimiciv'
    def get(part):return together(part) if mimic else read(db,part)
    f=get('base').set_index('id')
    assert f.index.is_unique and f.adm.is_unique
    vit=get('chart')
    if mimic:
        f['indexcode']=f.index.isin(read(db,'base').id)
        f['prior']=f.index.isin(get('prior').id);f['rad']=f.index.isin(get('imaging').id)
        f['timed']=f.prior|f.rad
        f['step']=f.unit.str.contains('Intermediate|Stepdown',case=False)
        f['pathok']=(f.wardtime>=f.stop)&(f.dischtime>f.wardtime)&(~f.event|f.deathtime.gt(f.wardtime))
        f['death_hours']=(f.deathtime-f.stop).dt.total_seconds()/3600
        f['duration']=(f.stop-f.start).dt.total_seconds()/60
        lim=vit[vit.itemid.isin([223758,228687,229784])].copy()
        lim=lim[lim.age.eq(lim.groupby('id').age.transform('min'))]
        v=vit[vit.itemid.isin([220045,220052,220181,220210,220277])].copy()
        v['name']=v.itemid.map({220045:'hr',220052:'map',220181:'map',220210:'rr',220277:'spo2'})
        v=v.rename(columns={'num':'v'})
    else:
        f['indexcode']=f.dx;f['timed']=True
        f['step']=f.unit.isin(['Telemetry','Step-Down Unit (SDU)'])
        info=read(db,'index_units').set_index('id');imm=read(db,'immediate')
        follow=read(db,'follow').set_index('id')
        f['pathok']=info.unitvisitnumber.eq(1)&info.unitstaytype.ne('stepdown/other')&~f.index.isin(imm.loc[imm.typ.ne('stepdown/other'),'id'])&~f.index.isin(follow[follow.conflict].index)
        f['death_hours']=((f.dischtime-f.stop)/60).where(f.event)
        f['duration']=f.stop
        lim=read(db,'lim');lim=lim[lim.active.astype(str).str.lower().eq('true')]
        v=vit.melt(id_vars=['id','age'],value_vars=['hr','map','rr','spo2'],var_name='name',value_name='v')
    f['goals']='unknown'
    for idx,g in lim.groupby('id'):
        z=set(g.val)
        if 'comfort measures only' in z:cat='comfort'
        elif 'no augmentation of care' in z:cat='no_escalation'
        elif any(x.startswith(('dn','no ','do not')) for x in z):cat='other_limit'
        elif z&{'full code','full therapy'}:cat='full'
        else:cat='unknown'
        f.loc[idx,'goals']=cat
    f['primary']=f.timed&f.pathok&f.goals.ne('comfort')
    # Keep DNR and lack of a documented code status in the risk set.
    lab=get('lab');lab['name']=lab.name.map(labmap)
    lab['val']=lab.val.astype(float);lab['age']=lab.age.astype(float)
    valid=np.zeros(len(lab),dtype=bool)
    for name,(low,hi) in bounds.items():valid|=(lab.name.eq(name)&lab.val.between(low,hi)).to_numpy()
    lab=lab[valid].copy()
    a=lab[lab.age.eq(lab.groupby(['id','name']).age.transform('min'))]
    a=a.groupby(['id','name'],as_index=False).agg(age=('age','min'),val=('val','median'))
    lv=a.pivot(index='id',columns='name',values='val');la=a.pivot(index='id',columns='name',values='age')
    labs=['bili','inr','cr','na']
    f=f.join(lv)
    f['four']=f[labs].notna().all(axis=1)
    f['clust24']=f.four&(la[labs].max(axis=1)-la[labs].min(axis=1)).le(1440)
    for name,lo,hi in [('hr',20,250),('map',20,200),('rr',3,85),('spo2',50,100)]:
        ok=v.name.eq(name)&v.v.astype(float).between(lo,hi)
        f[name]=f.index.isin(v.loc[ok,'id'])
    f['core']=f[['hr','map','rr','spo2']].all(axis=1)&f[['cr','na','plt','hb']].notna().all(axis=1)
    dial=get('dial')
    if not mimic:dial=dial[dial.val.str.contains(r'renal\|dialysis\|(?:hemodialysis|peritoneal dialysis|c v v h)',regex=True)]
    f['rrt_signal']=False;f['confirmed_rule']=False
    for idx,g in dial.groupby('id'):
        if idx not in la.index or pd.isna(la.at[idx,'cr']):continue
        t=la.at[idx,'cr'];left=t+7*1440
        if mimic:
            g=g[g.available.astype(float).ge(0)&g.a.astype(float).ge(t)&g.b.astype(float).le(left)]
            ihd=g[g.itemid.eq(225441)]
            # Separate non-overlapping sessions, and union only explicit CVVHD intervals, cut at the specimen.
            blocks=[]
            for row in ihd.sort_values('a',ascending=False).itertuples():
                s=max(-left,-float(row.a));e=min(-t,-float(row.b))
                if e<=s:continue
                if blocks and s<=blocks[-1][1]:blocks[-1][1]=max(blocks[-1][1],e)
                else:blocks.append([s,e])
            cont=[]
            for row in g[g.itemid.eq(225803)].sort_values('a',ascending=False).itertuples():
                s=max(-left,-float(row.a));e=min(-t,-float(row.b))
                if e<=s:continue
                if cont and s<=cont[-1][1]:cont[-1][1]=max(cont[-1][1],e)
                else:cont.append([s,e])
            f.loc[idx,'confirmed_rule']=len(blocks)>=2 or sum(e-s for s,e in cont)>=1440
        else:g=g[g.a.between(t,left)]
        f.loc[idx,'rrt_signal']=len(g)>0
    f['week_covered']=(f.duration-la['cr']).ge(7*1440)
    f['dial_independent_or_proven']=f.four&(f.cr.ge(4)|f.confirmed_rule)
    stages={'pilot':f.indexcode,'timed_before_route_exclusions':f.timed,'route_accepted':f.timed&f.pathok,
            'documented_comfort_at_transfer':f.timed&f.pathok&f.goals.eq('comfort'),'primary':f.primary,
            'primary_floor':f.primary&~f.step,'primary_step_or_telemetry':f.primary&f.step,'primary_no_escalation_excluded':f.primary&f.goals.ne('no_escalation'),
            'primary_four':f.primary&f.four,'primary_four_and_core':f.primary&f.four&f.core,'primary_core':f.primary&f.core,'primary_four_24h_span':f.primary&f.clust24}
    if mimic:stages.update({'current_code_no_timed':f.indexcode&~f.timed,'timed_without_current_code':f.timed&~f.indexcode,'prior_coded':f.prior,'rad_only':f.rad&~f.prior})
    else:stages.update({'diagnosis_only':f.dx&~f.hx,'history_only':f.hx&~f.dx,'history_and_diagnosis':f.hx&f.dx})
    for label,mask in stages.items():
        x=f[mask];flow.append(dict(db=db,stage=label,n=len(x),events=x.event.sum(),people=x.person.nunique(),sites=x.site.nunique(),sites_with_events=x[x.event].site.nunique()))
    x=f[f.primary]
    for tag,g in f[f.timed&f.pathok].groupby('goals'):status.append(dict(db=db,goals=tag,n=len(g),deaths=g.event.sum()))
    for label in list(bounds)+['hr','map','rr','spo2']:
        mask=x[label] if label in ['hr','map','rr','spo2'] else x[label].notna()
        coverage.append(dict(db=db,feature=label,n=len(x),observed=mask.sum(),pct=100*mask.mean()))
    for key,mask in [('all',x.primary),('death_within24h',x.death_hours.between(0,24)),('death_within7d',x.death_hours.between(0,168))]:
        g=x[mask];bygroup.append(dict(db=db,item=key,n=len(g),events=g.event.sum()))
    for label,mask in [('four_ready',x.four),('RRT_record_in_7d',x.four&x.rrt_signal),('creatinine_ge4_or_confirmed',x.dial_independent_or_proven),('documented_rule',x.four&x.confirmed_rule),('full_week_in_ICU_without_RRT_record',x.four&x.week_covered&~x.rrt_signal)]:
        g=x[mask];rrt.append(dict(db=db,item=label,n=len(g),events=g.event.sum()))
    assert x.death_hours[x.event].gt(0).all() and x.death_hours[~x.event].isna().all()
    f.to_pickle(D/(db+'_audited.pkl'))
for name,rows in [('flow',flow),('variables',coverage),('goals',status),('followup',bygroup),('dialysis',rrt)]:pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
print(pd.DataFrame(flow).to_string(index=False))

from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/internal';O=ROOT/'outputs/eligibility'
rows=[];mc=[];sub=[]
for db in ['mimiciv','eicu']:
    f=pd.read_pickle(D/(db+'_candidate.pkl'));mimic=db=='mimiciv'
    assert f.index.is_unique and f.adm.is_unique and f.timed.all() and f.pathok.all() and not f.transplant_flag.any() and not f.goals.eq('comfort').any()
    assert f.death_hours[f.event].gt(0).all() and f.death_hours[~f.event].isna().all()
    if mimic:assert f.wardtime.eq(f.stop).all()
    for key in ['bili','inr','cr','na','hb','plt','wbc','bun','alb','hr','map','rr','spo2']:
        mask=f[key] if key in ['hr','map','rr','spo2'] else f[key].notna()
        rows.append(dict(db=db,feature=key,n=len(f),observed=int(mask.sum()),pct=100*mask.mean()))
    groups={'all':f.timed,'recorded_full':f.goals.eq('full'),'unknown_goals':f.goals.eq('unknown'),'four':f.four,'missing_panel':~f.four,'core':f.core,'four_and_core':f.four&f.core,
            'four_within24h_span':f.clust24,'four_with_RRT_evidence':f.four&f.rrt_signal,'creatinine_or_RRT_rule_definite':f.dial_independent_or_proven,
            'all_week_observed_no_RRT_signal':f.week_covered&f.four&~f.rrt_signal,'floor_only':~f.step,'within24h_death':f.death_hours.le(24),'other_limits':f.goals.isin(['other_limit','no_escalation'])}
    if mimic:groups.update({'prior_confirmed':f.prior,'radiology_only':f.rad&~f.prior})
    else:groups.update({'explicit_diagnosis':f.dx,'history_only':~f.dx&f.hx})
    for name,mask in groups.items():
        g=f[mask];mc.append(dict(db=db,subset=name,n=len(g),events=int(g.event.sum()),sites=g.site.nunique(),event_sites=g[g.event].site.nunique()))
    for unit,g in f.groupby('unit'):
        sub.append(dict(db=db,unit=unit,n=len(g),events=int(g.event.sum())))
pd.DataFrame(rows).to_csv(O/'final_variables.csv',index=False)
pd.DataFrame(mc).to_csv(O/'final_groups.csv',index=False)
pd.DataFrame(sub).to_csv(O/'final_units.csv',index=False)
print(pd.DataFrame(mc).to_string(index=False))

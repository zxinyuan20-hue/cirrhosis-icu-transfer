"""Audit all outer folds and write a development-only lock before any external scoring."""
from v2_models import *
def read(file):return json.loads(file.read_text(encoding='utf8'))
def run():
    f,x,y,g=load_dev()
    original=read(O/'input_lock.json')
    assert digest(D/'mimiciv_features_v1.pkl')==original['dataset']
    assert digest(ROOT/'docs/development_protocol.md')==original['protocol']
    scores=[];summaries=[];frequency=[]
    plan=splits(y,g,5,SEED)
    for k in range(1,7):
        info=read(O/f'selection_{k}.json')
        compact=read(O/f'compact_{k}.json')
        short=info['shortlist'];assert len(short)==3 and len(info['screen'])==9
        trials=read(O/f'trials_{k}.json')
        for name in short:
            valid=[t for t in trials if t['width']==15 and t['family']==name]
            assert len(valid)==12
            if name=='LightGBM':
                assert all(t['params']==DEFAULT[name] or t['params']['min_child_samples'] in [20,40,60] for t in valid)
        near=[z for z in info['optimized'].values() if z['auc']>=max(h['auc'] for h in info['optimized'].values())-.01]
        chosen=next(n for n in DEFAULT if any(a['family']==n and a['brier']<=min(z['brier'] for z in near)+.002 for a in near))
        assert chosen==info['winner']
        ct=pd.read_csv(O/f'compact_inner_{k}.csv')
        assert len(ct)==4*5*12
        summaries.append(dict(fold=k if k<=5 else 'full',shortlist=' / '.join(short),winner=chosen,compact_size=len(compact['features'])))
        for feature in F:frequency.append(dict(fold=k,feature=feature,retained=feature in compact['features']))
        if k==6:break
        a,b=plan[k-1]
        p=pd.read_pickle(I/f'outer_{k}.pkl').join(pd.read_pickle(I/f'compact_{k}.pkl'),validate='one_to_one')
        assert p.index.equals(f.index[b]) and len(p.columns)==13 and np.isfinite(p).all().all()
        if chosen=='Ridge':np.testing.assert_array_equal(p.M15,p.B15)
        p['fold']=k;scores.append(p)
    pooled=pd.concat(scores).reindex(f.index)
    assert pooled.index.is_unique and not pooled.isna().any().any() and pooled.fold.groupby(f.person).nunique().eq(1).all()
    pooled.to_pickle(I/'development_scores.pkl')
    pd.DataFrame(summaries).to_csv(O/'fold_winners.csv',index=False)
    pd.DataFrame(frequency).to_csv(O/'feature_retention.csv',index=False)
    pd.DataFrame([dict(model=n,**metrics(y,pooled[n])) for n in pooled if n!='fold']).to_csv(O/'development_point_estimates.csv',index=False)
    manifest={}
    for n in ['B6','B15','M15','C']:
        file=I/('compact_full.joblib' if n=='C' else n+'_full.joblib')
        rec=compact if n=='C' else info['specs'][n]
        manifest[n]={'family':rec['family'],'params':rec['params'],'features':compact['features'] if n=='C' else F[:rec['width']],
                     'model_file':file.name,'sha256':digest(file),'threshold':float(pooled[n].quantile(.8))}
    save(O/'development_lock.json',{'input_lock_hash':digest(O/'input_lock.json'),'oof_hash':digest(I/'development_scores.pkl'),
        'development_stays':len(y),'development_events':int(y.sum()),'models':manifest,
        'code_hashes':{p.name:digest(p) for p in (ROOT/'scripts').glob('*v2*.py') if p.name.startswith(('20','21','22','23','v2_models'))}})
    print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__':run()

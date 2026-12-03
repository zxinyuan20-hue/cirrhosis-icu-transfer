"""Nine-family inner screening, three-family optimization, full outer selection and development refit."""
from v2_models import *
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
import optuna
from optuna.trial import TrialState
import warnings
from sklearn.exceptions import ConvergenceWarning
def suggest(t,name):
    f=t.suggest_float
    cat=t.suggest_categorical
    if name=='ElasticNet':return dict(C=f('C',.01,10,log=True),l1_ratio=f('l1_ratio',.1,.9))
    if name=='GAM':return dict(C=f('C',.01,1,log=True),knots=cat('knots',[3,4]))
    if name in ['RF','ExtraTrees']:return dict(max_depth=t.suggest_int('max_depth',3,6),min_samples_leaf=cat('min_samples_leaf',[10,20,40]),max_features=cat('max_features',[.5,.7,1.]))
    if name=='XGBoost':return dict(max_depth=t.suggest_int('max_depth',2,3),learning_rate=f('learning_rate',.02,.08),min_child_weight=cat('min_child_weight',[5,10,20]),reg_lambda=f('reg_lambda',2,10))
    if name=='LightGBM':return dict(num_leaves=cat('num_leaves',[4,7,12]),min_child_samples=cat('min_child_samples',[20,40,60]),learning_rate=f('learning_rate',.02,.08))
    if name=='CatBoost':return dict(depth=t.suggest_int('depth',2,4),learning_rate=f('learning_rate',.02,.08),l2_leaf_reg=f('l2_leaf_reg',2,10))
    return dict(C=f('C',.1,10,log=True),gamma=f('gamma',.01,1,log=True))
def run_fold(k):
    f,x,y,g=load_dev()
    if k<6:a,b=splits(y,g,5,SEED)[k-1]
    else:a=np.arange(len(y));b=np.array([],int)
    z=x[a];v=y[a];groups=g[a]
    inner=splits(v,groups,4,SEED+k)
    cache={};rows=[]
    def assess(name,p,width=15):
        key=(name,json.dumps(p,sort_keys=True),width)
        if key in cache:return cache[key]
        oof=np.full(len(a),np.nan)
        for j,(c,d) in enumerate(inner):
            model=fit(name,p,z[c,:width],v[c],groups[c],SEED+k*100+j)
            oof[d]=predict(model,z[d,:width])
        assert np.isfinite(oof).all()
        rec={'family':name,'width':width,'params':p,**metrics(v,oof)}
        cache[key]=rec;rows.append(rec)
        return rec
    screen=[assess(name,p) for name,p in DEFAULT.items()]
    family_order=list(DEFAULT)
    def best_key(rec):return (-rec['auc'],rec['brier'],family_order.index(rec['family']))
    ranked=sorted([rec for rec in screen if rec['family']!='Ridge'],key=best_key)
    short=['Ridge']+[rec['family'] for rec in ranked[:2]]
    best={}
    for name in short:
        if name=='Ridge':
            opts=[assess(name,{'C':float(c)}) for c in CS]
        else:
            opts=[assess(name,DEFAULT[name])]
            seen={tuple(sorted(DEFAULT[name].items()))}
            study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED+k*20+family_order.index(name),n_startup_trials=4))
            while len(opts)<12:
                trial=study.ask();p=suggest(trial,name)
                key=tuple(sorted(p.items()))
                if key in seen:
                    study.tell(trial,state=TrialState.PRUNED);continue
                seen.add(key)
                result=assess(name,p)
                study.tell(trial,result['auc']);opts.append(result)
        best[name]=min(opts,key=best_key)
    near=[n for n in short if best[n]['auc']>=max(best[x]['auc'] for x in short)-.01]
    low=min(best[n]['brier'] for n in near)
    winner=next(n for n in DEFAULT if n in near and best[n]['brier']<=low+.002)
    b6=min([assess('Ridge',{'C':float(c)},6) for c in CS],key=best_key)
    specs={'B6':b6,'B15':best['Ridge'],'M15':best[winner]}
    predictions={}
    def fitted(rec):
        return fit(rec['family'],rec['params'],z[:,:rec['width']],v,groups,SEED+k)
    if len(b):
        for rec in screen:
            predictions['screen_'+rec['family']]=predict(fitted(rec),x[b])
    for label,rec in specs.items():
        model=fitted(rec)
        if len(b):predictions[label]=predict(model,x[b,:rec['width']])
        else:joblib.dump(model,I/(label+'_full.joblib'))
    if len(b):pd.DataFrame(predictions,index=f.index[b]).to_pickle(I/f'outer_{k}.pkl')
    save(O/f'trials_{k}.json',rows)
    save(O/f'selection_{k}.json',{'fold':k,'shortlist':short,'winner':winner,'specs':specs,'screen':screen,'optimized':best})
    print('Complete fold',k,'shortlist',short,'selected',winner,flush=True)
def worker(k):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
    warnings.filterwarnings('error',category=ConvergenceWarning)
    with threadpool_limits(1):run_fold(k)
if __name__=='__main__':
    lock=json.loads((O/'input_lock.json').read_text(encoding='utf8'))
    assert digest(D/'mimiciv_features_v1.pkl')==lock['dataset'] and digest(I/'folds.pkl')==lock['folds']
    assert pd.read_csv(O/'smoke_test.csv').status.eq('passed').sum()==9
    Parallel(n_jobs=5)(delayed(worker)(k) for k in range(1,7))

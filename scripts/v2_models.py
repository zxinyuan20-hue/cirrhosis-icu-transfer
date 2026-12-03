"""Development-only model definitions and patient-grouped probability calibration."""
from pathlib import Path
import os
for thread_var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[thread_var]='1'
import hashlib,json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/internal'
I=D/'v2_development'
O=ROOT/'outputs/analysis/development_v2'
for folder in (I,O):folder.mkdir(parents=True,exist_ok=True)
F=['patient_age','icu_hours','hr','map','rr','spo2','alb','log_bili','log_inr','log_cr','na','log_bun','log_plt','log_wbc','hb']
SEED=20261202
CS=[.01,.02,.04,.08,.16,.32,.64,1,1.25,2.5,5,10]
DEFAULT={'Ridge':{'C':1.},'ElasticNet':{'C':.3,'l1_ratio':.5},'GAM':{'knots':3,'C':.1},
         'RF':{'max_depth':4,'min_samples_leaf':20,'max_features':.7},'ExtraTrees':{'max_depth':4,'min_samples_leaf':20,'max_features':.7},
         'XGBoost':{'max_depth':2,'learning_rate':.04,'min_child_weight':10,'reg_lambda':5.},
         'LightGBM':{'num_leaves':7,'min_child_samples':30,'learning_rate':.04},
         'CatBoost':{'depth':3,'learning_rate':.04,'l2_leaf_reg':5.},'SVM':{'C':1.,'gamma':'scale'}}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');temp.replace(path)
def splits(y,g,n,seed):
    output=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(g,y,g))
    assert np.array_equal(np.sort(np.concatenate([b for a,b in output])),np.arange(len(y)))
    for a,b in output:
        assert not np.intersect1d(g[a],g[b]).size and np.unique(y[a]).size==np.unique(y[b]).size==2
    return output
class AdditiveBasis(BaseEstimator,TransformerMixin):
    def __init__(self,knots=3):self.knots=knots
    def fit(self,x,y=None):
        self.blocks_=[]
        for j in range(x.shape[1]):
            col=x[:,[j]]
            knots=np.quantile(col,np.linspace(0,1,self.knots))
            basis=None
            if len(np.unique(knots))==self.knots:
                basis=SplineTransformer(knots=knots[:,None],degree=3,include_bias=False,extrapolation='linear').fit(col)
            self.blocks_.append(basis)
        return self
    def transform(self,x):
        return np.column_stack([t.transform(x[:,[j]]) if t is not None else x[:,j] for j,t in enumerate(self.blocks_)])
def pipeline(name,params,seed,iterative=False):
    imp=SimpleImputer(strategy='median')
    if iterative:
        from sklearn.experimental import enable_iterative_imputer
        from sklearn.impute import IterativeImputer
        imp=IterativeImputer(max_iter=10,random_state=seed)
    steps=[imp]
    if name in ['Ridge','ElasticNet','GAM','SVM']:steps.append(StandardScaler())
    if name=='GAM':steps.append(AdditiveBasis(params['knots']))
    if name in ['Ridge','GAM']:model=LogisticRegression(C=params['C'],max_iter=2500)
    elif name=='ElasticNet':model=LogisticRegression(**params,penalty='elasticnet',solver='saga',max_iter=6000,random_state=seed)
    elif name in ['RF','ExtraTrees']:
        cls=RandomForestClassifier if name=='RF' else ExtraTreesClassifier
        model=cls(**params,n_estimators=400,random_state=seed,n_jobs=1)
    elif name=='XGBoost':model=XGBClassifier(**params,n_estimators=200,random_state=seed,n_jobs=1,eval_metric='logloss')
    elif name=='LightGBM':model=LGBMClassifier(**params,n_estimators=200,random_state=seed,n_jobs=1,verbosity=-1,force_col_wise=True)
    elif name=='CatBoost':model=CatBoostClassifier(**params,iterations=200,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
    else:model=SVC(**params)
    return make_pipeline(*steps,model)
class CalibratedSVM:
    def __init__(self,base,cal):self.base=base;self.cal=cal
    def predict_proba(self,x):return self.cal.predict_proba(self.base.decision_function(x).reshape(-1,1))
def fit(name,p,x,y,g,seed,iterative=False):
    estimator=pipeline(name,p,seed,iterative)
    if name=='SVM':
        margin=np.empty(len(y))
        for a,b in splits(y,g,3,seed):
            part=pipeline(name,p,seed,iterative).fit(x[a],y[a])
            margin[b]=part.decision_function(x[b])
        cal=LogisticRegression(C=1e6,max_iter=2000).fit(margin[:,None],y)
        return CalibratedSVM(estimator.fit(x,y),cal)
    return estimator.fit(x,y)
def predict(model,x):
    p=model.predict_proba(x)[:,1].astype(float)
    assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    return p
def metrics(y,p):
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)))
def load_dev():
    f=pd.read_pickle(D/'mimiciv_features_v1.pkl')
    assert f.index.is_unique and f.adm.is_unique and len(f)==2269 and f.event.sum()==206
    return f,f[F].to_numpy(float),f.event.to_numpy(int),f.person.to_numpy()

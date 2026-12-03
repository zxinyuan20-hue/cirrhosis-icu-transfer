"""Calibration and historical MELD-Na implementations used in the published comparisons."""
import numpy as np
import statsmodels.api as sm
from scipy.special import expit,logit
from scipy.optimize import brentq

def cal(y,p):
    z=logit(np.clip(p,1e-8,1-1e-8))
    slope=sm.GLM(y,sm.add_constant(z),family=sm.families.Binomial()).fit().params[1]
    shift=brentq(lambda a:expit(z+a).mean()-y.mean(),-25,25)
    return shift,slope

def meld(f,flag):
    cr=f.cr.clip(1,4).mask(flag,4)
    mi=(np.floor((.957*np.log(cr)+.378*np.log(f.bili.clip(lower=1))+1.120*np.log(f.inr.clip(lower=1))+.643)*10+.5)).clip(6,40)
    d=137-f.na.clip(125,137)
    return np.floor(mi.where(mi<=11,mi+(1.32-.033*mi)*d)+.5).clip(6,40)

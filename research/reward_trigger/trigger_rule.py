"""Event rule extracted from the completed pilot; full trainer is in the research bundle."""
import numpy as np
from scipy.optimize import linear_sum_assignment

K = 8

def exact(C):
    best=np.inf;a0=None
    for th in np.unique(C):
        if not np.isfinite(th) or np.any(C.min(1)>th):continue
        try:r,a=linear_sum_assignment(np.where(C<=th,C,np.inf))
        except ValueError:continue
        c=C[r,a];v=c.mean()+c.max()
        if v<best:best=v;a0=a.copy()
    return a0

def obj(C,a):
    e=C[np.arange(K),a];return float(e.mean()+e.max())

def trigger_decision(a,C,prior,elapsed):
    if a is None:return True,'initial',None,None
    now=obj(C,a);alt=obj(C,exact(C));improve=(prior-now)/max(prior,1e-12);regret=(now-alt)/max(now,1e-12)
    if elapsed>=4:return True,'refresh',improve,regret
    if improve<.10:return True,'stall',improve,regret
    if regret>=.20:return True,'alternative',improve,regret
    return False,'progress',improve,regret

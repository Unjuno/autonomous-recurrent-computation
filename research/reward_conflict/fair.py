"""Exact local maximin reward allocation on the simplex (up to LP tolerances)."""
import numpy as np
from scipy.optimize import linprog

def allocate(G, errors, v, step, floor=0.001):
    G = np.asarray(G, dtype=np.float64).reshape(len(errors), -1)
    errors = np.asarray(errors, dtype=np.float64)
    d = np.ones(G.shape[1]) if step == 0 else 1/(np.sqrt(np.asarray(v,dtype=np.float64).ravel()/(1-.999**step))+1e-8)
    d /= d.max()
    A = ((G*d)@G.T)/np.maximum(errors, floor)[:,None]
    scale = np.max(np.abs(A)); K=len(errors)
    fallback = np.ones(K); fallback[np.argmax(errors)] += K; fallback /= fallback.sum()
    if scale <= 1e-30:
        return fallback, 0., True
    C = A/scale
    sol=linprog(np.r_[np.zeros(K),-1.], A_ub=np.c_[-C,np.ones(K)], b_ub=np.zeros(K), A_eq=np.r_[np.ones(K),0.][None], b_eq=[1.], bounds=[(0,1)]*K+[(None,None)], method='highs')
    if not sol.success: raise RuntimeError(sol.message)
    w=np.maximum(sol.x[:K],0);w/=w.sum()
    z=float(np.min(C@w))
    if z <= 1e-8: return fallback,z,True
    return w,z,False

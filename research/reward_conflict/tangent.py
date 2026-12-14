"""Shared-parameter local quadratic surrogate for selecting one time per teacher."""
import numpy as np
from scipy.linalg import solve

def select(pred,jac,y,iv,full,progress,escape=False):
    B,H=pred.shape;K=len(iv);P=jac.shape[-1]
    e=pred[:,None,:]-y[:,:,None]
    C=np.mean(e**2,axis=0)*iv[:,None]
    Ht=np.einsum('btp,btq->tpq',jac,jac,optimize=True)/B
    g=np.einsum('bkt,btp->ktp',e,jac,optimize=True)/B*iv[:,None,None]
    HH=Ht[None,:,:,:]*iv[:,None,None,None]
    lam=max(1e-12,1e-4*float(np.trace(HH,axis1=-2,axis2=-1).max()))
    rows=np.arange(K)[None,:];M=HH[rows,full];G=g[rows,full];C0=C[rows,full]
    if progress<1:
        A=M.mean(1)+lam*np.eye(P)[None];b=G.mean(1)
        delta=np.linalg.solve(A,-b[...,None])[...,0]
        est=C0+2*np.einsum('akp,ap->ak',G,delta)+np.einsum('ap,akpq,aq->ak',delta,M,delta)
        est=np.maximum(est,0.)
        predscore=est.mean(1)+est.max(1)+lam*np.sum(delta**2,axis=1)
        score=(1-progress)*predscore+progress*(C0.mean(1)+C0.max(1))
    else:score=C0.mean(1)+C0.max(1)
    chosen=int(np.argmin(score));escaped=False
    if escape:
        zero=(np.linalg.norm(G[chosen],axis=1)<=1e-12)&(C0[chosen]>.001)
        if zero.any():
            k=int(np.argmax(np.where(zero,C0[chosen],-1)))
            mask=np.linalg.norm(G[:,k],axis=1)>1e-12
            if mask.any():chosen=int(np.argmin(np.where(mask,score,np.inf)));escaped=True
    return full[chosen].copy(),escaped,lam

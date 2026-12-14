"""Finite-time solution of a frozen-preconditioned quadratic mean loss."""
import numpy as np

def select(pred,jac,y,iv,full,progress,v=None,step=0):
    B,H=pred.shape;K=len(iv);P=jac.shape[-1]
    e=pred[:,None,:]-y[:,:,None];C=np.mean(e**2,axis=0)*iv[:,None]
    d=np.ones(P)
    if v is not None and step>0:
        d=1/(np.sqrt(v/(1-.999**step))+1e-8);d/=d.max()
    z=jac*np.sqrt(d)[None,None,:]
    ht=np.einsum('btp,btq->tpq',z,z,optimize=True)/B
    g=np.einsum('bkt,btp->ktp',e,z,optimize=True)/B*iv[:,None,None]
    hh=ht[None]*iv[:,None,None,None];rows=np.arange(K)[None,:]
    M=hh[rows,full];G=g[rows,full];C0=C[rows,full]
    lam=max(1e-12,1e-4*float(np.trace(hh,axis1=-2,axis2=-1).max()))
    A=M.mean(1);b=G.mean(1)
    evals,V=np.linalg.eigh(A);ev=np.maximum(evals,0.)
    f=np.divide(-np.expm1(-ev/lam),ev,out=np.full_like(ev,1/lam),where=ev>0)
    coord=np.einsum('api,ap->ai',V,b)
    delta=-np.einsum('api,ai->ap',V,f*coord)
    est=np.maximum(0.,C0+2*np.einsum('akp,ap->ak',G,delta)+np.einsum('ap,akpq,aq->ak',delta,M,delta))
    value=est.mean(1)+est.max(1)
    score=(1-progress)*value+progress*(C0.mean(1)+C0.max(1))
    return full[int(np.argmin(score))].copy()

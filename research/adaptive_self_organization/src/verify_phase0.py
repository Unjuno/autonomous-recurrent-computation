"""Independent numerical gate: SciPy's de Boor basis, scalar phi, finite differences.

No task training, hidden targets, or performance-based hyperparameter selection.
All scalars are dimensionless; FP64, CPU, one BLAS thread.
"""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import csv,json,math,hashlib,sys,time
from pathlib import Path
import numpy as np
import scipy
from scipy.interpolate import BSpline
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent.parent
REPO=ROOT.parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO))
from src.model import basis,forward,loss_grad,phi0
from arc.core import rollout as original_forward,loss_grad as original_gradient

CENTERS=np.linspace(-2,2,9)
INDICES=[0,1,2,3,5,6,7,8]
SPLINES=[BSpline.basis_element(c+np.array([-1.,-.5,0.,.5,1.]),extrapolate=False) for c in CENTERS]
DERIVATIVES=[s.derivative() for s in SPLINES]

def independent_basis(z,derivative=False):
    z=np.asarray(z,dtype=np.float64)
    raw=np.zeros(z.shape+(9,))
    objects=DERIVATIVES if derivative else SPLINES
    for j,(center,s) in enumerate(zip(CENTERS,objects)):
        inside=(z>=center-1)&(z<=center+1)
        raw[...,j][inside]=s(z[inside])
    origin=np.array([float(s(0)) if c-1<=0<=c+1 else 0. for c,s in zip(CENTERS,SPLINES)])
    return raw[...,INDICES]-raw[...,4,None]*(origin[INDICES]/origin[4])

def scalar_phi(z):
    if z<-.5:return -1+0.625/(1+0.8*(-.5-z))
    if z>.5:return 1-0.375/(1+4*(z-.5))
    return z+z*z/2

def reference_forward(x,w,c,steps,kind,scalar_sum=False):
    h=np.array(x,dtype=np.float64,copy=True); result=[]
    for _ in range(steps):
        if scalar_sum:
            z=np.array([[math.fsum(float(w[i,j])*float(row[j]) for j in range(w.shape[1])) for i in range(w.shape[0])] for row in h])
        else:z=h@w.T
        h=np.array([scalar_phi(float(v)) for v in z.ravel()]).reshape(z.shape)
        if kind not in ('A0','A4'):
            b=independent_basis(z)
            h+=np.einsum('bnk,nk->bn',b,np.broadcast_to(c,(w.shape[0],8)))
        result.append((h[:,12]-h[:,13])/math.sqrt(2))
    return np.column_stack(result)

def reference_loss(x,y,w,c,steps,times,iv,kind):
    use=np.flatnonzero(np.array(times)>=0)
    p=reference_forward(x,w,c,steps,kind)[:,np.array(times)[use]]
    return float(np.mean((p-y[:,use])**2*np.array(iv)[use]))

def run():
    threadpool_limits(1)
    out=ROOT/'experiments/phase_00_validation';out.mkdir(parents=True,exist_ok=True)
    rows=[];start=time.perf_counter()
    def check(name,value,tolerance,details=''):
        ok=bool(np.isfinite(value) and value<=tolerance)
        rows.append(dict(check=name,value=float(value),tolerance=float(tolerance),status='PASS' if ok else 'FAIL',details=details))
    grid=np.unique(np.r_[np.linspace(-4,4,1601),np.arange(-3,3.01,.5),0.])
    b,db=basis(grid)
    check('basis_vs_independent_deboor',np.max(np.abs(b-independent_basis(grid))),5e-13)
    check('basis_derivative_vs_deboor',np.max(np.abs(db-independent_basis(grid,True))),5e-13)
    check('basis_origin',np.max(np.abs(basis(np.array([0.]))[0])),0)
    check('basis_compact_support',np.max(np.abs(basis(np.array([-1e100,-3.,3.,1e100]))[0])),0)
    check('basis_derivative_compact_support',np.max(np.abs(basis(np.array([-1e100,-3.,3.,1e100]))[1])),0)
    rank=np.linalg.matrix_rank(independent_basis(np.linspace(-3,3,1201)))
    check('basis_eight_independent',abs(rank-8),0)
    # At non-C2 phi0 joins a centered first-derivative difference is O(epsilon).
    xjoin=np.array([-.5,.5]); eps=1e-7
    fd=np.array([(scalar_phi(x+eps)-scalar_phi(x-eps))/(2*eps) for x in xjoin])
    check('phi0_join_first_derivative',np.max(np.abs(phi0(xjoin)[1]-fd)),1e-6)
    rng=np.random.default_rng(202612150077)
    w=np.linalg.qr(rng.normal(size=(14,14)))[0]*.9
    x=rng.uniform(-.4,.4,(5,14)); y=rng.normal(0,.2,(5,3));times=np.array([1,3,5]);iv=np.array([2.,3.,5.])
    y0=original_forward(x,w,6); l0,g0=original_gradient(x,y,w,6,times,iv)
    for kind in ('A0','A1','A2','A3','A4'):
        nr=0 if kind in ('A0','A4') else (1 if kind=='A1' else 14)
        c=np.zeros((nr,8));p=forward(x,w,c,6,kind);loss,gw,gc=loss_grad(x,y,w,c,6,times,iv,kind)
        check(kind+'_zero_forward_original',np.max(np.abs(p-y0)),0)
        check(kind+'_zero_loss_original',abs(loss-l0),0)
        check(kind+'_zero_wgradient_original',np.max(np.abs(gw-g0)),0)
    saved={}
    for kind in ('A1','A2','A3'):
        c=rng.normal(0,.08,(1 if kind=='A1' else 14,8))
        p=forward(x,w,c,6,kind)
        check(kind+'_forward_independent',np.max(np.abs(p-reference_forward(x,w,c,6,kind))),2e-13)
        check(kind+'_forward_scalar_fsum',np.max(np.abs(p-reference_forward(x,w,c,6,kind,True))),2e-13)
        ll,gw,gc=loss_grad(x,y,w,c,6,times,iv,kind)
        check(kind+'_loss_independent',abs(ll-reference_loss(x,y,w,c,6,times,iv,kind)),2e-13)
        if kind!='A3':
            for name,par,g in [('W',w,gw),('c',c,gc)]:
                # All 196 W and all 8/112 c entries, not just chosen directions.
                errors=[];epsilon=2e-6
                for idx in np.ndindex(par.shape):
                    plus=par.copy();minus=par.copy();plus[idx]+=epsilon;minus[idx]-=epsilon
                    wp,wm=(plus,minus) if name=='W' else (w,w)
                    cp,cm=(plus,minus) if name=='c' else (c,c)
                    fd=(reference_loss(x,y,wp,cp,6,times,iv,kind)-reference_loss(x,y,wm,cm,6,times,iv,kind))/(2*epsilon)
                    errors.append(abs(fd-g[idx])/max(1.,abs(fd),abs(g[idx])))
                check(kind+'_'+name+'_complete_finite_difference',max(errors),1e-7,str(len(errors))+' entries')
        permutation=np.arange(14);free=np.array([2,3,4,5,6,7,8,9,10,11]);permutation[free]=rng.permutation(free)
        cp=c if kind=='A1' else c[permutation]
        pp=forward(x[:,permutation],w[np.ix_(permutation,permutation)],cp,6,kind)
        check(kind+'_permutation_equivariance',np.max(np.abs(p-pp)),2e-13,'ports0,1,12,13 fixed')
        zero=forward(np.zeros((4,14)),w,c,6,kind)
        check(kind+'_zero_origin',np.max(np.abs(zero)),0)
        a,ga,gca=loss_grad(x,y,w,c,6,times,iv,kind,compute_grad_c=False)
        check(kind+'_skip_c_keeps_w_gradient',max(abs(a-ll),float(np.max(np.abs(ga-gw)))),0)
        check(kind+'_skip_c_zero_gradient',np.max(np.abs(gca)),0)
        saved[kind+'_c']=c
    # Demonstrate the local pure-square counterexample independently, never train it.
    c=np.array([[0.,0.,1.,.5,-.5,-1.,0.,0.]])
    zz=np.linspace(-.49,.49,2001)
    zzphi=np.array([scalar_phi(z) for z in zz])+independent_basis(zz)@c[0]
    check('analytic_adaptive_phi_is_half_square',np.max(np.abs(zzphi-.5*zz**2)),5e-14)
    ww=rng.normal(.05,.01,(14,14));ww[12,0]=math.sqrt(3);ww[13,0]=1.
    xx=np.zeros((513,14));xx[:,0]=np.linspace(-.28,.28,513)
    check('analytic_one_step_square_readout',np.max(np.abs(forward(xx,ww,c,1,'A1')[:,0]-xx[:,0]**2/math.sqrt(2))),5e-14)
    saved.update(w=w,x=x,y=y,times=times,invvar=iv)
    np.savez_compressed(out/'verification_inputs.npz',**saved)
    with (out/'verification.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    result={'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL','checks':len(rows),'failed':[r for r in rows if r['status']=='FAIL'],'seconds':time.perf_counter()-start,'numpy':np.__version__,'scipy':scipy.__version__,'precision':'FP64','blas_threads':1,'source_sha256':hashlib.sha256((ROOT/'src/model.py').read_bytes()).hexdigest(),'verifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'core_sha256':hashlib.sha256((REPO/'arc/core.py').read_bytes()).hexdigest(),'independent_reference':'SciPy de Boor individual basis_element with compact support mask; scalar phi; complete finite differences','task_training_performed':False}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__':raise SystemExit(run())

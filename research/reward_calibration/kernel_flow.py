"""Matrix-free residual-space finite-time flow; no parameter or architecture update."""
import numpy as np

def krylov_residual(e,matvec,horizon,max_rank):
    """Approximate exp(-horizon*K)e for symmetric positive semidefinite K."""
    e=np.asarray(e,dtype=np.float64).ravel();norm=float(np.linalg.norm(e))
    if norm==0:return e.copy(),0
    q=e/norm;basis=[];products=[]
    for _ in range(min(max_rank,len(e))):
        basis.append(q);p=np.asarray(matvec(q),dtype=np.float64).ravel();products.append(p)
        Q=np.stack(basis,axis=1);v=p.copy()
        for _ in range(2):v-=Q@(Q.T@v)
        nv=float(np.linalg.norm(v))
        if nv<=1e-12*max(1e-30,float(np.linalg.norm(p))):break
        q=v/nv
    Q=np.stack(basis,axis=1);KQ=np.stack(products,axis=1);M=Q.T@KQ;M=(M+M.T)*.5
    l,V=np.linalg.eigh(M);l=np.maximum(l,0.)
    res=Q@(V@(np.exp(-horizon*l)*(V.T@(Q.T@e))))
    return res,len(basis)

class DenseJacobianOperator:
    """JVP/VJP from a cached trajectory, with fixed readout."""
    def __init__(self,w,hs,ds,times,iv,preconditioner=None):
        self.w=np.asarray(w);self.hs=hs;self.ds=ds;self.times=np.asarray(times,int);self.iv=np.asarray(iv,float)
        self.B=len(hs[0]);self.K=len(times);self.H=len(ds);self.scale=np.sqrt(self.iv/(self.B*self.K))
        self.root=np.ones_like(w) if preconditioner is None else np.sqrt(preconditioner)
    def jvp(self,u,all_times=False):
        u=np.asarray(u).reshape(self.w.shape)*self.root;dh=np.zeros_like(self.hs[0]);out=[]
        for h,d in zip(self.hs,self.ds):
            dh=d*(dh@self.w.T+h@u.T);out.append((dh[:,12]-dh[:,13])/np.sqrt(2.))
        z=np.stack(out,axis=1)
        return z if all_times else (z[:,self.times]*self.scale).ravel()
    def vjp(self,v):
        e=np.asarray(v).reshape(self.B,self.K)*self.scale
        g=np.zeros_like(self.w);adj=np.zeros_like(self.hs[0]);direct=np.zeros((self.B,self.H));direct[:,self.times]=e/np.sqrt(2.)
        for t in range(self.H-1,-1,-1):
            adj[:,12]+=direct[:,t];adj[:,13]-=direct[:,t];dz=adj*self.ds[t];g+=dz.T@self.hs[t];adj=dz@self.w
        return (self.root*g).ravel()
    def kernel(self,v):return self.jvp(self.vjp(v))
    def residual(self,pred,y):return ((pred[:,self.times]-y)*self.scale).ravel()

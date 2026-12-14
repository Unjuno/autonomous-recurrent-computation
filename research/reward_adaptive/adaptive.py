"""Adaptive exponential action and score bounds for a frozen PSD kernel.
The bounds are mathematical exact-arithmetic bounds evaluated in FP64,
not machine-verified interval enclosures or bounds on nonlinear learning.
"""
import numpy as np


def integrated_exp(lam, time):
    lam=np.asarray(lam, dtype=np.float64)
    return np.divide(-np.expm1(-time*lam),lam,out=np.full_like(lam,time),where=lam!=0)

class Krylov:
    def __init__(self,e,matvec):
        self.e=np.asarray(e,dtype=np.float64).ravel(); self.norm=float(np.linalg.norm(self.e)); self.matvec=matvec
        self.basis=[];self.products=[];self.diag=[];self.off=[]
        self.q=self.e/self.norm if self.norm else None
    @property
    def calls(self):return len(self.basis)
    def extend(self,rank):
        while self.q is not None and self.calls<min(rank,len(self.e)):
            q=self.q;p=np.asarray(self.matvec(q),dtype=np.float64).ravel()
            self.basis.append(q);self.products.append(p);self.diag.append(float(q@p))
            Q=np.column_stack(self.basis);v=p.copy()
            for _ in range(2):v-=Q@(Q.T@v)
            beta=float(np.linalg.norm(v))
            if beta<=1e-14*max(1e-30,float(np.linalg.norm(p))) or self.calls==len(self.e):self.q=None
            else:self.off.append(beta);self.q=v/beta
    def estimate(self,time):
        if self.norm==0:return self.e.copy(),0.
        Q=np.column_stack(self.basis);KQ=np.column_stack(self.products);m=self.calls
        # Include deviations from the tridiagonal generator in the defect.
        H=np.diag(self.diag)
        if m>1:
            b=np.asarray(self.off[:m-1]);H+=np.diag(b,1)+np.diag(b,-1)
        l,V=np.linalg.eigh(H);u=Q.T@self.e;c=V.T@u
        ex=np.exp(-time*l);z=Q@(V@(ex*c))
        R=KQ-Q@H
        f=integrated_exp(l,time)
        init=float(np.linalg.norm(self.e-Q@u))
        general=float(np.sum(np.linalg.norm(R@V,axis=0)*np.abs(c)*f))
        # Last projected coefficient has constant sign for a positive-off-diagonal H.
        u0=np.zeros(m);u0[0]=self.norm;dc=V.T@(u-u0)
        R0=R.copy();R0[:,-1]=0
        c0=V[0,:]*self.norm
        head=float(np.sum(np.linalg.norm(R0@V,axis=0)*np.abs(c0)*f))
        tail=float(np.linalg.norm(R[:,-1])*abs(np.sum(V[-1,:]*c0*f)))
        rem=float(np.sum(np.linalg.norm(R@V,axis=0)*np.abs(dc)*f))
        guard=1e-11*(1+self.norm+float(np.linalg.norm(z)))
        return z,init+min(general,head+tail+rem)+guard


def score(z,B,K):
    col=np.linalg.norm(z.reshape(B,K),axis=0)
    return float(np.dot(z,z)+K*np.max(col)**2)


def score_interval(z,err,B,K,initial_norm):
    """Bound mean + worst NMSE using one Euclidean residual-error bound."""
    n=float(np.linalg.norm(z));m=float(np.linalg.norm(z.reshape(B,K),axis=0).max())
    lo=max(0.,n-err)**2+K*max(0.,m-err)**2
    hi=min(initial_norm,n+err)**2+K*min(initial_norm,m+err)**2
    return float(lo),float(max(lo,hi))


def choose(residuals,operators,time,B,K,ranks=(4,8,16,24,32,48,64,96,128),tolerance=0.,max_calls=None):
    """Refine surviving candidates; reject only by score intervals."""
    states=[Krylov(e,op) for e,op in zip(residuals,operators)];n=len(states)
    vals=[dict(lo=0.,hi=(K+1)*s.norm**2,approx=score(s.e,B,K),error=2*s.norm) for s in states]
    active=list(range(n));normscale=max(1e-12,min(score(s.e,B,K) for s in states));log=[]
    stopped=False
    for r in ranks:
        for i in active:
            st=states[i]
            requested=r
            if max_calls is not None:requested=min(r,st.calls+max(0,max_calls-sum(s.calls for s in states)))
            if requested==0:continue
            st.extend(requested);z,err=st.estimate(time);lo,hi=score_interval(z,err,B,K,st.norm)
            lo=max(lo,vals[i]['lo']);hi=min(hi,vals[i]['hi'])
            if hi<lo-1e-10*max(1.,hi,lo):raise ArithmeticError('inconsistent score bounds')
            vals[i]=dict(lo=lo,hi=max(lo,hi),approx=score(z,B,K),error=err)
        best=min(range(n),key=lambda i:vals[i]['hi'])
        gap=max(0.,vals[best]['hi']-min(v['lo'] for v in vals))
        active=[i for i in active if vals[i]['lo']<=vals[best]['hi']]
        log.append(dict(rank=r,active=len(active),calls=sum(s.calls for s in states),gap=gap))
        if len(active)==1 or gap<=tolerance*normscale:
            stopped=True;break
        if max_calls is not None and sum(s.calls for s in states)>=max_calls:break
    return dict(choice=int(best),calls=sum(s.calls for s in states),per_calls=[s.calls for s in states],certified=len(active)==1,within_tolerance=stopped,gap=float(gap),gap_relative=float(gap/normscale),intervals=vals,history=log)


def trace_probes(op,assignments,iv,nprobe,rng):
    """Shared Rademacher probes estimate each candidate trace (no explicit J)."""
    results=[]
    for _ in range(nprobe):
        u=rng.choice([-1.,1.],size=op.w.size)
        v=op.jvp(u,all_times=True)
        time_power=np.mean(v*v,axis=0)
        results.append(np.array([np.mean(iv*time_power[a]) for a in assignments]))
    return np.asarray(results)


def priority_choose(residuals,operators,time,B,K,tolerance=1e-3,max_calls=None,increment=4,max_rank=None):
    """Refine the incumbent and its closest lower-bound competitor only."""
    states=[Krylov(e,op) for e,op in zip(residuals,operators)];n=len(states)
    if not n:raise ValueError('empty candidate set')
    lim=[min(len(s.e),len(s.e) if max_rank is None else max_rank) for s in states]
    vals=[dict(lo=0.,hi=(K+1)*s.norm**2,approx=score(s.e,B,K),error=2*s.norm) for s in states]
    normscale=max(1e-12,min(score(s.e,B,K) for s in states));log=[]
    def advance(i):
        s=states[i];r=min(lim[i],s.calls+increment)
        if max_calls is not None:r=min(r,s.calls+max(0,max_calls-sum(q.calls for q in states)))
        if r<=s.calls or s.q is None:return False
        s.extend(r);z,err=s.estimate(time);lo,hi=score_interval(z,err,B,K,s.norm)
        lo=max(lo,vals[i]['lo']);hi=min(hi,vals[i]['hi'])
        if hi<lo-1e-10*max(1.,hi,lo):raise ArithmeticError('inconsistent score bounds')
        vals[i]=dict(lo=lo,hi=max(lo,hi),approx=score(z,B,K),error=err)
        return True
    for i in range(n):advance(i)
    while True:
        best=min(range(n),key=lambda i:vals[i]['hi']);active=[i for i in range(n) if vals[i]['lo']<=vals[best]['hi']]
        certified=len(active)==1;gap=0. if certified else max(0.,vals[best]['hi']-min(v['lo'] for v in vals));tol=gap<=tolerance*normscale
        log.append(dict(active=len(active),calls=sum(s.calls for s in states),gap=gap))
        if tol or (max_calls is not None and sum(s.calls for s in states)>=max_calls):break
        others=[i for i in active if i!=best];challenger=min(others,key=lambda i:vals[i]['lo']) if others else best
        pair=sorted(set([best,challenger]),key=lambda i:vals[i]['hi']-vals[i]['lo'],reverse=True)
        rest=sorted(set(active)-set(pair),key=lambda i:vals[i]['lo'])
        if not any(advance(i) for i in pair+rest):break
    return dict(choice=int(best),calls=sum(s.calls for s in states),per_calls=[s.calls for s in states],certified=certified,within_tolerance=tol,gap=float(gap),gap_relative=float(gap/normscale),intervals=vals,history=log)

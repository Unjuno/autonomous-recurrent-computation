"""Exact forward constructions and a history-preserving update for Original ARC.

A scalar network is a list of (out,in) matrices, with phi between stages
and a linear terminal.  The functions have to meet the range hypotheses
in THEORY.md.  No optimizer ever sees a prescribed circuit or a mask.
"""
import numpy as np
from math import sqrt

def read_vector(width):
    if width < 14:
        raise ValueError('fixed port requires width >= 14')
    r=np.zeros(width)
    r[12:14]=[1/sqrt(2), -1/sqrt(2)]
    return r

def serial(outer,inner):
    """Represent outer(inner(x)) with depth exactly len(outer)+len(inner)."""
    bridge=np.array([[.5],[-.5]]) @ inner[-1]
    enter=outer[0] @ np.array([[1.,-1.]])
    return inner[:-1]+[bridge,enter]+outer[1:]

def parallel(nets):
    """Sum equal-depth linear-terminal branches."""
    k=len(nets[0])
    if k==1:
        return [sum(n[0] for n in nets)]
    out=[np.vstack([n[0] for n in nets])]
    for i in range(1,k-1):
        a=np.zeros((sum(n[i].shape[0] for n in nets),sum(n[i].shape[1] for n in nets)))
        p=q=0
        for net in nets:
            d,e=net[i].shape
            a[p:p+d,q:q+e]=net[i]
            p+=d
            q+=e
        out.append(a)
    return out+[np.hstack([n[-1] for n in nets])]

def residuals(targets):
    """Triangular inverse. Worst case grows exponentially in horizon."""
    g=[]
    for n,f in enumerate(targets,1):
        assert len(f)==n and f[0].shape[1]==f[-1].shape[0]==1
        pieces=[f]
        for j,b in enumerate(g,1):
            term=serial(b,targets[n-j-1])
            term[-1]=-term[-1]
            pieces.append(term)
        g.append(parallel(pieces))
    return g

def compile_branches(branches):
    """One W, one coordinate pair for both input and output; no time input."""
    n=max(14,2+sum(a.shape[0] for net in branches for a in net[:-1]))
    r=read_vector(n)
    w=np.zeros((n,n))
    ids=np.delete(np.arange(n),[12,13])
    start=0
    for net in branches:
        prev=r[None,:]
        for a in net[:-1]:
            rows=ids[start:start+len(a)]
            start+=len(a)
            w[rows,:]=a@prev
            prev=np.eye(n)[rows]
        w+=r[:,None]@(net[-1]@prev)
    return w

def example(a,b,c,width=14,correct=True):
    """Shared prefix with delays 2,3,4. Valid on [-1/2,1/2] for |a|,|b|,|c|<=1."""
    r=read_vector(width)
    w=np.zeros((width,width))
    w[0],w[1]=r,-r
    w[2,:2],w[3,:2]=1.,-1.
    w[4,2:4],w[5,2:4]=1.,-1.
    d=c-a**3 if correct else c
    w[:,:6]+=r[:,None]*np.array([a,a,b,b,d/2,-d/2])
    return w

def example_pullback(grad,a):
    """Derivative of example(...,correct=True), including the -a^3 term."""
    v=read_vector(len(grad))@grad
    dc=(v[4]-v[5])/2
    return np.array([v[0]+v[1]-3*a*a*dc,v[2]+v[3],dc])

def fold_transitions(h,z,tol=1e-10):
    """Column samples, z is preactivation. Success applies to given columns only."""
    w=z@np.linalg.pinv(h,rcond=1e-12)
    if np.max(np.abs(w@h-z))>tol:
        raise ValueError('inconsistent transitions or ill-conditioned basis')
    return w

def absorb_input(w,e,g,u,tol=1e-10):
    """Replace initial G by fixed E. U contains later states as columns."""
    p=np.eye(len(w))-u@np.linalg.pinv(u,rcond=1e-12)
    f=p@e
    c=w@(g-e)
    # Absolute floor for the singular values of a numerically zero projection.
    a,s,bt=np.linalg.svd(f,full_matrices=False)
    keep=s>1e-12*max(1,np.linalg.norm(e))
    delta=c@(bt[keep].T/s[keep])@a[:,keep].T
    if max(np.linalg.norm(delta@e-c),np.linalg.norm(delta@u))>tol:
        raise ValueError('input and later state constraints conflict')
    return w+delta

def edit_last(w,history,goal,activation,tol=1e-10):
    """Exact one-time output edit if projected states allow it; FP64 bisection.

    history: list of (batch,N) arrays, from h0 through h_(T-1).
    Only output labels are used. No target values are inserted into the rollout.
    """
    n=len(w)
    r=read_vector(n)
    b=history[-1].T
    h=np.hstack([x.T for x in history[:-1]]) if len(history)>1 else np.zeros((n,0))
    p=np.eye(n)-h@np.linalg.pinv(h,rcond=1e-12)
    u=p@b
    z=w@b
    if np.any(abs(goal)>=sqrt(2)):
        raise ValueError('outside fixed readout range')
    def f(lam):
        return r@activation(z+r[:,None]*lam)[0]
    hi=np.ones(b.shape[1])
    for _ in range(100):
        if np.all((f(hi)>=goal)&(f(-hi)<=goal)):
            break
        hi*=2.
    else:
        raise ValueError('could not bracket reliably')
    lo=-hi
    for _ in range(100):
        mid=(lo+hi)/2
        go=f(mid)<goal
        lo=np.where(go,mid,lo)
        hi=np.where(go,hi,mid)
    lam=(lo+hi)/2
    a,s,bt=np.linalg.svd(u,full_matrices=False)
    keep=s>1e-11*max(1,np.linalg.norm(b))
    v=(lam@bt[keep].T/s[keep])@a[:,keep].T
    if max(np.linalg.norm(v@h),np.linalg.norm(v@b-lam))>tol:
        raise ValueError('requested edit inconsistent or poorly conditioned')
    return w+np.outer(r,v)

def equivalent_example(c,kappa):
    """a=b=1, same outputs for all times, different response to a port swap."""
    w=example(1.,1.,c)
    r=read_vector(14)
    # u = h12 + h13 - h6 - h7 is zero on all ordinary trajectories.
    u=np.zeros(14)
    u[12:14]=1
    u[6:8]=-1
    w[8],w[9]=u,-u
    w[:,8]+=kappa*r
    w[:,9]-=kappa*r
    w[6:8]=w[12:14]
    return w

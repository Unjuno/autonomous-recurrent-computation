"""Output-only, architecture-preserving damped least-squares updates."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
import csv
import time
from train import inputs,targets,save,core
from folding import read_vector

def linearize(x,w,y,sd):
    pred,h,dp=core.rollout(x,w,4,keep=True)
    e=((pred[:,1:]-y)/sd).T.reshape(-1)
    r=read_vector(len(w))
    j=np.zeros((3,len(x),len(w),len(w)))
    for t in (2,3,4):
        q=r[None,:]/sd[t-2]
        for k in range(t-1,-1,-1):
            d=q*dp[k]
            j[t-2]+=d[:,:,None]*h[k][:,None,:]
            if k:
                q=d@w
    return e,j.reshape(len(e),-1)

def propose(e,j,mu,method):
    if method=='GN':
        kernel=j@j.T
        kernel.flat[::len(e)+1]+=mu
        return -j.T@np.linalg.solve(kernel,e)
    assert method=='line'
    g=j.T@e
    v=j@g
    norm=g@g
    return -g*(norm/(v@v+mu*norm)) if norm>0 else -g

def fit(n,seed,sign,method):
    split='explore' if seed<400 else 'confirm'
    train,val,test=np.split(np.random.default_rng([seed,0]).uniform(-.5,.5,4608),[2048,2560])
    draws=np.random.default_rng([seed,1]).integers(2048,size=(120,32))
    w0=np.random.default_rng([seed,n,2]).normal(size=(n,n))/np.sqrt(n)
    w=w0.copy()
    tr=inputs(train,n)
    y=targets(train,sign)
    sd=y.std(axis=0)
    def measure(data):
        err=core.rollout(inputs(data,n),w,4)[:,1:]-targets(data,sign)
        return np.mean((err/sd)**2,axis=0)
    first=-1
    history=[]
    accepted=0
    mu=0.
    status='complete'
    start=time.monotonic()
    for t in range(121):
        if t:
            ids=draws[t-1]
            e,j=linearize(tr[ids],w,y[ids],sd)
            if t==1:
                mu=np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12)
            try:
                step=propose(e,j,mu,method)
            except np.linalg.LinAlgError:
                status='singular'
                break
            cand=w+step.reshape(n,n)
            err=(core.rollout(tr[ids],cand,4)[:,1:]-y[ids])/sd
            if not np.isfinite(np.linalg.norm(cand)+np.linalg.norm(err)):
                status='diverged'
                break
            if np.sum(err*err)<e@e:
                accepted+=1
                w=cand
                mu=max(1e-8,mu*.5)
            else:
                mu=min(1e12,mu*4)
        if t%10==0:
            ve=measure(val)
            if first<0 and max(ve)<=.01:
                first=t
            history.append([t,*ve,time.monotonic()-start,mu,accepted])
    te=measure(test) if status=='complete' else np.full(3,np.inf)
    elapsed=time.monotonic()-start
    key=f'{method}_{split}_{n}_{seed}_{sign}'
    np.savez_compressed(f'raw/{key}.npz',train=train,val=val,test=test,
                        w0=w0,w=w,history=np.array(history),seed=seed,sign=sign)
    return dict(method=method,split=split,N=n,seed=seed,sign=sign,status=status,attempts=t,
                accepted=accepted,first_val=first,test2=te[0],test3=te[1],test4=te[2],
                test_max=max(te),passed=int(max(te)<=.01),seconds=elapsed)

def describe(rows):
    for method in ['GN','line']:
        for split in ['explore','confirm']:
            for n in [14,28,56]:
                for sign in [1,-1]:
                    data=[r for r in rows if (r['method'],r['split'],r['N'],r['sign'])==(method,split,n,sign)]
                    row=dict(method=method,split=split,N=n,sign=sign,num=len(data),passed=sum(r['passed'] for r in data))
                    for field in ['test_max','accepted','seconds']:
                        v=[z[field] for z in data]
                        for name,fn in [('min',min),('median',np.median),('max',max)]:
                            row[field+'_'+name]=fn(v)
                    yield row

if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    rows=[]
    for seed in [301,302,303,401,402,403,404,405]:
        for n in (14,28,56):
            for sign in (1,-1):
                for method in ['GN','line']:
                    row=fit(n,seed,sign,method)
                    print(method,seed,n,sign,row['test_max'],row['seconds'],flush=True)
                    rows.append(row)
                    save('runs_gn.csv',rows)
    save('summary_gn.csv',list(describe(rows)))

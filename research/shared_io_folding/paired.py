"""Held-out 20-seed test with paired initialization and logical matrix products."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import csv, time
import numpy as np
from train import inputs, targets, core, save
from adjust import linearize, propose
from intervention import probe
from pathlib import Path

def trial(seed,sign,method):
    n=14
    train,val,test=np.split(np.random.default_rng([seed,0]).uniform(-.5,.5,4608),[2048,2560])
    draws=np.random.default_rng([seed,1]).integers(2048,size=(3140,32))
    w0=np.random.default_rng([seed,n,2]).normal(size=(n,n))/np.sqrt(n)
    w=w0.copy()
    tr=inputs(train,n)
    y=targets(train,sign)
    sd=y.std(axis=0)
    iv=1/y.var(axis=0)
    def measure(data):
        err=core.rollout(inputs(data,n),w,4)[:,1:]-targets(data,sign)
        return np.mean((err/sd)**2,axis=0)
    adam=core.AdamState.zeros(w)
    gn=method=='GN'
    attempts=120 if gn else 3140
    start=time.monotonic()
    history=[]
    accepted=0
    mu=0.
    status='complete'
    ve=np.full(3,np.inf)
    for it in range(1,attempts+1):
        ids=draws[it-1]
        try:
            if gn:
                e,j=linearize(tr[ids],w,y[ids],sd)
                if it==1:
                    mu=np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12)
                cand=w+propose(e,j,mu,'GN').reshape(n,n)
                err=(core.rollout(tr[ids],cand,4)[:,1:]-y[ids])/sd
                if not np.isfinite(np.linalg.norm(cand)+np.linalg.norm(err)):
                    raise FloatingPointError
                loss=(e@e)/len(e)
                if np.sum(err*err)<e@e:
                    accepted+=1
                    w=cand
                    mu=max(1e-8,mu*.5)
                else:
                    mu=min(1e12,mu*4)
            else:
                loss,g=core.loss_grad(tr[ids],y[ids],w,4,[1,2,3],iv)
                w,adam=core.adam_update(w,adam,g,lr=.001,clip=1.)
                accepted+=1
        except (np.linalg.LinAlgError,FloatingPointError):
            status='diverged'
            break
        history.append([it,loss,mu,accepted])
        if it==120:
            ve=measure(val)
    te=measure(test) if status=='complete' else np.full(3,np.inf)
    seconds=time.monotonic()-start
    diag=probe(w,test,sign)
    consistent=int(max(diag['relative_error'],diag['relative_change3'])<=.05)
    np.savez_compressed(f'raw/paired_{method}_{n}_{seed}_{sign}.npz',
        w0=w0,w=w,train=train,val=val,test=test,history=np.asarray(history),
        seed=seed,sign=sign)
    return dict(method=method,N=n,seed=seed,sign=sign,status=status,attempts=it,
        accepted=accepted,logical_MAC=it*(10048 if gn else 384)*196,
        val120=max(ve),test2=te[0],test3=te[1],test4=te[2],test_max=max(te),
        passed=int(max(te)<=.01),seconds=seconds,consistent=consistent,**diag)

def aggregate(rows):
    rng=np.random.default_rng(9901)
    idx=rng.integers(20,size=(20000,20))
    for sign in [1,-1]:
        def extract(method,key):
            return np.asarray([r[key] for r in sorted(rows,key=lambda x:x['seed'])
                if r['method']==method and r['sign']==sign])
        g=extract('GN','test_max')
        a=extract('Adam','test_max')
        diff=g-a
        lo,hi=np.quantile(np.median(diff[idx],axis=1),[.025,.975])
        row=dict(sign=sign,n=len(g),gn_ok=sum(g<=.01),adam_ok=sum(a<=.01),
            gn_better=sum(g<a),ratio_median=np.median(g/a),delta_median=np.median(diff),
            delta_low=lo,delta_high=hi,gn_swap=sum(extract('GN','consistent')))
        for m in ['GN','Adam']:
            for key in ['test_max','val120','seconds','relative_error','relative_change3']:
                v=extract(m,key)
                for name,f in [('min',min),('median',np.median),('max',max)]:
                    row['_'.join([m,key,name])]=f(v)
        yield row

if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    rows=[]
    for seed in range(501,521):
        for sign in (1,-1):
            for method in (['GN','Adam'] if seed%2 else ['Adam','GN']):
                r=trial(seed,sign,method)
                rows.append(r)
                print(seed,sign,method,r['test_max'],flush=True)
                save('runs_paired.csv',rows)
    save('summary_paired.csv',list(aggregate(rows)))

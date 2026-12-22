"""Reproduce the preregistered dense control. Run from this directory."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys, csv, json, platform, time, hashlib
import numpy as np
from threadpoolctl import threadpool_info
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from arc import core

def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def targets(x,sign):
    return np.stack([x*x,x**4,sign*x**4],axis=-1)

def inputs(x,n):
    h=np.zeros((len(x),n))
    h[:,12]=x/np.sqrt(2)
    h[:,13]=-h[:,12]
    return h

def fit(n,seed,sign):
    split="explore" if seed<200 else "confirm"
    train,val,test=[np.random.default_rng([seed,0]).uniform(-.5,.5,4608)[a:b]
                    for a,b in ((0,2048),(2048,2560),(2560,4608))]
    draws=np.random.default_rng([seed,1]).integers(2048,size=(6000,32))
    w0=np.random.default_rng([seed,n,2]).normal(size=(n,n))/np.sqrt(n)
    w=w0.copy()
    key=f"{split}_{n}_{seed}_{sign}"
    tr=inputs(train,n)
    y=targets(train,sign)
    iv=1/y.var(axis=0)
    adam=core.AdamState.zeros(w)
    matched=6000*14**2//n**2
    first=-1
    times=np.array([1,2,3])
    history=[]
    def measure(data):
        e=core.rollout(inputs(data,n),w,4)[:,1:]-targets(data,sign)
        return (e**2).mean(axis=0)*iv
    start=time.monotonic()
    status="complete"
    eq=np.full(3,np.inf)
    for t in range(6001):
        if t:
            ids=draws[t-1]
            loss,g=core.loss_grad(tr[ids],y[ids],w,4,times,iv)
            if not np.isfinite(loss+np.linalg.norm(g)):
                status="diverged"
                break
            w,adam=core.adam_update(w,adam,g,lr=.001,clip=1.)
        if t%100==0 or t==matched:
            ve=measure(val)
            if t==matched:
                eq=ve.copy()
            if first<0 and max(ve)<=.01:
                first=t
            history.append([t,*ve,time.monotonic()-start])
    te=measure(test) if status=="complete" else np.full(3,np.inf)
    elapsed=time.monotonic()-start
    if status!="complete":
        ve=np.full(3,np.inf)
    np.savez_compressed(f"raw/{key}.npz",train=train,val=val,test=test,
                        w0=w0,w=w,history=np.array(history),seed=seed,sign=sign)
    return dict(split=split,N=n,seed=seed,sign=sign,status=status,steps=adam.step,
        first_val=first,matched_step=matched,matched_max=max(eq),final_val_max=max(ve),
        test2=te[0],test3=te[1],test4=te[2],test_max=max(te),passed=int(max(te)<=.01),
        train_main_MAC=3*32*4*n*n*adam.step,seconds=elapsed)

def describe(rows):
    for split in ("explore","confirm"):
        for n in [14,28,56]:
            for sign in [1,-1]:
                data=[r for r in rows if (r['split'],r['N'],r['sign'])==(split,n,sign)]
                a=dict(split=split,N=n,sign=sign,num=len(data),passed=sum(r['passed'] for r in data))
                for field in ('test_max','matched_max','final_val_max','seconds'):
                    vals=[r[field] for r in data]
                    for stat,fn in [('min',min),('median',np.median),('max',max)]:
                        a[field+'_'+stat]=fn(vals)
                yield a

if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    cpu=next((l.strip().split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
              if l.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor()
    info=dict(python=platform.python_version(),numpy=np.__version__,backend=threadpool_info(),
              CPU=cpu,GPU="unused",clock="effective clock not measured",batch=32,
              precision="float64",platform=platform.platform(),seconds="training, validation and final test only, perf_counter equivalent",
              core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest())
    Path('environment.json').write_text(json.dumps(info,indent=2)+'\n')
    rows=[]
    for seed in [101,102,103,201,202,203,204,205]:
        for n in [14,28,56]:
            for sign in (1,-1):
                row=fit(n,seed,sign)
                print(seed,n,sign,row['test_max'],row['seconds'],flush=True)
                rows.append(row)
                save('runs.csv',rows)
    save('summary.csv',list(describe(rows)))

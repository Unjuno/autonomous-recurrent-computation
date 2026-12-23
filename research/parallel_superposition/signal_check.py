import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import csv, json, hashlib, time
from pathlib import Path
import numpy as np
from runner import fit,data,core

TIMES=[1,2,3,6,12,24,48]
def save_csv(p,rows):
    with open(p,'w') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]))
        dw.writeheader();dw.writerows(rows)

def independent_act(x):
    return np.where(x<-.5,-1+.625/(1+.8*np.maximum(-.5-x,0)),
             np.where(x>.5,1-.375/(1+4*np.maximum(x-.5,0)),x+.5*x*x))

def constructed():
    w=np.zeros((14,14))
    for pairs in range(3):
        a,b=2*pairs,2*pairs+1
        c,d=2*((pairs+1)%3),2*((pairs+1)%3)+1
        w[c,[a,b]]=[.5,-.5];w[d,[a,b]]=[-.5,.5]
    w[6,4:6]=1;w[7,4:6]=-1
    w[12,4:8]=1/np.sqrt(2);w[13,4:8]=-1/np.sqrt(2)
    u=np.random.default_rng(12123).uniform(-.5,.5,2048)
    x=np.zeros((len(u),14));x[:,0]=u;x[:,1]=-u
    o,h,_=core.rollout(x,w,120,True)
    y=np.zeros_like(o)
    for t in range(1,121):
        if t%3==0:y[:,t-1]=u**2
        elif t%3==1 and t>=4:y[:,t-1]=u**4
    # independent reference (different activation syntax; same matrix)
    a=x.copy();err=0
    for t in range(120):
        a=independent_act(a@w.T)
        err=max(err,float(np.max(abs(a-h[t+1]))))
    phase=[2*((t)%3) for t in range(121)]
    signalerr=max(float(np.max(abs((h[t][:,i]-h[t][:,i+1])/2-u))) for t,i in enumerate(phase))
    inactive=max(float(np.max(abs(h[t][:,[i for i in range(6) if i not in (phase[t],phase[t]+1)]]))) for t in range(121))
    ans=dict(max_output_error=float(np.max(abs(o-y))),max_reconstructed_signal_error=signalerr,max_inactive_ring_state=inactive,max_independent_impl_error=err,nonzero_weights=int(np.count_nonzero(w)),steps=120,batch=2048,readouts_square=40,readouts_quartic=39)
    assert max(ans[k] for k in ('max_output_error','max_reconstructed_signal_error','max_independent_impl_error','max_inactive_ring_state'))<=1e-12
    np.save('raw/signal_ring.npy',w);return ans

def probe(train,test,targettr,targette,noised):
    design=lambda a: np.column_stack((np.ones(len(a)),a))
    A=design(train);coef=np.linalg.pinv(A,rcond=1e-8)@targettr
    sd=targettr.std(0)
    return [np.mean(((design(a)@coef-targette)/sd)**2,0) for a in (test,noised)]
def targets(x):
    u,v,z=x[:,:3].T
    return np.column_stack((u,v,z,u*u,v*v))
def dx(seed,tag):
    x=np.zeros((2048,14));x[:,:3]=np.random.default_rng([seed,tag]).uniform(-.5,.5,(2048,3));return x

def main():
    start=time.perf_counter();raw=[];checks=[];port=[]
    ring=constructed();print('constructed',ring,flush=True)
    Path('raw').mkdir(exist_ok=True)
    rec={(int(r['seed']),int(r['task'])):r for r in csv.DictReader(open('runs.csv' if Path('runs.csv').exists() else 'recorded_runs.csv')) if r['method']=='GN'}
    for seed in range(910,930):
      xtr,xte=dx(seed,7001),dx(seed,7002)
      ytr,yte=targets(xtr),targets(xte)
      base_x,_,w0,_=data(seed)
      for task in (1,3):
        result=fit(seed,task,'GN');w=np.load(f'raw/{seed}_{task}_GN.npy')
        r=rec[seed,task]
        checks.append(dict(seed=seed,task=task,passed=result[7],nmse2=result[5],nmse3=result[6],recorded_nmse2=r['nmse2'],recorded_nmse3=r['nmse3'],hash_match=int(result[-1]==r['sha256_raw']),regenerated_sha256=result[-1]))
        original,h,_=core.rollout(xte,w,3,True)
        cut=h[2].copy();cut[:,12:14]=0
        intervened=core.rollout(cut,w,1)[:,0]
        y=(xte[:,1]**2 if task==1 else xte[:,0]**4)
        var=np.var(xtr[:,1]**2 if task==1 else xtr[:,0]**4)
        port.append(dict(seed=seed,task=task,base_nmse=np.mean((original[:,2]-y)**2)/var,cut_nmse=np.mean((intervened-y)**2)/var))
        for label,weight in [('trained',w),('init',w0)]:
          _,htrain,_=core.rollout(xtr,weight,48,True)
          _,htest,der=core.rollout(xte,weight,48,True)
          rng=np.random.default_rng([seed,7003])
          tangent=np.broadcast_to(np.eye(14)[:,:3],(128,14,3)).copy()
          sv=np.linalg.svd(weight,compute_uv=False)
          for t in range(1,49):
            tangent=(weight@tangent)*der[t-1][:128,:,None]
            if t in TIMES:
              mins=np.linalg.svd(tangent,compute_uv=False)[:,-1]
              clean,noisy=probe(htrain[t],htest[t],ytr,yte,htest[t]+rng.normal(0,1e-4,htest[t].shape))
              row=dict(seed=seed,task=task,model=label,t=t,rank=int(np.linalg.matrix_rank(weight)),cond=sv[0]/sv[-1],tangent_min_median=np.median(mins),tangent_min_min=np.min(mins))
              row.update({f'{mode}_{name}':v for mode,vals in [('clean',clean),('noise',noisy)] for name,v in zip(['u','v','z','u2','v2'],vals)})
              raw.append(row)
      print(seed,flush=True)
    save_csv('signal_probe.csv',raw);save_csv('signal_reproduction.csv',checks);save_csv('signal_port.csv',port)
    json.dump({'ring':ring,'sec':time.perf_counter()-start,'numpy':np.__version__},open('signal_numeric.json','w'),indent=2)
if __name__=='__main__':main()

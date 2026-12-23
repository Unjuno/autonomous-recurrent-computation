import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import numpy as np, csv, json, time, hashlib
from pathlib import Path
from runner import core,propose
from signal_check import constructed
TEND=(4,13,25)
MODES=('FP16','FP32','FP64','EXT','FP64_to_FP16')
DT={'FP16':np.float16,'FP32':np.float32,'FP64':np.float64,'EXT':np.longdouble}
def fmt(mode,k):
    return DT['FP64' if k<=60 else 'FP16'] if mode=='FP64_to_FP16' else DT[mode]
def setup(seed):
    rng=np.random.default_rng(seed)
    u,v=rng.uniform(-.5,.5,(2,4608))
    x=np.zeros((4608,14));x[:,0]=u;x[:,1]=-u;x[:,8]=v
    y=np.stack([u*u,u**4],1)
    w=rng.normal(size=(14,14))/np.sqrt(14)
    draw=rng.integers(2048,size=(120,32))
    return x,y,w,draw
def predict(x,w,end,dtype,trace=False):
    a=x.astype(dtype);wd=w.astype(dtype);hs=[a];ds=[];pred=[]
    denom=np.sqrt(dtype(2))
    for t in range(1,end+1):
        a,d=core.activation(a@wd.T)
        if t>=end-1:
            pred.append(((a[:,12]-a[:,13])/denom).astype(np.float64))
        if trace:hs.append(a);ds.append(d)
    p=np.stack(pred,1)
    return (p,hs,ds,wd) if trace else p
def jac(hs,ds,wd,sd,end,dtype):
    rows=[]
    for j,t in enumerate((end-1,end)):
        r=np.zeros_like(hs[0]);r[:,12]=dtype(1/(np.sqrt(2.)*sd[j]));r[:,13]=-r[:,12]
        acc=np.zeros((len(r),14,14))
        for k in range(t-1,-1,-1):
            z=r*ds[k]
            acc+=(z[:,:,None]*hs[k][:,None,:]).astype(np.float64)
            if k:r=z@wd
        rows.append(acc.reshape(len(r),-1))
    return np.vstack(rows)
def measure(x,y,w,sd,end,dtype):
    r=(predict(x,w,end,dtype)-y)/sd
    return np.mean(r*r,0)
def fit(seed,end,mode):
    x,y,w0,draw=setup(seed);w=w0.copy();sd=y[:2048].std(0)
    mu=None;first=-1;accepted=0;invalid=0;history=[]
    start=time.perf_counter()
    with np.errstate(over='ignore',invalid='ignore',under='ignore',divide='ignore'):
        for k,idx in enumerate(draw,1):
            d=fmt(mode,k)
            p,h,dp,wd=predict(x[idx],w,end,d,True)
            e=((p-y[idx])/sd).T.ravel();j=jac(h,dp,wd,sd,end,d)
            if np.isfinite(e).all() and np.isfinite(j).all():
                if mu is None:mu=float(np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12))
                try: dw=propose(e,j,mu,'GN').reshape(w.shape)
                except np.linalg.LinAlgError:dw=np.full_like(w,np.nan)
                cand=w+dw
                if np.isfinite(cand).all():
                    re=(predict(x[idx],cand,end,d)-y[idx])/sd
                    if np.isfinite(re).all() and np.sum(re*re)<e@e:
                        w=cand;accepted+=1;mu=max(1e-8,mu/2)
                    else:mu=min(1e12,mu*4)
                else:mu=min(1e12,mu*4);invalid+=1
            else:
                invalid+=1
                if mu is not None:mu=min(1e12,mu*4)
            if k%10==0:
                va=measure(x[2048:2560],y[2048:2560],w,sd,end,np.float64)
                if first<0 and max(va)<=.01:first=k
                history.append(dict(seed=seed,end=end,mode=mode,attempt=k,val2=va[0],val4=va[1],mu=mu,accepted=accepted,invalid=invalid))
    elapsed=time.perf_counter()-start
    hi=measure(x[2560:],y[2560:],w,sd,end,np.float64);lo=measure(x[2560:],y[2560:],w,sd,end,np.float16)
    np.save('raw/ideal_%s_%s_%s.npy'%(seed,end,mode),w)
    return dict(seed=seed,end=end,mode=mode,first_val=first,accepted=accepted,invalid=invalid,seconds=elapsed,fp64_sq=hi[0],fp64_q4=hi[1],fp16_sq=lo[0],fp16_q4=lo[1],pass64=int(max(hi)<=.01),pass16=int(max(lo)<=.01),sha256=hashlib.sha256(w.tobytes()).hexdigest()),history
def save(path,rows):
    with open(path,'w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def main():
    start=time.perf_counter();constructed();w=np.load('raw/signal_ring.npy')
    x,y,w0,_=setup(1301)
    witness=[]
    for end in TEND:
        ee=np.max(abs(predict(x,w,end,np.float64)-y))
        assert ee<1e-12
        witness.append([end,float(ee)])
    initial=[]
    for seed in range(1301,1306):
        x,y,w0,_=setup(seed)
        _,hs,ds,w=predict(x[:512],w0,25,np.float64,True)
        tangent=np.broadcast_to(np.zeros((14,2)),(512,14,2)).copy();tangent[:,0,0]=1;tangent[:,1,0]=-1;tangent[:,8,1]=1
        for t in range(1,26):
            tangent=(w@tangent)*ds[t-1][:,:,None]
            if t in TEND:
                sv=np.linalg.svd(tangent,compute_uv=False)
                initial.append(dict(seed=seed,end=t,max_singular_median=float(np.median(sv[:,0])),min_singular_median=float(np.median(sv[:,1])),max_gain=float(sv[:,0].max()),fraction_gt_initial_norm=float(np.mean(sv[:,0]>np.sqrt(2)))))
    rows=[];hist=[]
    for end in TEND:
        for seed in range(1301,1306):
            for mode in MODES:
                r,h=fit(seed,end,mode);rows.append(r);hist+=h
            print(end,seed,flush=True)
    save('ideal_train_runs.csv',rows);save('ideal_train_history.csv',hist);save('ideal_initial_gain.csv',initial)
    summary=[]
    for end in TEND:
      for mode in MODES:
        a=[r for r in rows if r['end']==end and r['mode']==mode]
        row=dict(end=end,mode=mode,n=len(a),pass64=sum(r['pass64'] for r in a),pass16=sum(r['pass16'] for r in a),invalid=sum(r['invalid'] for r in a))
        for k,vals in [('nmse64',[max(r['fp64_sq'],r['fp64_q4']) for r in a]),('nmse16',[max(r['fp16_sq'],r['fp16_q4']) for r in a]),('val_first_censored',[r['first_val'] if r['first_val']!=-1 else 130 for r in a]),('seconds',[r['seconds'] for r in a])]:
          for s,f in [('min',np.min),('median',np.median),('max',np.max)]:row[k+'_'+s]=float(f(vals))
        summary.append(row)
    save('ideal_train_summary.csv',summary)
    json.dump(dict(witness=witness,seconds=time.perf_counter()-start,numpy=np.__version__,longdouble_significand_bits=np.finfo(np.longdouble).nmant+1,clock='unmeasured'),open('ideal_train_environment.json','w'),indent=2)
if __name__=='__main__':main()

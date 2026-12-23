import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import numpy as np, csv, json, time, hashlib, math, io, base64
from pathlib import Path
from runner import core, propose
from signal_check import constructed
T=49; ATTEMPTS=120; SWITCH=90; CAP=27; B=32; N=14; PROBE=8
MODES=('low','high','adapt_update','periodic_update','adapt_time','random_time')
TASKS=('S','I')
def setup(seed,task):
    rng=np.random.default_rng(seed)
    u,v=rng.uniform(-.5,.5,(2,4608))
    x=np.zeros((4608,N));x[:,0]=u;x[:,1]=-u
    if task=='S':
        x[:,8]=v;y=np.stack([u*u,u**4],1)
    else:
        x[:,6]=v;x[:,7]=-v;y=np.stack([u*u,v*v],1)
    w=rng.normal(size=(N,N))/np.sqrt(N)
    draw=rng.integers(2048,size=(ATTEMPTS,B))
    return x,y,w,draw
def independent_witness():
    w=np.zeros((N,N))
    for start in (0,6):
        for k in range(3):
            a,b=start+2*k,start+2*k+1
            c,d=start+2*((k+1)%3),start+2*((k+1)%3)+1
            w[c,[a,b]]=[.5,-.5];w[d,[a,b]]=[-.5,.5]
    w[12,[4,5,6,7]]=1/np.sqrt(2);w[13]=-w[12]
    return w
def trace(x,w,low,high_slots=(),keep=True):
    hi=set(high_slots)
    wl=w.astype(low);wh=w.astype(np.float64)
    a=x.copy()
    hs=[];ds=[];p=[];dtypes=[]
    for k in range(T):
        d=np.float64 if k in hi else low
        wd=wh if k in hi else wl
        b=a.astype(d,copy=False)
        if keep: hs.append(b)
        a,g=core.activation(b@wd.T)
        if keep: ds.append(g);dtypes.append(d)
        if k>=T-2:
            p.append(((a[:,12]-a[:,13])/np.sqrt(d(2))).astype(np.float64))
    return (np.stack(p,1),hs,ds,dtypes,a) if keep else np.stack(p,1)
def jac(hs,ds,dtypes,w,sd):
    wl={d:w.astype(d) for d in set(dtypes)}
    out=[]
    for j,t in enumerate((T-1,T)):
        q=np.zeros((len(hs[0]),N),np.float64)
        q[:,12]=1/(np.sqrt(2.)*sd[j]);q[:,13]=-q[:,12]
        a=np.zeros((len(q),N,N))
        for k in range(t-1,-1,-1):
            d=dtypes[k];z=q.astype(d,copy=False)*ds[k]
            a+=(z[:,:,None]*hs[k][:,None,:]).astype(np.float64)
            if k:q=z@wl[d]
        out.append(a.reshape(len(q),-1))
    return np.vstack(out)
def err(p,y,sd):return (p-y)/sd
def score(x,y,w,sd,d):return np.mean(err(trace(x,w,d,keep=False),y,sd)**2,0)
def rms(a):return np.sqrt(np.mean(np.square(a)))
def detect(x,y,w,sd,p,hs,ds,last,low,exact=False):
    src=np.stack([a[:PROBE].astype(np.float64) for a in hs])
    nxt=np.concatenate([src[1:],last[:PROBE][None].astype(np.float64)],axis=0)
    shadow,_=core.activation(src@w.T)
    eta=nxt-shadow
    ss=np.zeros((2,T));signed=np.zeros((PROBE,2))
    for j,t in enumerate((T-1,T)):
        q=np.zeros((PROBE,N));q[:,12]=1/(np.sqrt(2.)*sd[j]);q[:,13]=-q[:,12]
        for k in range(t-1,-1,-1):
            a=np.sum(q*eta[k],axis=1)
            ss[j,k]=rms(a);signed[:,j]+=a
            q=(q*ds[k][:PROBE].astype(np.float64))@w
        signed[:,j]+=np.sum(q*(src[0]-x[:PROBE]),axis=1)
    s=np.max(ss,axis=0);S=float(s.sum());R=S/max(float(rms(err(p[:PROBE],y[:PROBE],sd))),.03)
    observed=float('nan');predicted=float(rms(signed))
    if exact:
        high=trace(x[:PROBE],w,low,range(T),False)
        observed=float(rms((p[:PROBE]-high)/sd))
    return S,R,s,predicted,observed
def periodic(n):
    if not n:return {}
    return {int((i+.5)*SWITCH/n)+1:tuple(range(T)) for i in range(n)}
def write_csv(path,rows):
    with open(path,'w') as f:
        a=csv.DictWriter(f,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def fit(seed,task,mode,low,threshold,control=None,cal=False):
    x,y,w0,draw=setup(seed,task);w=w0.copy();sd=y[:2048].std(0)
    mu=None;first=-1;accepted=0;invalid=0;hist=[];events=[];count=0
    diagnose=mode.startswith('adapt') or cal
    rng=np.random.default_rng([seed,6767,0 if task=='S' else 1])
    if mode=='periodic_update': control=periodic(len(control))
    if mode=='random_time': control={k:tuple(sorted(rng.choice(T,len(v),replace=False).tolist())) for k,v in control.items()}
    selected={};high_total=0;det_total=0;det_seconds=0.;recalc_seconds=0.;start=time.perf_counter()
    with np.errstate(over='ignore',invalid='ignore',under='ignore',divide='ignore'):
      for k,ids in enumerate(draw,1):
        a,b=x[ids],y[ids]
        ordinary,hs,ds,dt,last=trace(a,w,low)
        le=err(ordinary,b,sd);loss=float(np.sum(le*le));slots=()
        S=R=predicted=observed=float('nan');trigger=False
        if k<=SWITCH:
          if diagnose:
            ts=time.perf_counter()
            S,R,sc,predicted,observed=detect(a,b,w,sd,ordinary,hs,ds,last,low,cal)
            det_seconds+=time.perf_counter()-ts;det_total+=PROBE*T
            trigger=bool(S>=.002 and R>=threshold and count<CAP and not cal)
            if trigger:
              slots=tuple(range(T)) if mode=='adapt_update' else tuple(sorted(np.argsort(-sc,kind='stable')[:math.ceil(.2*T)].tolist()))
          elif mode=='high':slots=tuple(range(T))
          elif mode in ('periodic_update','random_time'):slots=control.get(k,())
        if slots:
            selected[k]=slots;count+=1;high_total+=B*len(slots)
            ts=time.perf_counter()
            p,hh,dd,dtt,_=trace(a,w,low,slots)
            e=err(p,b,sd).T.ravel();j=jac(hh,dd,dtt,w,sd)
            recalc_seconds+=time.perf_counter()-ts
        else:
            e=le.T.ravel();j=jac(hs,ds,dt,w,sd)
        ok=False
        if np.isfinite(e).all() and np.isfinite(j).all() and np.isfinite(loss):
            if mu is None:mu=float(np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12))
            try: delta=propose(e,j,mu,'GN').reshape(w.shape)
            except np.linalg.LinAlgError:delta=np.full_like(w,np.nan)
            cand=w+delta
            if np.isfinite(cand).all():
                candidate=err(trace(a,cand,low,keep=False),b,sd)
                if np.isfinite(candidate).all() and np.sum(candidate*candidate)<loss:
                    w=cand;accepted+=1;ok=True;mu=max(1e-8,mu/2)
                else:mu=min(1e12,mu*4)
            else:invalid+=1;mu=min(1e12,mu*4)
        else:
            invalid+=1
            if mu is not None:mu=min(1e12,mu*4)
        events.append(dict(seed=seed,task=task,mode=mode,precision=np.dtype(low).name,attempt=k,risk=S,relative=R,predicted_rms=predicted,observed_rms=observed,selected=';'.join(str(i+1) for i in slots),nslots=len(slots),accepted=int(ok),mu=mu,ordinary_mse=loss/(2*B)))
        if k%10==0 and not cal:
            va=score(x[2048:2560],y[2048:2560],w,sd,low)
            if first==-1 and max(va)<=.01:first=k
            hist.append(dict(seed=seed,task=task,mode=mode,precision=np.dtype(low).name,attempt=k,val1=va[0],val2=va[1],elapsed=time.perf_counter()-start,accepted=accepted,high_state_steps=high_total,diagnostic_state_steps=det_total))
    elapsed=time.perf_counter()-start
    if cal:
        np.save(f'raw/adaptive_cal_{task}_{seed}.npy',w)
        return events
    scores=[score(x[2560:],y[2560:],w,sd,d) for d in (low,np.float32,np.float64)]
    key=f'{np.dtype(low).name}_{task}_{seed}_{mode}'
    np.save('raw/adaptive_'+key,w)
    row=dict(seed=seed,task=task,mode=mode,precision=np.dtype(low).name,first=first,accepted=accepted,invalid=invalid,seconds=elapsed,detector_seconds=det_seconds,recalc_seconds=recalc_seconds,high_attempts=count,high_state_steps=high_total,diagnostic_state_steps=det_total,normal1=scores[0][0],normal2=scores[0][1],fp32_1=scores[1][0],fp32_2=scores[1][1],fp64_1=scores[2][0],fp64_2=scores[2][1],passed=int(max(scores[0])<=.01),sha256=hashlib.sha256(w.tobytes()).hexdigest())
    return row,hist,events,selected
def main():
    start=time.perf_counter();Path('raw').mkdir(exist_ok=True)
    constructed();witness={'S':np.load('raw/signal_ring.npy'),'I':independent_witness()}
    witness_err={}
    for task in TASKS:
        x,y,_,_=setup(2301,task)
        witness_err[task]=float(np.max(abs(trace(x,witness[task],np.float64,keep=False)-y)))
        assert witness_err[task]<1e-12
    cal=[];threshold={}
    for task in TASKS:
        a=[]
        for seed in range(2301,2304):
            a+=fit(seed,task,'low',np.float16,float('inf'),cal=True)
        cal+=a
        rel=[r['relative'] for r in a if r['attempt']<=SWITCH and np.isfinite(r['relative'])]
        threshold[task]=max(.02,float(np.quantile(rel,.7)))
        print('threshold',task,threshold[task],flush=True)
    write_csv('adaptive_calibration.csv',cal)
    json.dump(threshold,open('adaptive_thresholds.json','w'),indent=2)
    rows=[];hist=[];events=[]
    for task in TASKS:
      for seed in range(2401,2409):
        schedules={}
        for mode in MODES:
          control=schedules.get('adapt_update') if mode=='periodic_update' else schedules.get('adapt_time') if mode=='random_time' else None
          row,h,e,sched=fit(seed,task,mode,np.float16,threshold[task],control)
          rows.append(row);hist+=h;events+=e;schedules[mode]=sched
        print(task,seed,flush=True)
        write_csv('adaptive_runs.csv',rows);write_csv('adaptive_history.csv',hist);write_csv('adaptive_events.csv',events)
    for seed in range(2501,2506):
        for mode in ('low','adapt_update'):
            row,h,e,sched=fit(seed,'S',mode,np.float32,threshold['S'])
            rows.append(row);hist+=h;events+=e
        print('FP32',seed,flush=True)
    write_csv('adaptive_runs.csv',rows);write_csv('adaptive_history.csv',hist);write_csv('adaptive_events.csv',events)
    summary=[]
    for p,task,modes in [('float16','S',MODES),('float16','I',MODES),('float32','S',('low','adapt_update'))]:
      for mode in modes:
        a=[r for r in rows if r['precision']==p and r['task']==task and r['mode']==mode]
        row=dict(precision=p,task=task,mode=mode,n=len(a),passed=sum(r['passed'] for r in a),invalid=sum(r['invalid'] for r in a))
        for name,vals in [('normal_nmse',[max(r['normal1'],r['normal2']) for r in a]),('fp32_nmse',[max(r['fp32_1'],r['fp32_2']) for r in a]),('fp64_nmse',[max(r['fp64_1'],r['fp64_2']) for r in a]),('first_censored',[r['first'] if r['first']!=-1 else 130 for r in a]),('seconds',[r['seconds'] for r in a]),('detector_seconds',[r['detector_seconds'] for r in a]),('recalc_seconds',[r['recalc_seconds'] for r in a]),('high_attempts',[r['high_attempts'] for r in a]),('high_state_steps',[r['high_state_steps'] for r in a]),('diagnostic_state_steps',[r['diagnostic_state_steps'] for r in a])]:
          for key,f in [('min',np.min),('median',np.median),('max',np.max)]:row[name+'_'+key]=float(f(vals))
        summary.append(row)
    write_csv('adaptive_summary.csv',summary)
    json.dump(dict(witness_error=witness_err,wall_seconds=time.perf_counter()-start,numpy=np.__version__,clock='unmeasured',threshold=threshold,T=T,batch=B),open('adaptive_environment.json','w'),indent=2)
if __name__=='__main__':main()

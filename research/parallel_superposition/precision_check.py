import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import csv, time, json, platform
from pathlib import Path
import numpy as np
from signal_check import core, data, constructed
DTYPES={'FP64':(np.float64,np.float64),'FP32':(np.float32,np.float32),'FP16':(np.float16,np.float16),'W16_H32':(np.float16,np.float32)}
TIMES=[1,2,3,6,12,24,48,120]
def rollout(x,w,T):
    return core.rollout(x,w,T,True)
def rms(x): return float(np.sqrt(np.mean(np.square(x),dtype=np.longdouble)))
def diff(a,b): return rms(a.astype(np.longdouble)-b.astype(np.longdouble))
def score(o,y,sd):return float(np.mean(((o.astype(np.longdouble)-y)/sd)**2))
def save(p,rows):
    with open(p,'w') as f:
        a=csv.DictWriter(f,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)

def evaluate(x,w,seed,task,y=None,sd=None):
    ref,hr,_=rollout(x.astype(np.longdouble),w.astype(np.longdouble),120)
    rows=[]; exact=[]
    for mode,(wd,hd) in DTYPES.items():
        xq=x.astype(hd);wq=w.astype(wd)
        o,h,_=rollout(xq,wq.astype(hd),120)
        assert all(a.dtype==np.dtype(hd) for a in h)
        assert o.dtype==np.result_type(hd,np.float64)
        qo,qh,_=rollout(xq.astype(np.longdouble),wq.astype(np.longdouble),120)
        for t in TIMES:
            v,rv,qv=o[:,t-1],ref[:,t-1],qo[:,t-1]
            row=dict(task=task,seed=seed,mode=mode,t=t,state_dtype=str(h[t].dtype),readout_dtype=str(o.dtype),state_total_rms=diff(h[t],hr[t]),state_arithmetic_rms=diff(h[t],qh[t]),state_quantization_rms=diff(qh[t],hr[t]),output_total_rms=diff(v,rv),output_arithmetic_rms=diff(v,qv),output_quantization_rms=diff(qv,rv),target_nmse='',ref_target_nmse='')
            if task!=0 and t in (2,3):
                row.update(target_nmse=score(v,y[:,t-2],sd[t-2]),ref_target_nmse=score(rv,y[:,t-2],sd[t-2]))
            rows.append(row)
        if task==0:
            u=x[:,0].astype(np.longdouble)
            yy=np.zeros(o.shape,dtype=np.longdouble)
            yy[:,2::3]=u[:,None]**2
            yy[:,3::3]=u[:,None]**4
            # Calculate all phase signal errors, including initial stored signal.
            sigerr=[np.max(np.abs((s[:,2*(t%3)].astype(np.longdouble)-s[:,2*(t%3)+1].astype(np.longdouble))/2-u)) for t,s in enumerate(h)]
            err=np.abs(o.astype(np.longdouble)-yy)
            exact.append(dict(mode=mode,input_quant_max=float(sigerr[0]),signal_max_120=float(max(sigerr)),signal_max_at_120=float(sigerr[-1]),square_max=float(err[:,2::3].max()),quartic_max=float(err[:,3::3].max()),alloutput_rms=float(rms(err)),first_square_rms=float(rms(err[:,2])),last_square_rms=float(rms(err[:,119]))))
    return rows,exact
def main():
    start=time.perf_counter()
    assert np.finfo(np.longdouble).nmant>np.finfo(np.float64).nmant
    # Read ring generated and verified in previous experiment
    constructed()
    w=np.load('raw/signal_ring.npy')
    u=np.random.default_rng(12123).uniform(-.5,.5,2048)
    x=np.zeros((len(u),14));x[:,0]=u;x[:,1]=-u
    rows,ring=evaluate(x,w,12123,0)
    for seed in range(910,930):
        x=np.zeros((512,14));x[:,:3]=np.random.default_rng([seed,9301]).uniform(-.5,.5,(512,3))
        u,v=x[:,:2].T
        _,y,_,_=data(seed)
        for task in [1,3]:
            ys=np.stack([u**2,v**2 if task==1 else u**4],axis=1)
            a,_=evaluate(x,np.load(f'raw/{seed}_{task}_GN.npy'),seed,task,ys,y[:2048,[0,task]].std(0))
            rows+=a
        print(seed,flush=True)
    save('precision_runs.csv',rows);save('precision_ring.csv',ring)
    summary=[]
    for task in (1,3):
        for mode in DTYPES:
            for t in TIMES:
                a=[r for r in rows if r['task']==task and r['mode']==mode and r['t']==t]
                row=dict(task=task,mode=mode,t=t,n=len(a),target_pass=sum(float(r['target_nmse'])<=.01 for r in a) if t in (2,3) else '')
                for k in ['state_total_rms','state_arithmetic_rms','state_quantization_rms','output_total_rms','output_arithmetic_rms','output_quantization_rms','target_nmse']:
                    vals=np.array([r[k] for r in a if r[k]!=''],float)
                    for name,func in [('min',np.min),('median',np.median),('max',np.max)]:row[k+'_'+name]=float(func(vals)) if len(vals) else ''
                summary.append(row)
    save('precision_summary.csv',summary)
    json.dump(dict(cpu='AMD EPYC 9V74 (previous proc/cpuinfo)',numpy=np.__version__,longdouble_sig_bits=int(np.finfo(np.longdouble).nmant+1),fp64_sig_bits=53,threads=1,seconds=time.perf_counter()-start,clock='unmeasured'),open('precision_environment.json','w'),indent=2)
if __name__=='__main__':main()

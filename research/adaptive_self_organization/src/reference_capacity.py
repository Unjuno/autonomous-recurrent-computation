"""Fixed Chebyshev feature reference; not an ARC capacity or sharing theorem."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,hashlib,csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent.parent
FAMILIES=('polynomial','nonpolynomial','recurrent','mixed')

def independent_targets(raw,family):
    u,v=raw.T
    old,current=.5*v,.5*u
    values=[]
    for i in range(6):
        nxt=.7*current+.2*old+.2*current*old
        old,current=current,nxt;values.append(current)
    if family=='polynomial':out=[.5*u*u,.5*u*v,.5*u*u*u]
    elif family=='nonpolynomial':out=[.5*np.sin(np.pi*u),.5*np.abs(v),.5*u/(1+v*v)]
    elif family=='recurrent':out=[values[1],values[3],values[5]]
    elif family=='mixed':out=[.5*u*u,.5*np.sin(np.pi*u),values[5]]
    else:raise ValueError(family)
    return np.column_stack(out)

def run():
    threadpool_limits(1)
    out=ROOT/'experiments/phase_00_validation';out.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'configs/phase1_v1.json').read_text())
    start=time.perf_counter();cpu=time.process_time()
    raw=np.random.default_rng(config['data_seeds']['explore']).uniform(-1,1,(4608,2))
    datasets={'train':raw[:2048],'validation':raw[2048:2560],'test':raw[2560:]}
    # Fixed degree chosen before observing student outcomes, no task-specific search.
    degree=24;indices=np.array([(i,j) for i in range(degree+1) for j in range(degree+1-i)])
    features={s:np.polynomial.chebyshev.chebvander(x[:,0],degree)[:,indices[:,0]]*np.polynomial.chebyshev.chebvander(x[:,1],degree)[:,indices[:,1]] for s,x in datasets.items()}
    ys={s:np.column_stack([independent_targets(x,f) for f in FAMILIES]) for s,x in datasets.items()}
    coef,_,rank,singular=np.linalg.lstsq(features['train'],ys['train'],rcond=1e-12)
    variance=ys['train'].var(axis=0);rows=[]
    for split in ('train','validation','test'):
        nmse=np.mean((features[split]@coef-ys[split])**2,axis=0)/variance
        for fidx,family in enumerate(FAMILIES):
            for j in range(3):
                rows.append({'family':family,'split':split,'output_index':j,'nmse':float(nmse[3*fidx+j]),'criterion':.001,'status':'PASS' if nmse[3*fidx+j]<=.001 else 'FAIL'})
    with (out/'reference_capacity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/'reference_capacity.npz',coefficients=coef,feature_indices=indices,singular_values=singular,train_raw=datasets['train'],validation_raw=datasets['validation'],test_raw=datasets['test'])
    result={'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL','method':'fixed total-degree24 bivariate Chebyshev features with a least-squares linear output','feature_count':len(indices),'joint_outputs':12,'rank':int(rank),'training_examples':2048,'precision':'float64','condition_number':float(singular[0]/singular[-1]),'max_test_nmse':max(r['nmse'] for r in rows if r['split']=='test'),'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,'reference_fits':1,'student_learning_runs':0,'claim_scope':'Observed input-output approximation; not an exact finite-width ARC realization or causal sharing proof','data_seed':config['data_seeds']['explore'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'config_sha256':hashlib.sha256((ROOT/'configs/phase1_v1.json').read_bytes()).hexdigest()}
    (out/'reference_capacity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__':raise SystemExit(run())

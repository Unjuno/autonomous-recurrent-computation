"""Post-hoc diagnostic; no intervention is used during training or deployment."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import csv
import numpy as np
from train import core,inputs,save
from folding import example

def probe(w,x,sign):
    # Compare with the analytic witness, holding everything except the port fixed.
    # A cyclic shift avoids self-matches. Inputs are sampled IID.
    _,hs,_=core.rollout(inputs(x,len(w)),w,2,keep=True)
    h=hs[2]
    donor=np.roll(h,1,axis=0)
    ordinary=core.rollout(h,w,2)
    swapped=h.copy()
    swapped[:,12:14]=donor[:,12:14]
    delta=core.rollout(swapped,w,2)-ordinary
    expected=np.roll(x**4,1)-x**4
    energy=expected@expected
    return dict(transfer=(expected@delta[:,1])/energy,
                relative_error=np.sum((delta[:,1]-expected)**2)/energy,
                relative_change3=np.sum(delta[:,0]**2)/energy,
                relative_change4=np.sum(delta[:,1]**2)/energy,
                max_abs=np.max(abs(delta[:,1]-expected)))

def main():
    rows=[]
    for row in csv.DictReader(open('runs_gn.csv')):
        if row['method']!='GN':
            continue
        key='_'.join(row[k] for k in ('method','split','N','seed','sign'))
        d=np.load('raw/'+key+'.npz')
        s=int(row['sign'])
        for model,w in [('analytic',example(1,1,s,width=int(row['N']))),('learned',d['w'])]:
            p=probe(w,d['test'],s)
            if model=='analytic':
                assert max(p['max_abs'],p['relative_change3'])<1e-11
            rows.append(dict(model=model,split=row['split'],N=len(w),seed=row['seed'],sign=s,**p))
    save('intervention.csv',rows)

if __name__=='__main__':
    main()

"""Independent floating-point checks of the constructive coefficient formulas."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,csv
ROOT=Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(20261215);rows=[]
    for d in (12,26,54,110,222):
        u=rng.normal(size=d);z=rng.normal(size=(d,d));v=(z+z.T)/2
        db=2*u-v@np.ones(d);da=(v-np.diag(db))/2
        ec=float(np.max(np.abs(da.T@np.ones(d)+db-u)))
        eh=float(np.max(np.abs(da.T+da+np.diag(db)-v)))
        rows.append(dict(check='explicit_differential_inverse',d=d,T=2,max_abs_error=max(ec,eh),pass_check=max(ec,eh)<1e-10))
    rng=np.random.default_rng(20261215);n,d=14,2;w=rng.normal(0,.07,(n,n))
    e=np.eye(n)[:,:d];r=np.zeros(n);r[12]=np.sqrt(.5);r[13]=-np.sqrt(.5)
    # Full polynomial coefficient dictionaries, independent of the Hessian formula.
    polys=[{} for i in range(n)];polys[0][(1,0)]=1.;polys[1][(0,1)]=1.
    for t in range(1,5):
        new=[]
        for i in range(n):
            z={}
            for j,poly in enumerate(polys):
                for exponent,c in poly.items():z[exponent]=z.get(exponent,0)+w[i,j]*c
            h=z.copy()
            for a,ca in z.items():
                for b,cb in z.items():
                    exponent=(a[0]+b[0],a[1]+b[1]);h[exponent]=h.get(exponent,0)+.5*ca*cb
            new.append(h)
        polys=new
        c={key:(polys[12].get(key,0)-polys[13].get(key,0))*np.sqrt(.5) for key in set(polys[12])|set(polys[13])}
        h1=np.array([[2*c.get((2,0),0),c.get((1,1),0)],[c.get((1,1),0),2*c.get((0,2),0)]])
        h2=np.zeros((d,d))
        for s in range(1,t+1):
            aa=np.linalg.matrix_power(w,s)@e;v=np.linalg.matrix_power(w,t-s).T@r
            h2+=aa.T@np.diag(v)@aa
        err=float(np.max(np.abs(h1-h2)))
        rows.append(dict(check='Hessian_vs_full_polynomial_convolution',d=d,T=t,max_abs_error=err,pass_check=err<1e-12))
    with (ROOT/'coefficient_checks.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    assert all(x['pass_check'] for x in rows)
    print(rows)

if __name__=='__main__':main()

from adaptive_precision import *
def independent(x,w,dtype):
    a=x.astype(dtype);wt=w.T.astype(dtype)
    for _ in range(T):
        z=np.matmul(a,wt)
        lo=-1+.625/(1+.8*np.maximum(-.5-z,0))
        hi=1-.375/(1+4*np.maximum(z-.5,0))
        a=np.where(z<-.5,lo,np.where(z>.5,hi,z+.5*z**2))
        if _==T-2:b=((a[:,12]-a[:,13])/np.sqrt(dtype(2))).astype(np.float64)
    return np.stack([b,((a[:,12]-a[:,13])/np.sqrt(dtype(2))).astype(np.float64)],1)
def main():
    x,y,_,_=setup(80001,'S')
    rng=np.random.default_rng(80001);w=rng.normal(0,.1,(N,N));sd=y[:2048].std(0)
    p,hs,ds,dt,last=trace(x[:4],w,np.float64,range(T))
    J=jac(hs,ds,dt,w,sd);mx=0.
    for i in rng.choice(N*N,10,replace=False):
        a=w.copy().ravel();b=a.copy();a[i]+=1e-5;b[i]-=1e-5
        central=((trace(x[:4],a.reshape(N,N),np.float64,range(T),False)-trace(x[:4],b.reshape(N,N),np.float64,range(T),False))/sd/2e-5).T.ravel()
        mx=max(mx,float(max(abs(central-J[:,i]))))
    assert mx<=1e-6
    rows=list(csv.DictReader(open('adaptive_runs.csv')));mx_ind=0;ok=0
    for r in rows:
        seed=int(r['seed']);task=r['task'];key=f"{r['precision']}_{task}_{seed}_{r['mode']}"
        w=np.load('raw/adaptive_'+key+'.npy');x,y,_,_=setup(seed,task);sd=y[:2048].std(0)
        d=np.float16 if r['precision']=='float16' else np.float32
        nm=np.mean(((independent(x[2560:],w,d)-y[2560:])/sd)**2,axis=0)
        diff=float(max(abs(nm-np.array([float(r['normal1']),float(r['normal2'])]))));mx_ind=max(mx_ind,diff)
        ok+=int(diff<=1e-12)
    json.dump(dict(high_jacobian_max_abs_error=mx,independent_activation_matches=ok,n=len(rows),independent_nmse_max_abs_difference=mx_ind),open('adaptive_numeric.json','w'),indent=2)
    assert ok==len(rows)
    print('numeric verified',mx,mx_ind,ok)
if __name__=='__main__':main()

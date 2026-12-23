from adaptive_numeric import *
rng=np.random.default_rng(90019);out={}
for task in TASKS:
    x,y,_,_=setup(80001,task);sd=y[:2048].std(0)
    base=np.load('raw/signal_ring.npy') if task=='S' else independent_witness()
    w=base+.001*rng.normal(size=base.shape)
    p,h,d,dt,_=trace(x[:4],w,np.float64,range(T))
    J=jac(h,d,dt,w,sd)
    ids=np.union1d(np.flatnonzero(base),rng.choice(N*N,10,replace=False))
    fd=[]
    for i in ids:
        a=w.copy().ravel();b=a.copy();a[i]+=1e-6;b[i]-=1e-6
        central=((independent(x[:4],a.reshape(N,N),np.float64)-independent(x[:4],b.reshape(N,N),np.float64))/sd/2e-6).T.ravel()
        fd.append(central)
    D=np.stack(fd,axis=1);E=D-J[:,ids]
    res=dict(tested_columns=len(ids),max_norm=float(np.linalg.norm(D,axis=0).max()),max_abs=float(abs(E).max()),relative=float(np.linalg.norm(E)/np.linalg.norm(D)))
    assert res['max_norm']>.1 and res['max_abs']<1e-4 and res['relative']<1e-5,res
    out[task]=res
print(out)
json.dump(out,open('adaptive_nontrivial_gradient.json','w'),indent=2)

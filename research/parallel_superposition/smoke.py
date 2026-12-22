"""FP32/64 backend check and deterministic multi-seed SGD checkpoint."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from arc import core

def phi(z):
    a=xp.maximum(-.5-z,0)*.8+1
    b=xp.maximum(z-.5,0)*4+1
    def select(l,m,r):
        return xp.where(z<-.5,l,xp.where(z>.5,r,m))
    return select(-1+.625/a,z*(1+.5*z),1-.375/b),select(.5/a**2,1+z,1.5/b**2)

def step(x,w,y):
    hs,ds=[x],[]
    for _ in range(3):
        h,d=phi(hs[-1]@w.swapaxes(-1,-2))
        hs.append(h)
        ds.append(d)
    h=xp.stack(hs,axis=1)
    p=(h[:,1:,:,12]-h[:,1:,:,13])/2**.5
    g=xp.zeros_like(w)
    adj=xp.zeros_like(x)
    for t in (2,1,0):
        if t:
            e=(p[:,t]-y[:,:,t-1])/(x.shape[1]*2**.5)
            adj[:,:,12]+=e
            adj[:,:,13]-=e
        z=adj*ds[t]
        g+=z.swapaxes(1,2)@hs[t]
        adj=z@w
    return h,xp.stack(ds,1),p,g

def check(dtype,tol):
    rng=np.random.default_rng(8)
    x=rng.uniform(-.5,.5,(7,14))
    w=rng.normal(0,.12,(14,14))
    y=rng.uniform(-.5,.5,(7,2))
    p,h,d=core.rollout(x,w,3,True)
    def loss(a):
        return core.loss_grad(x,y,a,3,[1,2],np.ones(2))
    g=loss(w)[1]
    z=np.array([-8,-.5001,-.5,-.4999,0,.4999,.5,.5001,8])
    got=[a[0] for a in step(*[xp.asarray(a[None],dtype=dtype) for a in (x,w,y)])]
    got.extend(phi(xp.asarray(z,dtype=dtype)))
    ref=[h,d,p.T,g,*core.activation(z)]
    err=[float(np.max(abs(host(a)-b))) for a,b in zip(got,ref)]
    if not max(err)<=tol or not np.isfinite(err).all():
        raise ArithmeticError(err)
    if dtype=='float64':
        fd=[]
        for i in np.ndindex(w.shape):
            a=np.zeros_like(w)
            a[i]=1e-5
            fd.append(abs((loss(w+a)[0]-loss(w-a)[0])/2e-5-g[i]))
        assert max(fd)<=1e-8
        err.append(float(max(fd)))
    return err

if __name__=='__main__':
    import os
    managed=len(sys.argv)==1
    out=Path(os.environ['GPU_CONTROL_OUTPUT_DIR'] if managed else sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    xp=np
    host=np.asarray
    report={'device':'cpu'}
    if managed or '--cuda' in sys.argv:
        import cupy as xp
        host=xp.asnumpy
        report['device']=xp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    for dtype,tol in [('float64',1e-10),('float32',2e-6)]:
        report[dtype]=check(dtype,tol)
    rng=np.random.default_rng(35)
    x=xp.asarray(rng.uniform(-.5,.5,(3,32,14)))
    y=x[:,:,:2]**2
    path=out/'checkpoints'/'checkpoint.npz'
    path.parent.mkdir(exist_ok=True)
    w=xp.asarray(rng.normal(0,.12,(3,14,14)))
    begin=0
    if path.exists():
        with np.load(path) as f:
            begin=int(f['step'])
            w=xp.asarray(f['w'])
    for k in range(begin,20):
        w-=.001*step(x,w,y)[-1]
        if (k+1)%5==0:
            np.savez(out/'partial.npz',w=host(w),step=k+1)
            (out/'partial.npz').replace(path)
    if xp!=np:
        xp.cuda.Stream.null.synchronize()
        report.update(tensor=str(w.device),cuda=xp.cuda.runtime.runtimeGetVersion(),allocated=xp.get_default_memory_pool().used_bytes())
    report.update(seconds=time.perf_counter()-start,begin=begin,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(report)
    (out/'metrics.json').write_text(json.dumps(report))

import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
import numpy as np,time,csv,sys,base64,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from arc.core import activation
r=np.eye(14)[12:14].T@np.array([1.,-1.])/np.sqrt(2)
def model(w,x,n):
    a=x; hist=[];p=[]
    for i in range(n):
        b,d=activation(a@w.T)
        hist.append((a,d));a=b;p.append(a@r)
    return np.stack(p,1),hist
def loss(w,x,y,m):
    p,h=model(w,x,16)
    e=p-y
    if m==1:e[:,~np.isin(np.arange(16),[1,3,9,15])]=0;e*=2
    L=np.mean(e**2);g=e*(2 if m==1 else 1)
    if m==3:
        f=lambda a:np.fft.fft(a,norm='ortho')
        z=f(p);q=abs(z)-abs(f(y))
        L+=np.mean(q*q)
        g+=np.fft.ifft(q*z/np.maximum(abs(z),1e-30),norm='ortho').real
    if m==4:
        q=e-np.roll(e,1,0)
        L+=.5*np.mean(q*q);g+=.5*(q-np.roll(q,-1,0))
    v=0;G=0
    for t in reversed(range(16)):
        a,d=h[t];u=(v+g[:,t,None]*r)*d
        G+=u.T@a;v=u@w
    return L,G*2/e.size
def data(s):
    rng=np.random.default_rng(s)
    x=np.zeros((3072,14));x[:,:2]=rng.uniform(-.35,.35,(3072,2))
    t=np.arange(1,33);a=t*np.pi/4
    y=x[:,:2]@np.array([np.cos(a),-np.sin(a)])*.98**t
    return x,y,rng.normal(size=(14,14))/np.sqrt(14),rng.integers(1024,size=(800,32))
if __name__=='__main__':
    archive={}
    with open('control.csv','w') as f:
        c=csv.writer(f);c.writerow('seed mode observed future seconds grad_abs'.split())
        for s in range(6101,6106):
            x,y,w0,b=data(s)
            for m in [1]:
                w=w0.copy();a=v=0;history=[]
                fn=lambda w:loss(w,x[:32],y[:32,:16],m)
                D=np.random.default_rng(s+99).normal(size=w.shape)/14
                err=abs((fn(w+1e-6*D)[0]-fn(w-1e-6*D)[0])/2e-6-(fn(w)[1]*D).sum())
                assert err<1e-6,err
                start=time.perf_counter()
                for i,j in enumerate(b,1):
                    L,g=loss(w,x[j],y[j,:16],m);history.append(L)
                    g/=max(1,np.linalg.norm(g))
                    a=.9*a+.1*g;v=.999*v+.001*g*g
                    w-=.003*(a/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
                sec=time.perf_counter()-start
                p=model(w,x[1024:],32)[0]
                score=lambda j:np.mean((p[:,j]-y[1024:,j])**2)/np.var(y[:1024,j])
                c.writerow([s,m,score(slice(16)),score(slice(16,32)),sec,err]);f.flush()
                archive[f'w{s}_{m}']=w;archive[f'l{s}_{m}']=history
    z=io.BytesIO();np.savez_compressed(z,**archive)
    Path('control.b64').write_text(base64.b64encode(z.getvalue()).decode())

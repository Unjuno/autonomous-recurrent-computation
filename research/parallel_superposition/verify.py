import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, csv, hashlib,sys
sys.path.insert(0,'../shared_io_folding')
from folding import example

def act(x):
    return np.where(x<-.5,.625/(1+.8*np.maximum(0,-x-.5))-1,
                    np.where(x>.5,1-.375/(1+4*np.maximum(0,x-.5)),x*(1+x/2)))

def sim(x,w,edges=(),allsteps=False,swap=None):
    out=[]
    for k,a in enumerate(np.broadcast_to(w,(3,14,14))):
        a=a.copy()
        if not k or allsteps:
            for i,j in edges:
                a[i,j]=0
        x=act(x@a.T)
        if not k and swap is not None:
            x[:,swap]=np.roll(x[:,swap],1)
        if k:
            out.append((x[:,12]-x[:,13])/np.sqrt(2))
    return np.stack(out,1)

def witness(task,duplicate=False):
    w=np.zeros((14,14))
    w[3,0],w[4,0]=1,-1
    w[12,3:5]=1/np.sqrt(2)
    w[5:7,0 if task==3 else 1]=[1,-1]
    if task==4:
        w[5,0],w[6,0]=1,-1
        w[5:7]/=2
        w[7:9,:2]=[[.5,-.5],[-.5,.5]]
        w[9,5:9]=[1,1,-1,-1]
    elif task==3:
        i=5 if duplicate else 3
        w[9,i:i+2]=1
    else:
        w[9,5:7]=[.5,-.5] if task==2 else [1,1]
        if task==5:
            w[9]*=-1
            w[9,3:5]=1
    w[10]=-w[9]
    w[12,9:11]=np.array([1,1] if task==3 else [.5,-.5])/np.sqrt(2)
    w[13]=-w[12]
    return w

def rms(a):
    return np.mean(a*a,0)**.5

edges=[(i,j) for i in range(12) for j in range(3)]
with open('effects.csv','w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('seed task dst src rand_dst rand_src e2 e3 rand2 rand3 pair2 pair3 global2 global3 swap2 swap3 pass'.split())
    for row in csv.DictReader(open('runs.csv')):
        s,t,m=[row[k] for k in ('seed','task','method')]
        w=np.load(f'raw/{s}_{t}_{m}.npy')
        assert hashlib.sha256(w.tobytes()).hexdigest()==row['sha256_raw']
        x=np.zeros((4608,14))
        x[:,:3]=np.random.default_rng(int(s)).uniform(-.5,.5,(4608,3))
        u,v=x[:,:2].T
        y=np.stack([u**2,[v**2,v,u**4,u*v,u**2-v**2][int(t)-1]],1)
        sd=y[:2048].std(0)
        if s=='710':
            assert abs(sim(x,witness(int(t)))-y).max()<1e-12
        z=x[2560:]
        p=sim(z,w)
        for a,key in zip((rms((p-y[2560:])/sd))**2,['nmse2','nmse3']):
            if row[key]:
                assert np.isclose(a,float(row[key]),rtol=1e-9,atol=1e-12)
        if m!='GN':
            continue
        val=x[2048:2560]
        base=sim(val,w)
        rank=sorted(edges,key=lambda e:min(rms((sim(val,w,[e])-base)/sd)),reverse=True)
        e=rank[0]
        r=rank[np.random.default_rng([int(s),int(t)]).integers(1,len(rank))]
        def effect(*args,**kw):
            return rms((sim(z,w,*args,**kw)-p)/sd)
        a,b=effect([e]),effect([r])
        writer.writerow([s,t,*e,*r,*a,*b,*effect(rank[:2]),*effect([e],True),*effect(swap=e[0]),int(np.all((a>.1)&(a>b)))])
for duplicate in [False,True]:
    w=witness(3,duplicate)
    delta=rms(sim(z,w,[(3,0)])-sim(z,w))
    print('duplicate',duplicate,delta)
    assert (delta>1e-8).tolist()==[True,not duplicate]
x=np.zeros_like(z)
x[:,12]=z[:,0]/np.sqrt(2)
x[:,13]=-x[:,12]
for sign in [-1,1]:
    a=example(1,1,sign)
    for k,power in enumerate((1,2,4,4)):
        x1=act(x@a.T) if power==1 else act(x1@a.T)
        if power==4 and k==3:
            assert np.max(abs((x1[:,12]-x1[:,13])/np.sqrt(2)-sign*z[:,0]**4))<1e-12

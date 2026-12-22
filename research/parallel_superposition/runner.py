"""Run from this directory. State arrays use row batches."""
import sys, hashlib, csv, time
from pathlib import Path
sys.path.insert(0,str(Path('../shared_io_folding').resolve()))
from adjust import propose, core
import numpy as np

def data(seed,n=14):
    rng=np.random.default_rng(seed)
    x=np.zeros((4608,n))
    x[:,:3]=rng.uniform(-.5,.5,(len(x),3))
    u,v=x[:,:2].T
    return x,np.stack([u*u,v*v,v,u**4,u*v,u*u-v*v],1),rng.normal(size=(n,n))/np.sqrt(n),rng.integers(2048,size=(120,32))

def forward(x,w):
    h,d=[x],[]
    for a in np.broadcast_to(w,(3,len(x.T),len(x.T))):
        b,c=core.activation(h[-1]@a.T)
        h.append(b)
        d.append(c)
    return np.stack([(b[:,12]-b[:,13])/np.sqrt(2) for b in h[2:]],1),h,d

def jac(h,d,sd,cols,weights,tied=True):
    rows=[]
    for i in cols:
        q=np.zeros_like(h[0])
        q[:,12:14]=np.array([1,-1])/np.sqrt(2)/sd[i]
        j=np.zeros((len(q),3,q.shape[1],q.shape[1]))
        for k in range(i+1,-1,-1):
            z=q*d[k]
            j[:,k]=z[:,:,None]*h[k][:,None,:]
            q=z@weights[k]
        rows.append((j.sum(1) if tied else j).reshape(len(q),-1))
    return np.vstack(rows)

def fit(seed,task,method):
    x,y,w,draw=data(seed)
    y=y[:,[0,task]]
    sd=y[:2048].std(0)
    cols={'first':[0],'last':[1]}.get(method,[0,1])
    tied=method!='untied'
    if not tied:
        w=np.repeat(w[None],3,0)
    opt=core.AdamState.zeros(w)
    first=-1
    accepted=0
    start=time.perf_counter()
    def score(s):
        return np.mean(((forward(x[s],w)[0]-y[s])/sd)**2,0)[cols]
    for step,idx in enumerate(draw,1):
        weights=np.broadcast_to(w,(3,14,14))
        p,h,d=forward(x[idx],w)
        e=((p-y[idx])/sd)[:,cols].T.ravel()
        j=jac(h,d,sd,cols,weights,tied)
        if method in ('Adam','SGD'):
            g=(2*j.T@e/len(e)).reshape(w.shape)
            if method=='Adam':
                w,opt=core.adam_update(w,opt,g)
            else:
                w-=.001*g/max(1,np.linalg.norm(g))
            accepted+=1
        else:
            if step==1:
                mu=np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12)
            cand=w+propose(e,j,mu,'GN').reshape(w.shape)
            r=((forward(x[idx],cand)[0]-y[idx])/sd)[:,cols]
            if np.sum(r*r)<e@e:
                w=cand
                accepted+=1
                mu=max(1e-8,mu/2)
            else:
                mu=min(1e12,mu*4)
        if step%10==0 and max(score(slice(2048,2560)))<=.01 and first<0:
            first=step
    test=score(slice(2560,None))
    key=f'{seed}_{task}_{method}'
    np.save('raw/'+key,w)
    return [seed,task,method,first,accepted,*([test[0],''] if method=='first' else ['',test[0]] if method=='last' else test),int(max(test)<=.01),round(time.perf_counter()-start,5),hashlib.sha256(w.tobytes()).hexdigest()]

if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    with open('runs.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('seed task method first_val accepted nmse2 nmse3 passed seconds sha256_raw'.split())
        for seed in [*range(710,713),*range(810,818),*range(910,930)]:
            for task in range(1,6):
                for method in (['GN','first','last','untied','SGD','Adam'] if task==1 else ['GN']):
                    writer.writerow(fit(seed,task,method))
                    f.flush()

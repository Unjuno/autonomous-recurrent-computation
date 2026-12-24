from pilot import *
from multiprocessing import Pool
order=np.array([16,2,7,11,4,14,9,5,1,3,6,8,10,12,13,15])-1
def forward(w,x,d,n):
    w=w.astype(d);a=x.astype(d);h=[];p=[]
    for t in range(n):
        b,q=activation(a@w.T)
        h.append((a.astype(float),q.astype(float)))
        p.append((b[:,12]-b[:,13])/np.sqrt(d(2)));a=b
    return np.array(p,float).T,h,w.astype(float)
def fit(job):
    s,k,bits,mode=job
    x,y,w,b=data(s);d=np.dtype('float'+str(bits)).type
    target=y.astype(d).astype(float) if mode=='round' else y
    mask=np.zeros(16);mask[order[:k]]=1
    A=V=0;hist=[];start=time.perf_counter()
    for i,j in enumerate(b,1):
        p,h,W=forward(w,x[j],np.float64 if mode=='cast' else d,16)
        e=(p-target[j,:16])*mask
        hist.append((e*e).sum()/(32*k))
        v=G=0
        for t in range(15,-1,-1):
            a,q=h[t];u=(v+e[:,t,None]*r)*q
            G+=u.T@a;v=u@W
        G*=2/(32*k);G/=max(1,np.linalg.norm(G))
        A=.9*A+.1*G;V=.999*V+.001*G**2
        w-=.003*(A/(1-.9**i))/(np.sqrt(V/(1-.999**i))+1e-8)
    sec=time.perf_counter()-start
    p=forward(w,x[1024:],d,32)[0]
    def score(idx):
        return np.mean((p[:,idx]-y[1024:,idx])**2)/y[:1024,idx].var()
    l=score(slice(16));f=score(slice(16,32))
    missing=score(order[k:]) if k<16 else ''
    np.savez('_%s_%s_%s_%s.npz'%job,w=w,h=hist)
    return [*job,l,f,missing,int(l<=.01 and f<=.01),sec]
def run(seeds,ks,name):
    jobs=[(s,k,d,m) for s in seeds for k in ks for d in (16,32) for m in (['sync','round','cast'] if k==16 else ['sync'])]
    with Pool(4) as pool,open(name+'.csv','w') as f:
        c=csv.writer(f);c.writerow('seed k bits mode early future hidden pass seconds'.split())
        for row in pool.imap(fit,jobs):c.writerow(row);f.flush()
if __name__=='__main__':
    run(range(7101,7106),range(1,17),'explore')
    rows=list(csv.DictReader(open('explore.csv')))
    ok=[k for k in range(1,17) if all(sum(int(a['pass']) for a in rows if a['mode']=='sync' and int(a['k'])==k and int(a['bits'])==d)>=4 for d in [16,32])]
    run(range(7201,7209),sorted({16,min(ok),max(1,min(ok)-1)}) if ok else [16],'confirm')

from pilot import *
A=[]
for file,fit in [('runs','fits'),('control','control')]:
    z=np.load(io.BytesIO(base64.b64decode(Path(fit+'.b64').read_text())))
    rows=np.loadtxt(file+'.csv',skiprows=1,delimiter=',')
    for s,m,u,v,sec,g in rows:
        x,y,_,_=data(int(s));w=z[f'w{int(s)}_{int(m)}']
        a=x[1024:].T;obs=[]
        for t in range(32):
            b=w@a
            a=np.select([b<-.5,b>.5],[-1+.625/(.6-.8*b),1-.375/(4*b-1)],b*(1+b/2))
            obs.append((a[12]-a[13])/np.sqrt(2))
        e=(np.array(obs).T-y[1024:]).reshape(-1,2,16)
        score=(e**2).mean((0,2))/y[:1024].reshape(-1,2,16).var((0,2))
        assert np.max(abs(score-[u,v]))<1e-9
    for m in np.unique(rows[:,1]):A.append(rows[rows[:,1]==m,2:])
A=np.array(A)
for j,a in enumerate(A):
    print(j+1,*['%.5g[%.5g,%.5g]'%(np.median(q),min(q),max(q)) for q in a.T],sum(a[:,1]<=.01))
    for k in [0,1,4]:
        q=a[:,1]/A[k,:,1];print('vs',k+1,np.median(q),sum(q<1))

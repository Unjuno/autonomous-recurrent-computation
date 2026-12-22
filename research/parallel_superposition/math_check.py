from runner import np,core,data,jac,forward,propose
x,_,w,_=data(710)
x=x[:32]
p,h,d=forward(x,w)
j=jac(h,d,np.ones(2),[0,1],np.repeat(w[None],3,0))
def jvp(a):
    v=np.zeros_like(x)
    ys=[]
    for t in range(3):
        v=(v@w.T+h[t]@a.T)*d[t]
        if t:
            ys.append((v[:,12]-v[:,13])/np.sqrt(2))
    return np.concatenate(ys)
def vjp(v):
    return core.loss_grad(x,p-32*v.reshape(2,32).T,w,3,[1,2],np.ones(2))[1]
r=p.T.ravel()
assert np.max(abs(vjp(r).ravel()-j.T@r))<1e-12
assert np.max(abs(jvp(w)-j@w.ravel()))<1e-12
mu=.1
a=np.zeros_like(r)
b=r.copy()
q=b.copy()
for k in range(128):
    v=jvp(vjp(q))+mu*q
    alpha=(b@b)/(q@v)
    a+=alpha*q
    c=b-alpha*v
    if np.linalg.norm(c)<1e-11:
        break
    q=c+(c@c)/(b@b)*q
    b=c
err=np.max(abs(-vjp(a).ravel()-propose(r,j,mu,'GN')))
print('dual CG iterations, absolute error',k+1,err)
assert err<1e-9
assert np.max(abs(sum(x[:,i,None]*w[:,i] for i in range(14))-x@w.T))<1e-14
u,v=x[:,:2].T/2
f=lambda a:core.activation(a)[0]
assert np.max(abs(f(u+v)-f(u)-f(v)-u*v))<1e-14
assert f(1)-2*f(.5)==-.375
x[:,1:]=0
for active in (0,1):
    a=np.zeros_like(w)
    a[3,0]=active
    b=np.zeros_like(w)
    b[12:14,3]=np.array([1,-1])/np.sqrt(2)
    pred=core.rollout(x,a+1e-4*b,2)
    assert np.max(abs(pred[:,0]))==0
    assert np.max(abs(pred[:,1]/1e-4-active*f(x[:,0])))<1e-12
print('column, interaction and equal-output witness passed')

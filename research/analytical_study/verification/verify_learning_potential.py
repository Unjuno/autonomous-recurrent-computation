"""Selected LP regression checks, not empirical learning guarantees."""
import math,json,itertools
from verify_core import phi,dp,scalar,forward,output
def run():
    R={}
    def check(k,e,tol=1e-10):
        R[k]=dict(count=len(e),max_error=max(e),tolerance=tol,passed=all(math.isfinite(v) and v<=tol for v in e))
    grid=[i/40 for i in range(-20,21)]
    check('LP-01',[abs((phi(a)-phi(a))**2/4) for a in grid])
    e=[]
    for a,b in itertools.product(grid,repeat=2):
        loss=(phi(a)-phi(b))**2/4
        e.append(max(0,(a-b)**2/16-loss,loss-9*(a-b)**2/16))
    check('LP-02',e)
    check('LP-05',[abs(phi(.25*u)-phi(.25*v)) for u,v in [(0,0),(1,1)]])
    e=[]
    for T in range(1,11):
        vals=[math.prod(bits)*(bits[0]-.5) for bits in itertools.product((0,1),repeat=T)]
        p=2**(-T); mean=sum(vals)/len(vals)
        e.append(abs(mean-p/2)); e.append(abs(sum((v-mean)**2 for v in vals)/len(vals)-p*(1-p)/4))
    check('LP-06',e)
    check('LP-07',[max(0,(1-p)**math.ceil(math.log(d)/math.log1p(-p))-d) for p,d in itertools.product((.01,.1,.5,.9),(.001,.01,.1))])
    z=(11+math.sqrt(33))/32; w=z/phi(z)
    check('LP-08',[abs(phi(w*phi(z))-phi(z)),abs(w*dp(z)-1)])
    e=[]
    for a,b in itertools.product((.01,.1,.5),repeat=2):
        h=1e-5
        f=lambda a,b:phi(b*phi(a/4))/math.sqrt(2)
        e.extend([abs((f(a+h,b)-f(a-h,b))/(2*h)-dp(b*phi(a/4))*b*dp(a/4)/(4*math.sqrt(2))),abs((f(a,b+h)-f(a,b-h))/(2*h)-dp(b*phi(a/4))*phi(a/4)/math.sqrt(2))])
    check('LP-09',e)
    W=[[0.]*14 for _ in range(14)]; W[12][0]=.25; W[13][0]=-.25
    V=[r[:] for r in W]; V[12][1]=.25; V[13][1]=-.25
    x=[1.]+[0.]*13
    check('LP-10',[abs(a-b) for h,g in zip(forward(W,x,8)[0],forward(V,x,8)[0]) for a,b in zip(h,g)])
    c=[0.,0.]; target=[.75,-.5]; e=[]
    for k in range(1,15):
        c=[a-.5*(a-b) for a,b in zip(c,target)]
        e.extend(abs(a-(1-2**(-k))*b) for a,b in zip(c,target))
    check('LP-11',e)
    e=[]
    for p in [i/100 for i in range(1,100)]:
        for b in (0,p,1-p,1):
            a=(1-b)*(1-p); c=b*p; m=p*a+(1-p)*c
            e.extend([abs(m-p*(1-p)),abs(p*(a-m)**2+(1-p)*(c-m)**2-p*(1-p)*(1-p-b)**2)])
    check('LP-13',e)
    W=[[.03*math.sin(i*14+j) for j in range(14)] for i in range(14)]
    V=[r+[0.]*14 for r in W]+[[0.]*28 for _ in range(14)]
    x=[.2*math.cos(i) for i in range(14)]
    check('LP-14',[abs(output(W,x,T)-output(V,x+[0.]*14,T)) for T in (1,2,4,8)])
    check('LP-15',[max(0,1-sum(ds)-math.prod(1-d for d in ds)) for ds in itertools.product([i/10 for i in range(11)],repeat=3)])
    return dict(results=R,passed=all(v['passed'] for v in R.values()))
if __name__=='__main__':
    r=run();print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 1)

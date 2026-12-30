"""Selected VII–IX regression checks; not a training benchmark."""
import math,json,itertools
from verify_core import phi,dp,forward,output,gradient,scalar

def run():
    R={}
    def check(id,e,tol=1e-10):
        R[id]=dict(count=len(e),max_error=max(e),passed=all(math.isfinite(v) and v<=tol for v in e),tolerance=tol)
    def zero(n=14): return [[0.]*n for _ in range(n)]
    def E(u): return [phi(u),phi(-u)]
    def D(h): return (h[0]-h[1])/2
    grid=[i/20 for i in range(-10,11)]
    W=zero(); W[12][0]=.4
    check('VII-01',[abs(output(W,[u,v]+[0.]*12,1)-output(W,[u,0]+[0.]*12,1)) for u,v in itertools.product(grid,repeat=2)])
    W=zero(); W[0][:3]=[.3,.2,-.2]; W[1][:3]=W[2][:3]=[.1,.2,.3]
    check('VII-02',[max(abs(h[1]-h[2]),abs(h[0]-phi(.3*u))) for u,v in itertools.product(grid,repeat=2) for h in [forward(W,[u,v,v]+[0.]*11,1)[0][-1]]])
    e=[]
    for u,v in itertools.product(grid,repeat=2):
        a,b=u,v; c,d=u,v; bound=0.
        for _ in range(8):
            a,b=phi(.2*a+.1*b),phi(.1*a+.2*b)
            c,d=phi(.2*c),phi(.2*d)
            bound=.45*bound+.15
            e.append(max(0,abs(a-c)-bound,abs(b-d)-bound))
    check('VII-03',e)
    # Same physical square pair, repeated invocations with different initial values.
    W=zero(); W[12][12]=W[12][13]=1; W[13][12]=W[13][13]=-1
    check('VII-04',[abs(D(forward(W,[0.]*12+E(u),1)[0][-1][12:])-u*u) for u in grid])
    def mul(u,v): return sum(E((u+v)/2))-sum(E((u-v)/2))
    check('VII-05',[abs(mul(mul(a,b),mul(c,d))-a*b*c*d) for a,b,c,d in itertools.product((-.5,.25,.5),repeat=4)])
    check('VII-06',[float((x*x-b*x*x-b*x,(x*x+x)/2)!=(y,c)) for x,b,y,c in [(1,0,1,1),(1,1,-1,1),(-1,1,1,0)]],0)
    check('VIII-01',[abs((phi(h)**2+phi(-h)**2)/(4*h*h)-.5) for h in (1e-5,1e-6)],1e-9)
    e=[]
    for T in (1,2,4,8):
        for k in range(1,9):
            W=[[.04*math.sin(k+i*14+j) for j in range(14)] for i in range(14)]
            x=[.2*math.cos(k+i) for i in range(14)]
            g=gradient(W,x,T); h=1e-5
            W[12][0]+=h; a=output(W,x,T); W[12][0]-=2*h; b=output(W,x,T)
            e.append(abs(g[12][0]-(a-b)/(2*h)))
    check('VIII-02',e,1e-8)
    check('VIII-03',[abs(scalar(0,T)[1]) for T in (2,4,8,16)],0)
    s=.25; a=s*dp(s)/phi(s)
    def f(v): return phi((1-a*v)*phi((1+v)*s))/math.sqrt(2)
    check('VIII-04',[abs((f(1e-5)-f(-1e-5))/2e-5)],1e-8)
    check('VIII-05',[abs(scalar(0,1)[1]-.25/math.sqrt(2)),abs(scalar(0,2)[1])])
    check('VIII-06',[float(scalar(1,T)[0]<=0 or scalar(0,T)[1]!=0) for T in (2,4,8)],0)
    W=zero(); W[12][0]=.3; x=[.25]+[0.]*13
    check('IX-01',[abs(output(W,x,T)-output([row+[0.]*14 for row in W]+[[0.]*28 for _ in range(14)],x+[0.]*14,T)) for T in (1,2,4)])
    W=zero(); W[12][0]=W[0][12]=1
    check('IX-02',[float((output(W,x,T)==0)!=(T%2==0)) for T in range(1,17)],0)
    # K=2 phase compilation, active blocks only.
    A=[[.2,.1],[0,.3]]; B=[[.1,0],[.2,.1]]
    C=[[0.,0.,*B[0]],[0.,0.,*B[1]],[*A[0],0.,0.],[*A[1],0.,0.]]
    h=[.25,-.25]; H=h+[0.,0.]; e=[]
    for t in range(16):
        M=(A,B)[t%2]; h=[phi(sum(a*b for a,b in zip(row,h))) for row in M]
        H=[phi(sum(a*b for a,b in zip(row,H))) for row in C]
        p=(t+1)%2; e.extend(abs(a-b) for a,b in zip(h,H[2*p:2*p+2]))
    check('IX-03',e)
    e=[]
    for P,B,S in itertools.product((196,500,1000),(196,1000,10000),(14,20,32)):
        U=min(S,math.isqrt(P),math.isqrt(B))
        best=max(t for n in range(14,U+1) for t in range(1,min(n,B//(n*n))+1))
        predicted=max(t for t in range(1,U+1) if t*max(14,t)**2<=B)
        e.append(abs(best-predicted))
    check('IX-04',e,0)
    e=[]
    for M in (10,100,10000):
        for A,G in itertools.product((.5,1,2),repeat=2):
            f=lambda x:A/math.sqrt(x)+G/math.sqrt(M/x)
            # correct stationary point for equal exponents: D=(A/G)*sqrt(M)
            d=min(M,max(1,A/G*math.sqrt(M)))
            e.extend(max(0,f(d)-f(M**(i/100))) for i in range(101))
    check('IX-05',e)
    e=[]
    for q in (1,2,4,8,16):
        mse=sum(((i+.5)/1000*2/q-1/q)**2 for i in range(1000))/1000
        e.append(abs(mse-1/(3*q*q)))
    check('IX-06',e,1e-6)
    return dict(results=R,passed=all(v['passed'] for v in R.values()))
if __name__=='__main__':
    r=run(); print(json.dumps(r,indent=2)); raise SystemExit(0 if r['passed'] else 1)

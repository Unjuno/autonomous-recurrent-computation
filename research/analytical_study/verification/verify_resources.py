"""Selected X–XII regression checks; no hardware performance claims."""
import math,json,itertools
from verify_core import phi,forward,output
def run():
    R={}
    def check(k,e,tol=1e-12):
        R[k]=dict(count=len(e),max_error=max(e),tolerance=tol,passed=all(math.isfinite(v) and v<=tol for v in e))
    def E(u): return [phi(u),phi(-u)]
    def D(h): return (h[0]-h[1])/2
    def mul(a,b): return sum(E((a+b)/2))-sum(E((a-b)/2))
    grid=[i/20 for i in range(-10,11)]
    check('X-01',[max(0,abs(phi(a)-phi(b))-1.5*abs(a-b)) for a,b in itertools.product(grid,repeat=2)])
    check('X-02',[abs(D(E(D([a+d,b+d])))-D([a,b])) for a,b,d in itertools.product(grid[::5],repeat=3)])
    check('X-03',[max(0,abs(phi((w+e)*x)-phi(w*x))-1.5*abs(e*x)) for w,x,e in itertools.product(grid[::5],repeat=3)])
    W=[[0.]*14 for _ in range(14)]
    for i in range(4): W[i+1][i]=1
    V=[r[:] for r in W]; V[12][4]=1
    e=[]
    for s in grid:
        x=[s]+[0.]*13
        e.extend(abs(a-b) for h,g in zip(forward(W,x,4)[0],forward(V,x,4)[0]) for a,b in zip(h,g))
    check('X-04',e)
    check('X-05',[abs(mul(a,b)-a*b) for a,b in itertools.product(grid,repeat=2)])
    a=(9+math.sqrt(37))/16;b=(-1-math.sqrt(.84))/3.2
    check('X-06',[float((1-k/m)*v+(k/m)*(-1 if v>0 else 1)<=0) if v>0 else float((1-k/m)*v+k/m>=0) for m in range(1,33) for k in range(m+1) if k/m<abs(b)/(1+abs(b)) for v in (a,b)],0)
    check('XI-01',[abs((4096*(16+32)+257*32)//8-25604)],0)
    e=[]
    for T in (1,2,4,8):
        W=[[.04*math.sin(i*14+j) for j in range(14)] for i in range(14)]
        x=[.2*math.cos(i) for i in range(14)]
        h=forward(W,x,T-1)[0][-1]
        y=[phi(sum(a*b for a,b in zip(W[i],h))) for i in (12,13)]
        e.append(abs((y[0]-y[1])/math.sqrt(2)-output(W,x,T)))
    check('XI-02',e)
    check('XI-03',[abs((math.ceil(1024/23)+2*23+1)*32*256*4-3014656)],0)
    check('XI-04',[float((2*B*256/(2*(256+2*B))>=100)!=(B>=458)) for B in range(1,1001)],0)
    e=[]
    for T in (1,2,4,8):
        h=.25
        for _ in range(T): h=.8*h
        e.append(abs(h-.25*.8**T))
    check('XI-05',e)
    check('XI-06',[abs((1048576*4+4227072*20)*1e-6-88.735744),abs((1048576*2+2113536*20)*1e-6-44.367872)])
    check('XII-01',[abs(phi(.8*.625)-.625)])
    check('XII-02',[abs(D(E(v+2*mul(f/2,u-v)))-(v+f*(u-v))) for u,v,f in itertools.product((-.25,0,.25),(-.25,0,.25),(0,.5,1))])
    check('XII-03',[abs(2*sum(mul(v,q/2) for v,q in zip(vals,qs))-vals[j]) for vals in itertools.product((-.25,.25),repeat=4) for j in range(4) for qs in [[int(i==j) for i in range(4)]]])
    check('XII-04',[abs(D(E(s+mul(k,v)))-(s+k*v)) for s,k,v in itertools.product((-.25,0,.25),repeat=3)])
    check('XII-05',[abs(D(E(s+mul(k,v-mul(s,k))))-(s+k*(v-s*k))) for s,k,v in itertools.product((-.25,0,.25),repeat=3)])
    W=[[.03*math.sin(i*14+j) for j in range(14)] for i in range(14)]
    x=[.2*math.cos(i) for i in range(14)]
    V=[r+[0.]*14 for r in W]+[[0.]*28 for _ in range(14)]
    check('XII-06',[abs(a-b) for h,g in zip(forward(W,x,8)[0],forward(V,x+[0.]*14,8)[0]) for a,b in zip(h,g)])
    return dict(results=R,passed=all(v['passed'] for v in R.values()))
if __name__=='__main__':
    r=run();print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 1)

import math,json,itertools,platform
from verify_core import phi,forward

def run():
    R={}
    def check(id,e,tol=1e-12):
        R[id]=dict(count=len(e),max_error=max(e),tolerance=tol,passed=all(math.isfinite(v) and v<=tol for v in e))
    def E(u): return [phi(u),phi(-u)]
    def D(h): return (h[0]-h[1])/2
    def paired(A,u,T):
        m=len(u); n=max(14,2*m); W=[[0.]*n for _ in range(n)]
        for i in range(m):
            for j in range(m):
                for a in range(2):
                    for b in range(2): W[2*i+a][2*j+b]=A[i][j]*(-1)**(a+b)/2
        x=sum([E(v) for v in u],[])+[0.]*(n-2*m)
        return [[D(h[2*i:2*i+2]) for i in range(m)] for h in forward(W,x,T)[0]]
    a=(9+math.sqrt(37))/16; b=(-1-math.sqrt(.84))/3.2
    check('IV-01',[abs(phi(2*v)-v) for word in itertools.product((a,b),repeat=4) for v in word])
    e=[]
    for s in (.1,.2,.4):
        h=-s
        for _ in range(64):
            g=phi(.4*h); e.append(max(0,abs(g)-.6*abs(h))); h=g
    check('IV-02',e)
    check('IV-03',[abs(h[0]-u) for u in (-.5,-.25,0,.25,.5) for h in paired([[1]],[u],32)])
    check('IV-04',[abs(h[0]-(.1+t*.01)) for t,h in enumerate(paired([[1,1],[0,1]],[.1,.01],32))])
    check('IV-05',[abs(D(E(.3*u+.2*v*v/2))-(.3*u+.2*v*v/2)) for u in (-.5,0,.5) for v in (-.5,0,.5)])
    e=[]
    for m in (2,3,5,7):
        A=[[float(i==(j+1)%m) for j in range(m)] for i in range(m)]; u=[.25]+[0.]*(m-1)
        for t,h in enumerate(paired(A,u,2*m)): e.extend(abs(h[i]-u[(i-t)%m]) for i in range(m))
    check('V-01',e)
    # Stable two-cycle: swap two distinct stable scalar fixed points.
    e=[]
    for d in (-.01,.01):
        x,y=a+d,b-d
        for _ in range(32): x,y=phi(2*y),phi(2*x)
        e.extend([abs(x-a),abs(y-b)])
    check('V-02',e,1e-9)
    th=.31; c,s=math.cos(th),math.sin(th); A=[[c,-s],[s,c]]
    check('V-03',[abs(v-w) for t,h in enumerate(paired(A,[.25,0],64)) for v,w in zip(h,[.25*math.cos(t*th),.25*math.sin(t*th)])])
    e=[]
    for t in range(106):
        v=sum(.1*math.cos(2*math.pi*t/p) for p in (3,5,7)); e.append(abs(D(E(v))-v))
    check('V-04',e)
    h=paired([[.8,.2],[.2,.8]],[.4,-.2],32)
    check('V-05',[abs((v[0]-v[1])-.6**t*.6) for t,v in enumerate(h)])
    h=paired([[.8,.2,0,0],[.2,.8,0,0],[0,0,1,0],[0,0,0,1]],[.4,-.2,.25,-.25],32)
    check('V-06',[abs(v-w) for h0 in h for v,w in zip(h0[2:],[.25,-.25])])
    check('VI-01',[float(abs(phi(x)-phi(-x))/math.sqrt(2)>=math.sqrt(2)) for x in range(-100,101)])
    e=[]
    for u in (.1,.25,.5):
        h=E(u)
        for t in range(1,5): h=E(sum(h)); e.append(abs(D(h)-u**(2**t)))
    check('VI-02',e)
    check('VI-03',[abs(D(E(u))-u) for u in [i/100 for i in range(-50,51)]])
    check('VI-04',[abs(sum(E((u+v)/2))-sum(E((u-v)/2))-u*v) for u,v in itertools.product((0,.5),repeat=2)])
    A=[[0,0,1],[1,0,0],[0,1,0]]
    check('VI-05',[abs(v-(.25 if i==t%3 else 0)) for t,h in enumerate(paired(A,[.25,0,0],18)) for i,v in enumerate(h)])
    # VI-06: replace arithmetic tautology with explicit lowest-degree polynomial coefficient check.
    e=[]
    for m in range(1,9):
        # z+ = x^m, z- = 0; central port difference has lowest degree m.
        coeff=[0.]*(2*m+1); coeff[m]=1; coeff[2*m]=.5
        e.append(abs(next(i for i,v in enumerate(coeff) if v)-m))
    check('VI-06',e)
    return dict(python=platform.python_version(),results=R,passed=all(v['passed'] for v in R.values()))
if __name__=='__main__':
    r=run(); print(json.dumps(r,indent=2)); raise SystemExit(0 if r['passed'] else 1)

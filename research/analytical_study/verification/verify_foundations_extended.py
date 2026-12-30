import json, math, platform
from verify_core import phi, forward, output

def run():
    results={}
    def check(id, errors, tol=1e-12):
        results[id]={'count':len(errors),'max_error':max(errors),'tolerance':tol,'pass':all(math.isfinite(e) and e<=tol for e in errors)}
    def zero(n=14): return [[0.]*n for _ in range(n)]
    def mv(W,x): return [sum(a*b for a,b in zip(row,x)) for row in W]
    def step(W,x): return list(map(phi,mv(W,x)))
    E={k:[] for k in ['I-03','I-04','I-05','I-06','II-03','II-04','II-06','III-01','III-02','III-03','III-06']}
    for k in range(1,33):
        x=[.2*math.sin(k+i) for i in range(14)]
        W=[[.02*math.cos(k+i*14+j) for j in range(14)] for i in range(14)]
        # I-03: consistent dependent predecessor columns.
        a,b=x,x[::-1]; c=[u+v for u,v in zip(a,b)]
        E['I-03'] += [abs(u-v-w) for u,v,w in zip(mv(W,c),mv(W,a),mv(W,b))]
        # I-04: permutation conjugacy.
        P=list(reversed(range(14))); V=[[W[i][j] for j in P] for i in P]
        E['I-04'] += [abs(u-v) for u,v in zip(forward(V,[x[i] for i in P],4)[0][-1],forward(W,x,4)[0][-1][::-1])]
        # I-05: rank-one reduced recurrence.
        u=x; v=x[::-1]; A=[[a*b for b in v] for a in u]; z=sum(a*b for a,b in zip(v,x)); h=x
        for _ in range(5):
            h=step(A,h); reduced=[phi(a*z) for a in u]; z=sum(a*b for a,b in zip(v,reduced)); E['I-05'] += [abs(a-b) for a,b in zip(h,reduced)]
        # I-06: two-phase block compilation, fixed sink ports tested via permutation-free logical indices.
        V=[[.03*math.sin(k+i+j) for j in range(14)] for i in range(14)]; B=zero(30)
        for phase,M in enumerate((W,V)):
            for i in range(14):
                for j in range(14): B[14*(1-phase)+i][14*phase+j]=M[i][j]
            for i in range(2): B[28+i][14*phase:14*(phase+1)]=M[12+i][:]
        h=x; H=x+[0.]*14+x[12:14]
        for t in range(6):
            h=step((W,V)[t%2],h); H=step(B,H); p=(t+1)%2
            E['I-06'] += [abs(a-b) for a,b in zip(h,H[14*p:14*(p+1)])]+[abs(a) for a in H[14*(1-p):14*(2-p)]]+[abs(a-b) for a,b in zip(h[12:14],H[28:30])]
        # II-03: global contraction with diagonal .4.
        a,b=x,x[::-1]
        for _ in range(8):
            aa=[phi(.4*v) for v in a]; bb=[phi(.4*v) for v in b]
            E['II-03'].append(max(0,math.dist(aa,bb)-.6*math.dist(a,b))); a,b=aa,bb
        # II-04: scalar nested interval images.
        lo,hi=-1.,1.
        for _ in range(20):
            l,r=phi(2*lo),phi(2*hi); E['II-04'].append(max(0,lo-l,r-hi)); lo,hi=l,r
        # II-06: nilpotent transient.
        A=zero(); A[0][1]=k; a=[0.]*14; a[1]=.25/k
        hs,_=forward(A,a,2); E['II-06'] += [abs(hs[1][0]/a[1]-(k+k*k*a[1]/2)),max(map(abs,hs[2]))]
        # III-01: collision along kernel.
        A=zero(); A[0][0]=1; y=x[:]; y[1]+=1
        E['III-01'] += [abs(a-b) for h,g in zip(forward(A,x,5)[0][1:],forward(A,y,5)[0][1:]) for a,b in zip(h,g)]
        # III-02: exact-length path.
        A=zero(); A[1][0]=A[12][1]=1; a=[0.]*14; a[0]=x[0]
        E['III-02'] += [abs(output(A,a,1)),abs(output(A,a,2)-phi(phi(a[0]))/math.sqrt(2)),abs(output(A,a,3))]
        # III-03: selective origin directional gain via centered FD.
        for w in (1.2,.4):
            for T in (1,2,4):
                def f(s):
                    for _ in range(T): s=phi(w*s)
                    return s
                E['III-03'].append(abs((f(1e-6)-f(-1e-6))/2e-6-w**T))
        # III-06: exact linear aggregation.
        c=[.1]*12+[0.,0.]; A=zero(); A[12]=[v/math.sqrt(2) for v in c]; A[13]=[-v for v in A[12]]
        E['III-06'] += [abs(output(A,x,1)-sum(a*b for a,b in zip(c,x))),abs(output(A,x,2))]
    for id,errors in E.items(): check(id,errors,1e-8 if id=='III-03' else 1e-12)
    return {'python':platform.python_version(),'platform':platform.platform(),'results':results,'pass':all(v['pass'] for v in results.values())}
if __name__=='__main__':
    r=run(); print(json.dumps(r,indent=2,allow_nan=False)); raise SystemExit(0 if r['pass'] else 1)

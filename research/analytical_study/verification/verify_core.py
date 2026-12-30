#!/usr/bin/env python3
"""Independent reconstruction of selected analytical checks; stdlib only."""
import math
import json
import platform
import sys

def phi(z):
    if z < -.5:
        return -1 + .625/(.6-.8*z)
    if z > .5:
        return 1-.375/(4*z-1)
    return z+.5*z*z

def dp(z):
    if z < -.5:
        return .5/(.6-.8*z)**2
    if z > .5:
        return 1.5/(4*z-1)**2
    return 1+z

def forward(W,x,T):
    h=list(x)
    states=[h]
    zs=[]
    for _ in range(T):
        z=[sum(a*b for a,b in zip(row,h)) for row in W]
        h=list(map(phi,z))
        zs.append(z)
        states.append(h)
    return states,zs

def output(W,x,T):
    h=forward(W,x,T)[0][-1]
    return (h[12]-h[13])/math.sqrt(2)

def gradient(W,x,T):
    hs,zs=forward(W,x,T)
    n=len(W)
    p=[0.]*n
    p[12],p[13]=1/math.sqrt(2),-1/math.sqrt(2)
    g=[[0.]*n for _ in range(n)]
    for t in reversed(range(T)):
        a=[dp(z)*v for z,v in zip(zs[t],p)]
        for i in range(n):
            for j in range(n):
                g[i][j]+=a[i]*hs[t][j]
        p=[sum(W[i][j]*a[i] for i in range(n)) for j in range(n)]
    return g

def scalar(w,T):
    h,u=.25,0.
    for _ in range(T):
        z=w*h
        u=dp(z)*(h+w*u)
        h=phi(z)
    return h/math.sqrt(2),u/math.sqrt(2)

def run():
    results={}
    def check(name,error,tol,count):
        results[name]={"error":error,"tolerance":tol,"count":count,
                       "pass":math.isfinite(error) and error<=tol}
    z=(11+math.sqrt(33))/32
    check("II-01 critical alpha",abs(z/phi(z)-.7965351654086268),1e-12,1)
    err=0.
    for i in range(-100,101):
        s=i/100
        err=max(err,abs(phi(s/2)-phi(-s/2)-s))
    check("I-02 central pair",err,1e-12,201)
    violations=0
    count=0
    for b in (5,6,7,8):
        q=2**b-1
        for i in range(q+1):
            x=-1+2*i/q
            if x>=.5 or x<=-.25:
                y=-1+2*round((phi(2*x)+1)*q/2)/q
                violations+=int(y<.5 if x>=.5 else y>-.25)
                count+=1
    check("IV-06 quantized memory",violations,0,count)
    err=0.
    for T in (1,2,4,8):
        for k in range(1,17):
            W=[[.05*math.sin(k+i*14+j) for j in range(14)] for i in range(14)]
            x=[.2*math.cos(k+i) for i in range(14)]
            V=[[math.cos(k+i*14+j)/14 for j in range(14)] for i in range(14)]
            g=gradient(W,x,T)
            a=sum(g[i][j]*V[i][j] for i in range(14) for j in range(14))
            e=1e-5
            wp=[[W[i][j]+e*V[i][j] for j in range(14)] for i in range(14)]
            wm=[[W[i][j]-e*V[i][j] for j in range(14)] for i in range(14)]
            err=max(err,abs(a-(output(wp,x,T)-output(wm,x,T))/(2*e)))
    check("LP-03 dense BPTT directional FD",err,1e-8,64)
    err=0.
    for T in (2,4,8):
        g=gradient([[0.]*14 for _ in range(14)],[.25]*14,T)
        err=max(err,max(abs(v) for row in g for v in row))
    check("LP-04 zero absorption",err,0,3)
    rows=[]
    for T,expected in ((2,733),(4,18114),(8,2000000)):
        y=scalar(1,T)[0]
        w=.03515625
        k=0
        while k<2000000:
            o,d=scalar(w,T)
            if (o-y)**2/2<=1e-10:
                break
            w-=.1*(o-y)*d
            k+=1
        loss=(scalar(w,T)[0]-y)**2/2
        rows.append({"T":T,"updates":k,"loss":loss,"w":w,
                     "target_met":loss<=1e-10,
                     "pass":k==expected and (loss<=1e-10)==(T!=8)})
    results["LP-12 curriculum"]={"rows":rows,"pass":all(r["pass"] for r in rows)}
    return {"python":sys.version,"platform":platform.platform(),
            "float_mantissa_bits":sys.float_info.mant_dig,
            "results":results,"pass":all(r["pass"] for r in results.values())}

if __name__=="__main__":
    result=run()
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(0 if result["pass"] else 1)

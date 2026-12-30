"""Selected foundational regression checks, standard library only."""
import math
import json
from verify_core import phi, dp

def run():
    out={}
    def check(name,errors,tol=1e-12):
        out[name]={"count":len(errors),"max_error":max(errors),"tolerance":tol,"pass":all(math.isfinite(e) and e<=tol for e in errors)}
    def inv(y):
        if y<-.375: return (.6-.625/(y+1))/.8
        if y>.625: return (1+.375/(1-y))/4
        return math.sqrt(1+2*y)-1
    check("I-01 scalar inverse",[abs(inv(phi(i/20))-i/20) for i in range(-200,201)],1e-10)
    check("I-02 derivative joins",[abs(dp(-.5)-.5),abs(dp(.5)-1.5)])
    check("II-01 fixed points",[abs(phi(2*a)-a) for a in ((9+math.sqrt(37))/16,(-1-math.sqrt(.84))/3.2)])
    errors=[]
    for m in (2,3,5,7,11):
        h=[.25]+[0.]*(m-1)
        # decoded paired cyclic register
        for _ in range(m):
            h=[(phi(v)-phi(-v))/2 for v in h[-1:]+h[:-1]]
        errors.extend(abs(v-w) for v,w in zip(h,[.25]+[0.]*(m-1)))
    check("II-02 cyclic decoded memory",errors)
    check("II-05 logistic conjugacy",[abs((-6*phi(u)-10*phi(-u))-(4*u-8*u*u)) for u in [i/200 for i in range(101)]])
    check("III-04 mask preservation",[abs(phi(phi(s)+phi(s)-phi(s))-phi(phi(s))) for s in [i/100 for i in range(-100,101)]])
    check("III-04 mask nonclosure",[float(phi(2*phi(s))==phi(phi(s)) or phi(phi(s))==0) for s in [i/100 for i in range(-100,101) if i]],0)
    check("III-05 multiplication",[abs((phi((u+v)/2)+phi(-(u+v)/2))-(phi((u-v)/2)+phi(-(u-v)/2))-u*v) for u in [i/20 for i in range(-10,11)] for v in [i/20 for i in range(-10,11)]])
    return {"results":out,"pass":all(v["pass"] for v in out.values())}

if __name__=="__main__":
    r=run()
    print(json.dumps(r,indent=2))
    raise SystemExit(0 if r["pass"] else 1)

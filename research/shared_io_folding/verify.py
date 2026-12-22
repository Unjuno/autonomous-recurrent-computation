"""Independent paths: scalar formulas, DNN stack, ARC, finite differences, new test scoring."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import csv
import numpy as np
from train import core, inputs, save
from folding import (example, example_pullback, compile_branches, residuals,
                     read_vector, fold_transitions, absorb_input, edit_last)
from recovery import forward

checks=[]
def check(name,value,limit=1e-11):
    absolute=np.max(np.abs(value))
    checks.append(dict(check=name,max_abs=absolute,limit=limit,passed=int(absolute<=limit)))

def phi(x):
    y=x+.5*x*x
    left=x<-.5
    right=x>.5
    y[left]=-1+(.625/(.6-.8*x[left]))
    y[right]=1-(.375/(-1+4*x[right]))
    return y

def direct(x,net):
    u=x[:,None]
    for weight in net[:-1]:
        u=phi(u@weight.T)
    return (u@net[-1].T)[:,0]

def dnn_test():
    # Hidden layers can saturate. Last row has 1-norm <= 0.45.
    x=np.linspace(-.5,.5,257)
    for seed in range(5):
        rng=np.random.default_rng(30+seed)
        nets=[ [np.array([[.61]])] ]
        for n in range(2,6):
            parts=[rng.normal(size=(2,1))*2]
            for _ in range(n-2):
                parts.append(rng.normal(size=(2,2)))
            v=rng.normal(size=(1,2))
            nets.append(parts+[v*.45/abs(v).sum()])
        goal=np.stack([direct(x,f) for f in nets],axis=1)
        w=compile_branches(residuals(nets))
        y=core.rollout(inputs(x,len(w)),w,5)
        check(f"general_{seed}_width{len(w)}",y-goal)
        naive=compile_branches(nets)
        err=core.rollout(inputs(x,len(naive)),naive,5)-goal
        check(f"naive_not_exact_{seed}",int(np.max(abs(err))<1e-3))

def example_test():
    x=np.linspace(-.5,.5,2049)
    X=inputs(x,14)
    for a,b,c in [(1,1,1),(1,1,-1),(.73,-.49,.32)]:
        w=example(a,b,c)
        goal=np.stack([0*x,a*x**2,b*x**4,c*x**4,(a*b*b+b*a**4)*x**8],axis=1)
        check(f"shared_{a}_{c}",core.rollout(X,w,5)-goal)
        # Independent scalar delay simulation without any phi or ARC matrix.
        s=[x]+[np.zeros_like(x) for _ in range(32)]
        for t in range(1,33):
            for j,deg,k in [(2,2,a),(3,4,b),(4,4,c-a**3)]:
                if t>=j:
                    s[t]+=k*s[t-j]**deg
        check(f"delay32_{a}_{c}",core.rollout(X,w,32)-np.array(s[1:]).T)
    check('uncorrected_fourth_at_half',core.rollout(X[-1:],example(1,1,1,correct=False),4)[0,3]-.125)

def gradients():
    x=np.linspace(-.49,.49,23)
    h=inputs(x,14)
    y=np.random.default_rng(52).uniform(-.3,.3,(len(x),5))
    def loss(w):
        return np.mean((core.rollout(h,w,5)-y)**2)
    def diff(f,u,eps=1e-6):
        arr=np.empty_like(u)
        for i in np.ndindex(u.shape):
            d=np.zeros_like(u)
            d[i]=eps
            arr[i]=(f(u+d)-f(u-d))/(2*eps)
        return arr
    p=np.array([.73,-.49,.32])
    w=example(*p)
    _,g=core.loss_grad(h,y,w,5,np.arange(5),np.ones(5))
    check("BPTT_every_entry",g-diff(loss,w),1e-7)
    reduced=example_pullback(g,p[0])
    check("compiler_pullback",reduced-diff(lambda v:loss(example(*v)),p),1e-7)
    a,b,c=p
    pred=np.stack([0*x,a*x**2,b*x**4,c*x**4,(a*b*b+b*a**4)*x**8],axis=1)
    errors=2*(pred-y)/y.size
    closed=np.array([errors[:,1]@x**2+(b*b+4*b*a**3)*(errors[:,4]@x**8),
                     errors[:,2]@x**4+(2*a*b+a**4)*(errors[:,4]@x**8),
                     errors[:,3]@x**4])
    check('closed_form_gradient',closed-reduced)

def edit_test():
    for seed in range(5):
        rng=np.random.default_rng(seed+10)
        w=rng.normal(size=(14,14))/np.sqrt(14)
        x=rng.uniform(-.8,.8,size=(3,14))
        y,states,_=core.rollout(x,w,4,keep=True)
        goal=np.array([-1.1,.17,.97])
        new=edit_last(w,states[:-1],goal,core.activation)
        yp,st,_=core.rollout(x,new,4,keep=True)
        check('prefix_edit_'+str(seed),np.stack(st[:-1])-np.stack(states[:-1]))
        check('last_edit_'+str(seed),yp[:,-1]-goal)
        check('rank_one_'+str(seed),np.linalg.svd(new-w,compute_uv=False)[1:])
        e=np.eye(14)[:,:2]
        g=rng.normal(size=(14,2))*.15
        u=rng.normal(size=(2,3))
        ref,hs,ds=core.rollout((g@u).T,w,4,keep=True)
        chart=np.hstack([s.T for s in hs[1:-1]])
        wp=absorb_input(w,e,g,chart)
        check('encoder_'+str(seed),core.rollout((e@u).T,wp,4)-ref)
        h=np.hstack([s.T for s in hs[:-1]])
        z=w@h
        wm=fold_transitions(h,z)
        check('trajectory_'+str(seed),core.rollout((g@u).T,wm,4)-ref)
    for label,fn,args in [
        ('conflict',fold_transitions,(np.hstack([e,e]),np.hstack([e,2*e]))),
        ('encoder_conflict',absorb_input,(w,e,g,np.eye(14))),
        ('edit_conflict',edit_last,(w,[x,x],goal,core.activation))]:
        try:
            fn(*args)
            check(label,1)
        except ValueError:
            check(label,0)

def rescore(suffix=''):
    data=list(csv.DictReader(open('runs'+suffix+'.csv')))
    assert len(data)==(96 if suffix else 48)
    discrepancies=[]
    for row in data:
        key='_'.join(row[k] for k in ('split','N','seed','sign'))
        if suffix:
            key=row['method']+'_'+key
        d=np.load(f'raw/{key}.npz')
        assert np.count_nonzero(d['w0'])==d['w0'].size
        z=d['test']
        w=d['w']
        h=np.zeros((len(w),len(z)))
        h[12:14]=np.outer([1.,-1.],z/np.sqrt(2))
        outs=[]
        for t in range(4):
            h=phi(w@h)
            if t:
                outs.append((h[12]-h[13])/np.sqrt(2))
        s=int(row['sign'])
        y=np.stack([z*z,z**4,s*z**4])
        tr=d['train']
        var=np.var(np.stack([tr*tr,tr**4,s*tr**4]),axis=1)
        errs=np.mean((np.array(outs)-y)**2,axis=1)/var
        discrepancies.append(errs-[float(row['test'+str(i)]) for i in range(2,5)])
        assert int(max(errs)<=.01)==int(row['passed'])
    check('independent_test_rescore'+suffix,discrepancies)

def gn_test():
    from adjust import linearize,propose
    rng=np.random.default_rng(25)
    w=rng.standard_normal((14,14))/np.sqrt(14)
    h=inputs(np.linspace(-.5,.5,7),14)
    y=rng.normal(size=(7,3))
    sd=np.array([.08,.02,.02])
    e,j=linearize(h,w,y,sd)
    def direct(u):
        return ((core.rollout(h,u,4)[:,1:]-y)/sd).T.flatten()
    fd=[]
    for k in range(w.size):
        delta=np.zeros_like(w)
        delta.flat[k]=1e-6
        fd.append((direct(w+delta)-direct(w-delta))/2e-6)
    check('jacobian_21x196',j-np.asarray(fd).T,1e-7)
    step=propose(e,j,.7,'GN')
    check('dual_vs_primal',step-np.linalg.solve(j.T@j+.7*np.eye(j.shape[1]),-j.T@e),1e-8)

def cross_recovery():
    from recovery import native_order,measure,recover
    err=[]
    for n in [14,18,28]:
        for seed in range(8):
            for mode in [0,1]:
                rng=np.random.default_rng(seed)
                w=np.linalg.qr(rng.standard_normal((n,n)))[0]
                w+=mode*.1*rng.standard_normal((n,n))/np.sqrt(n)
                wh=recover(*measure(w),{})
                x=rng.uniform(-1,1,(n-2,128))
                h=np.zeros((128,n))
                h[:,native_order(n)[:-2]]=x.T
                err.append(np.max(abs(core.rollout(h,wh,n+1)-forward(w,x).T)))
    check('independent_arc_core_recovered_48',err,1e-7)

def nonidentifiability():
    from folding import equivalent_example
    x=np.linspace(-.5,.5,2049)
    for c in [1.,-1.]:
        normal=core.rollout(inputs(x,14),example(1,1,c),32)
        for k in [-1.,0.,1.]:
            w=equivalent_example(c,k)
            out,states,_=core.rollout(inputs(x,14),w,32,keep=True)
            check(f'equivalence_{c}_{k}',out-normal)
            state=states[2].copy()
            state[:,12:14]=np.roll(state[:,12:14],389,axis=0)
            diff=core.rollout(state,w,2)-normal[:,2:4]
            check(f'counterfactual_{c}_{k}',diff-np.stack(
                [np.zeros_like(x),(1+k)*(np.roll(x,389)**4-x**4)],axis=1))

def audit_paired():
    records=list(csv.DictReader(open('runs_paired.csv')))
    assert len(records)==80
    totals={}
    gaps=[]
    shifts=[]
    for row in records:
        seed,sign,method=int(row['seed']),int(row['sign']),row['method']
        f=np.load(f'raw/paired_{method}_14_{seed}_{sign}.npz')
        x=f['test']
        assert np.array_equal(np.r_[f['train'],f['val'],x],
            np.random.default_rng([seed,0]).uniform(-.5,.5,4608))
        assert np.array_equal(f['w0'],np.random.default_rng([seed,14,2]).normal(size=(14,14))/np.sqrt(14))
        assert row['status']=='complete' and int(row['logical_MAC'])==236328960
        h=np.outer(read_vector(14),x)
        w=f['w']
        hs=[h]
        for _ in range(4):
            hs.append(phi(w@hs[-1]))
        outs=np.stack([read_vector(14)@v for v in hs[2:]])
        tr=f['train']
        denom=np.var([tr**2,tr**4,sign*tr**4],axis=1)
        te=((outs-[x**2,x**4,sign*x**4])**2).mean(axis=1)/denom
        gaps.append(te-[float(row['test'+str(i)]) for i in [2,3,4]])
        h=hs[2].copy()
        h[12:14]=np.column_stack([h[12:14,-1],h[12:14,:-1]])
        u=phi(w@h)
        v=phi(w@u)
        cf=np.roll(x,1)**4-x**4
        err3=np.linalg.norm(read_vector(14)@u-outs[1])**2/(cf@cf)
        err4=np.linalg.norm(read_vector(14)@v-outs[2]-cf)**2/(cf@cf)
        shifts.append([err3-float(row['relative_change3']),err4-float(row['relative_error'])])
        assert int(max(te)<=.01)==int(row['passed'])
        assert int(max(err3,err4)<=.05)==int(row['consistent'])
        totals.setdefault((sign,method),[]).append((seed,max(te)))
    for sign in [1,-1]:
        assert [i[0] for i in sorted(totals[(sign,'GN')])]==list(range(501,521))
        assert [i[0] for i in sorted(totals[(sign,'Adam')])]==list(range(501,521))
    check('paired_80_rescore',gaps)
    check('paired_80_swap',shifts,1e-9)

if __name__=='__main__':
    dnn_test()
    example_test()
    gradients()
    edit_test()
    rescore()
    rescore("_gn")
    gn_test()
    cross_recovery()
    nonidentifiability()
    audit_paired()
    save('verification.csv',checks)
    assert all(r['passed'] for r in checks)
    print('passed',len(checks))

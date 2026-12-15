"""Independent forward and scalar references; replay every saved checkpoint."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,csv,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parents[2]))
from control import get_data,embed,targets,teacher,KINDS,SEEDS,N,GATE
from arc.core import rollout,loss_grad

def independent_phi(z):
    left=1+.8*np.maximum(-.5-z,0)
    right=1+4*np.maximum(z-.5,0)
    return np.where(z<-.5,-1+.625/left,np.where(z>.5,1-.375/right,z+.5*z*z))

def independent_forward(x,w,steps=3):
    h=x.copy();out=[]
    for _ in range(steps):
        h=independent_phi(np.dot(w,h.T).T)
        out.append((h[:,12]-h[:,13])*np.sqrt(.5))
    return np.stack(out,axis=1)

def scalar_forward(x,w,steps=3):
    h=list(map(float,x));out=[]
    for _ in range(steps):
        z=[math.fsum(float(w[i,j])*h[j] for j in range(len(h))) for i in range(len(h))]
        h=[(-1+.625/(1+.8*(-.5-a)) if a<-.5 else 1-.375/(1+4*(a-.5)) if a>.5 else a+a*a/2) for a in z]
        out.append((h[12]-h[13])/math.sqrt(2))
    return np.array(out)

def preflight():
    (ROOT/'data').mkdir(exist_ok=True)
    data=get_data();rng=np.random.default_rng(2026121721)
    corners=np.array([[-1,-1],[-1,1],[1,-1],[1,1],[0,0]])
    random=rng.uniform(-1,1,(4096,2));raw=np.concatenate([corners,random,*data.values()])
    x=embed(raw);records=[]
    for kind in KINDS:
        w=teacher(kind);expected=targets(raw,kind)[:,0]
        err=float(np.max(np.abs(independent_forward(x,w)[:,1]-expected)))
        coreerr=float(np.max(np.abs(rollout(x,w,3)[:,1]-expected)))
        scalarerr=max(float(abs(scalar_forward(xx,w)[1]-yy)) for xx,yy in zip(x[:10],expected[:10]))
        assert max(err,coreerr,scalarerr)<1e-12
        records.append(dict(check='analytic_source',name=kind,max_abs_error=max(err,coreerr,scalarerr),aux=int(np.count_nonzero(w)),pass_check=True,n_examples=len(raw)))
    np.savez_compressed(ROOT/'data'/'analytic_sources.npz',**{k:teacher(k) for k in KINDS})
    w=np.linalg.qr(rng.normal(size=(N,N)))[0]
    xx=embed(rng.uniform(-1,1,(9,2)))
    for kind in KINDS:
        yy=targets(xx[:,:2],kind);iv=1/yy.var(axis=0)
        for times in ([1,-1],[-1,2]):
            _,g=loss_grad(xx,yy,w,3,times,iv)
            use=np.flatnonzero(np.array(times)>=0)
            def f(ww):
                p=independent_forward(xx,ww)[:,np.array(times)[use]]
                return float(np.mean((p-yy[:,use])**2*iv[use]))
            for i in range(3):
                v=rng.normal(size=w.shape);v/=np.linalg.norm(v);eps=1e-6
                fd=(f(w+eps*v)-f(w-eps*v))/(2*eps)
                exact=float(np.sum(g*v));ae=abs(fd-exact);re=ae/max(1,abs(exact))
                assert re<2e-6
                records.append(dict(check='bptt_directional',name=f'{kind}_{times}_{i}',max_abs_error=ae,aux=re,pass_check=True,n_examples=9))
    return records

def replay():
    data=get_data();files=sorted((ROOT/'models').glob('*.json'))
    assert len(files)==35,len(files)
    records=[]
    for jf in files:
        m=json.loads(jf.read_text());active=np.array(m['active_outputs'],dtype=bool)
        iv=np.array(m['inverse_variance']);kind=m['source_kind']
        ys={k:targets(v,kind) for k,v in data.items()};xs={k:embed(v) for k,v in data.items()}
        assert np.array_equal(iv,1/ys['train'].var(axis=0))
        with np.load(jf.with_suffix('.npz')) as f:
            ws=f['checkpoint_weights'];marks=f['checkpoint_updates'];final=f['final_w'];initial=f['initial_w']
            obs=None;target=None;err=0.
            for w,step,h in zip(ws,marks,m['history'],strict=True):
                for split,prefix in [('train','train'),('validation','val')]:
                    out=independent_forward(xs[split],w)[:,[1,2]]
                    score=np.mean((out-ys[split])**2,axis=0)*iv
                    stored=np.array([h[prefix+'_source_nmse'],h[prefix+'_target_nmse']])
                    err=max(err,float(np.max(np.abs(score-stored))))
                    if split=='validation':
                        if np.max(score[active])<=GATE and obs is None:obs=int(step)
                        if score[1]<=GATE and target is None:target=int(step)
                        assert bool(np.max(score[active])<=GATE)==h['active_gate']
            out=independent_forward(xs['test'],final)
            score=np.mean((out[:,[1,2]]-ys['test'])**2,axis=0)*iv
            err=max(err,float(np.max(np.abs(score-[m['test_source_nmse'],m['test_target_nmse']]))))
            scalarerr=float(np.max(np.abs(scalar_forward(xs['test'][0],final)-out[0])))
            assert obs==m['first_gate'] and target==m['first_target_gate']
            assert np.array_equal(ws[0],initial) and np.array_equal(ws[-1],final)
            assert err<1e-8 and scalarerr<1e-10,(jf.name,err,scalarerr)
            assert m['updates']==m['cap'] and m['status']=='complete'
            records.append(dict(check='checkpoint_replay',name=m['run_id'],max_abs_error=err,aux=scalarerr,pass_check=True,n_examples=len(ws)*2560+2048))
    for seed in SEEDS:
        with np.load(ROOT/'initial'/f'n{N}_s{seed}.npz') as f:w0=f['w']
        for kind in KINDS:
            with np.load(ROOT/'models'/f'n{N}_s{seed}_source_{kind}.npz') as s, np.load(ROOT/'models'/f'n{N}_s{seed}_transfer_{kind}.npz') as t:
                assert np.array_equal(s['initial_w'],w0)
                assert np.array_equal(s['final_w'],t['initial_w'])
        with np.load(ROOT/'models'/f'n{N}_s{seed}_scratch_target.npz') as s:assert np.array_equal(s['initial_w'],w0)
        records.append(dict(check='paired_initial_and_transfer',name=str(seed),max_abs_error=0.,aux=0.,pass_check=True,n_examples=7))
    return records

def main():
    records=preflight()
    only=len(sys.argv)>1 and sys.argv[1]=='preflight'
    if not only:records+=replay()
    path=ROOT/('preflight.csv' if only else 'verification.csv')
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['check','name','max_abs_error','aux','pass_check','n_examples']);wr.writeheader();wr.writerows(records)
    print(json.dumps(dict(checks=len(records),all_pass=all(r['pass_check'] for r in records),models=sum(r['check']=='checkpoint_replay' for r in records),max_abs_error=max(r['max_abs_error'] for r in records))))

if __name__=='__main__':main()

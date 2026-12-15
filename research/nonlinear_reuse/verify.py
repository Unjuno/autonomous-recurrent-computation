"""Independent forward implementation, finite differences, full metric replay."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys,json,csv,hashlib,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent.parent))
from experiment import teacher, get_data, embed, targets, GATE, STEPS
from arc.core import rollout, loss_grad

def independent_phi(z):
    left=1+0.8*np.maximum(-.5-z,0)
    right=1+4*np.maximum(z-.5,0)
    return np.where(z<-.5,-1+.625/left,np.where(z>.5,1-.375/right,z+.5*z*z))

def independent_forward(x,w,steps=3,return_states=False):
    h=x.copy(); states=[h]; out=[]
    for t in range(steps):
        h=independent_phi(np.dot(w,h.T).T)
        out.append((h[:,12]-h[:,13])*np.sqrt(.5));states.append(h)
    out=np.stack(out,axis=1)
    return (out,states) if return_states else out

def scalar_forward(x,w,steps):
    import math
    out=[];h=list(map(float,x))
    for t in range(steps):
        z=[math.fsum(float(w[i,j])*h[j] for j in range(len(h))) for i in range(len(h))]
        h=[]
        for a in z:
            if a<-.5: h.append(-1+.625/(1+.8*(-.5-a)))
            elif a>.5: h.append(1-.375/(1+4*(a-.5)))
            else:h.append(a+a*a/2)
        out.append((h[12]-h[13])/math.sqrt(2))
    return np.array(out)

def verify_preflight():
    records=[];rng=np.random.default_rng(2026121521)
    random=rng.uniform(-1,1,(4096,2));corners=np.array([[-1,-1],[-1,1],[1,-1],[1,1],[0,0]])
    raw=np.concatenate([random,corners]+[a for st in ("explore","confirm") for a in get_data(st).values()])
    for kind in ("related","unrelated"):
        w=teacher(kind);x=embed(raw,14);coord=0 if kind=="related" else 1
        expected=targets(raw,coord)
        pred=independent_forward(x,w)[:,[1,2]]
        err=float(np.max(np.abs(pred-expected)))
        core_err=float(np.max(np.abs(rollout(x,w,3)[:,[1,2]]-expected)))
        assert max(err,core_err)<1e-12
        records.append(dict(check="analytic_teacher",name=kind,max_abs_error=err,aux=core_err,pass_check=True,n_examples=len(raw)))
        scalarerr=max(float(np.max(np.abs(scalar_forward(xx,w,3)-independent_forward(xx[None],w)[0]))) for xx in x[-5:])
        records.append(dict(check="scalar_reference",name=kind,max_abs_error=scalarerr,aux=0,pass_check=scalarerr<1e-12,n_examples=5))
    for n in (14,28,56):
        w=np.linalg.qr(rng.normal(size=(n,n)))[0]*1.1
        x=embed(rng.uniform(-1,1,(7,2)),n); y=targets(x[:,:2],0);iv=1/y.var(axis=0)
        for times in ([1,2],[-1,2],[1,-1]):
            loss,g=loss_grad(x,y,w,3,times,iv)
            active=np.flatnonzero(np.array(times)>=0)
            def independent_loss(ww):
                p=independent_forward(x,ww)[:,np.array(times)[active]]
                return float(np.mean((p-y[:,active])**2*iv[active]))
            for k in range(4):
                v=rng.normal(size=w.shape);v/=np.linalg.norm(v);e=1e-6
                fd=(independent_loss(w+e*v)-independent_loss(w-e*v))/(2*e)
                exact=float(np.sum(g*v));ae=abs(fd-exact);re=ae/max(1,abs(exact))
                assert re<2e-6
                records.append(dict(check="bptt_finite_difference",name=f"N{n}_{times}_{k}",max_abs_error=ae,aux=re,pass_check=True,n_examples=7))
    return records

def verify_models():
    records=[];datasets={st:get_data(st) for st in ("explore","confirm")}
    for jf in sorted((ROOT/'models').glob('*.json')):
        meta=json.loads(jf.read_text());raw=datasets[meta['stage']];n=meta['N'];coord=meta['source_coord']
        active=np.array(meta['active_outputs'],dtype=bool);iv=np.array(meta['inverse_variance'])
        ys={k:targets(v,coord) for k,v in raw.items()};xs={k:embed(v,n) for k,v in raw.items()}
        archive=np.load(jf.with_suffix('.npz'));ws=archive['checkpoint_weights'];marks=archive['checkpoint_updates']
        observed=None;target=None;max_diff=0.0
        for w,step,rec in zip(ws,marks,meta['history'],strict=True):
            for split,prefix in (("train","train"),("validation","val")):
                pred=independent_forward(xs[split],w)[:,[1,2]]
                nmse=np.mean((pred-ys[split])**2,axis=0)*iv
                old=np.array([rec[prefix+'_source_nmse'],rec[prefix+'_target_nmse']])
                max_diff=max(max_diff,float(np.max(np.abs(nmse-old))))
                if split=='validation':
                    if np.max(nmse[active])<=GATE and observed is None:observed=int(step)
                    if nmse[1]<=GATE and target is None:target=int(step)
        final=archive['final_w']
        p=independent_forward(xs['test'],final,4)
        nmse=np.mean((p[:,[1,2]]-ys['test'])**2,axis=0)*iv
        old=np.array([meta['test_source_nmse'],meta['test_target_nmse']])
        max_diff=max(max_diff,float(np.max(np.abs(nmse-old))))
        y8=.5*raw['test'][:,0]**8;v8=np.var(.5*raw['train'][:,0]**8)
        nmse8=float(np.mean((p[:,3]-y8)**2)/v8)
        max_diff=max(max_diff,abs(nmse8-meta['test_continuation8_nmse']))
        scalarerr=float(np.max(np.abs(scalar_forward(xs['test'][0],final,4)-p[0])))
        gateok=observed==meta['first_gate'] and target==meta['first_target_gate']
        assert max_diff<1e-8 and scalarerr<1e-10 and gateok,jf.name
        records.append(dict(check='model_replay',name=meta['run_id'],max_abs_error=max_diff,aux=scalarerr,pass_check=gateok,n_examples=len(ws)*(2048+512)+2048))
    return records

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    records=verify_preflight()
    if mode!='preflight':records+=verify_models()
    out=ROOT/('preflight.csv' if mode=='preflight' else 'verification.csv')
    with out.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['check','name','max_abs_error','aux','pass_check','n_examples']);wr.writeheader();wr.writerows(records)
    print(json.dumps(dict(rows=len(records),all_pass=all(r['pass_check'] for r in records),max_abs_error=max(r['max_abs_error'] for r in records),model_count=sum(r['check']=='model_replay' for r in records),input_checkpoint_pairs=sum(r['n_examples'] for r in records if r['check']=='model_replay'))))

if __name__=='__main__':main()

"""Post-training diagnostic only. No gradients or interventions alter models."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from experiment import get_data,targets,embed
from verify import independent_forward,independent_phi

def derivative(z):
    left=1+.8*np.maximum(-.5-z,0);right=1+4*np.maximum(z-.5,0)
    return np.where(z<-.5,.5/(left*left),np.where(z>.5,1.5/(right*right),1+z))

def output_jacobian(x,w,t):
    _,hs=independent_forward(x,w,t,True)
    grad=np.zeros((len(x),w.shape[0],w.shape[1]));adj=np.zeros_like(x)
    adj[:,12]=np.sqrt(.5);adj[:,13]=-np.sqrt(.5)
    for j in range(t-1,-1,-1):
        dz=adj*derivative(hs[j]@w.T)
        grad+=np.einsum('bi,bj->bij',dz,hs[j])
        adj=dz@w
    return grad.reshape(len(x),-1)

def audit(w,raw,coord,iv,seed):
    x=embed(raw,w.shape[0]);p,states=independent_forward(x,w,3,True);y=targets(raw,coord)
    jo=output_jacobian(x,w,2);jn=output_jacobian(x,w,3)
    scaled=jo*np.sqrt(iv[0]/len(x));_,s,vh=np.linalg.svd(scaled,full_matrices=False)
    rank8=int(np.sum(s>s[0]*1e-8));rank3=int(np.sum(s>s[0]*1e-3))
    old=2*jo.T@(p[:,1]-y[:,0])*iv[0]/len(x)
    new=2*jn.T@(p[:,2]-y[:,1])*iv[1]/len(x)
    normo=np.linalg.norm(old);normn=np.linalg.norm(new)
    cosine=float(old@new/(normo*normn)) if normo*normn>0 else None
    projections={}
    for tag,r in (('1e8',rank8),('1e3',rank3)):
        retained=new-vh[:r].T@(vh[:r]@new)
        projections['projected_fraction_'+tag]=float(retained@retained/(new@new)) if new@new>0 else None
        projections['isotropic_reference_'+tag]=1-r/w.size
    lam=s*s;probs=lam/lam.sum();ent=float(np.exp(-np.sum(probs[probs>0]*np.log(probs[probs>0]))))
    # Readout-null state intervention at time2. Max next-output derivative direction
    # is a sensitivity diagnostic, not an inferred functional module.
    h2=states[2];r=np.zeros(w.shape[0]);r[12]=np.sqrt(.5);r[13]=-np.sqrt(.5)
    nxt=(derivative(h2@w.T)*r)@w
    hidden=nxt-np.outer(nxt@r,r)
    d=hidden/np.maximum(np.linalg.norm(hidden,axis=1,keepdims=True),1e-30)
    rng=np.random.default_rng(seed+440000)
    rand=rng.normal(size=h2.shape);rand-=np.outer(rand@r,r);rand/=np.linalg.norm(rand,axis=1,keepdims=True)
    eps=1e-4
    def after(v):return independent_phi((h2+eps*v)@w.T)@r
    effect=(after(d)-after(-d))/2
    control=(after(rand)-after(-rand))/2
    current_err=float(np.max(np.abs((h2+eps*d)@r-h2@r)))
    rec=dict(rank_relative_1e8=rank8,rank_relative_1e3=rank3,stable_rank=float(lam.sum()/lam[0]),entropy_effective_rank=ent,sigma_max=float(s[0]),sigma_min=float(s[-1]),old_new_gradient_cosine=cosine,old_gradient_norm=float(normo),new_gradient_norm=float(normn),intervention_current_max_abs=current_err,intervention_future_rms=float(np.sqrt(np.mean(effect**2))),random_future_rms=float(np.sqrt(np.mean(control**2))),intervention_epsilon=eps,probe_size=len(raw),**projections)
    # A centered directional finite-difference check of the entire output Jacobian.
    direction=rng.normal(size=w.shape);direction/=np.linalg.norm(direction);h=1e-6
    fd=(independent_forward(x,w+h*direction,3)-independent_forward(x,w-h*direction,3))/(2*h)
    analytic=jn@direction.ravel();rel=float(np.linalg.norm(fd[:,2]-analytic)/max(np.linalg.norm(analytic),1e-12))
    assert rel<1e-5 and current_err<1e-12,(rel,current_err)
    rec['jacobian_fd_relative']=rel
    return rec,s

def main():
    out=[];spectra={};datasets={st:get_data(st) for st in ('explore','confirm')}
    for jf in sorted((ROOT/'models').glob('*.json')):
        meta=json.loads(jf.read_text());probe=datasets[meta['stage']]['validation'][:64]
        with np.load(jf.with_suffix('.npz')) as z:w=z['final_w']
        rec,s=audit(w,probe,meta['source_coord'],np.array(meta['inverse_variance']),meta['seed'])
        rec.update({k:meta[k] for k in ('run_id','stage','N','seed','mode')});rec['weight_state']='final'
        out.append(rec);spectra[meta['run_id']+'_final']=s
        # One initial diagnostic per condition's common initial weights and task definition.
        if meta['mode'] in ('joint_related','joint_unrelated'):
            with np.load(jf.with_suffix('.npz')) as z:w=z['initial_w']
            rec,s=audit(w,probe,meta['source_coord'],np.array(meta['inverse_variance']),meta['seed'])
            rec.update({k:meta[k] for k in ('run_id','stage','N','seed','mode')});rec['weight_state']='initial'
            out.append(rec);spectra[meta['run_id']+'_initial']=s
    with (ROOT/'diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
    np.savez_compressed(ROOT/'diagnostics'/'spectra.npz',**spectra)
    print(json.dumps(dict(states=len(out),max_jacobian_fd_relative=max(r['jacobian_fd_relative'] for r in out),max_current_output_change=max(r['intervention_current_max_abs'] for r in out))))

if __name__=='__main__':main()

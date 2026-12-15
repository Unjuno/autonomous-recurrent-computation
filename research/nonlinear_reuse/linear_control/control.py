"""Fresh-seed linear-source control; parent experiment and core remain unchanged."""
from __future__ import annotations
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, time, hashlib, platform, argparse
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from arc.core import rollout, loss_grad, adam_update, AdamState

N, BATCH, STEPS = 56, 32, 3
SEEDS = tuple(range(2026121711, 2026121716))
DATA_SEED = 2026121701
CAP_SOURCE, CAP_ACQUIRE, GATE, LR = 1000, 6000, .01, .001
KINDS = ("square", "linear", "unrelated")
MARKS = (0,25,50,93,100,200,375,400,750,1000,1500,2000,3000,4000,5000,6000)

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def targets(raw, kind):
    if kind == "square": old=.5*raw[:,0]**2
    elif kind == "linear": old=.5*raw[:,0]
    elif kind == "unrelated": old=.5*raw[:,1]**2
    else: raise ValueError(kind)
    return np.column_stack((old, .5*raw[:,0]**4))

def embed(raw, n=N):
    x=np.zeros((len(raw),n),dtype=np.float64);x[:,:2]=raw
    return x

def teacher(kind, n=N):
    w=np.zeros((n,n),dtype=np.float64)
    if kind == "linear":
        w[2,0]=.5;w[3,0]=-.5
        w[12,2]=.5/np.sqrt(2);w[12,3]=-.5/np.sqrt(2)
        w[13,2]=-.5/np.sqrt(2);w[13,3]=.5/np.sqrt(2)
    elif kind in ("square", "unrelated"):
        i=0 if kind=="square" else 1
        w[12,i]=.5/np.sqrt(2);w[13,i]=-.5/np.sqrt(2)
        w[12,12:14]=2*np.sqrt(2);w[13,12:14]=-2*np.sqrt(2)
    else: raise ValueError(kind)
    return w

def get_data():
    path=ROOT/"data"/"fresh.npz"
    if not path.exists():
        rng=np.random.default_rng(DATA_SEED)
        raw=rng.uniform(-1,1,(4608,2))
        assert len(np.unique(raw,axis=0))==4608
        np.savez_compressed(path,train=raw[:2048],validation=raw[2048:2560],test=raw[2560:],seed=DATA_SEED)
    with np.load(path) as d:
        assert int(d["seed"])==DATA_SEED
        return {k:d[k].copy() for k in ("train","validation","test")}

def metric(w,x,y,iv):
    p=rollout(x,w,STEPS)[:,[1,2]]
    return np.mean((p-y)**2,axis=0)*iv

def phase(seed,mode,kind,initial_w,data,pre_steps):
    rid=f"n{N}_s{seed}_{mode}"
    jp=ROOT/"models"/(rid+".json");wp=jp.with_suffix('.npz')
    if jp.exists():
        meta=json.loads(jp.read_text())
        assert meta['plan_sha256']==filehash(ROOT/'CONTROL_PLAN.md')
        assert meta['script_sha256']==filehash(Path(__file__))
        with np.load(wp) as f:return f['final_w'].copy(),meta
    source=mode.startswith('source_');active=np.array([source,not source])
    times=np.array([1,-1] if source else [-1,2])
    cap=CAP_SOURCE if source else CAP_ACQUIRE
    ys={k:targets(v,kind) for k,v in data.items()}
    xs={k:embed(v) for k,v in data.items()}
    iv=1/ys['train'].var(axis=0)
    w=initial_w.copy();opt=AdamState.zeros(w);rng=np.random.default_rng(seed+900000)
    history=[];weights=[];first=None;first_target=None;clipped=0
    passed=False;lost=False;status='complete';training_seconds=0.0
    start=time.perf_counter()
    def record(step):
        nonlocal first,first_target,passed,lost
        tr=metric(w,xs['train'],ys['train'],iv)
        va=metric(w,xs['validation'],ys['validation'],iv)
        yes=bool(np.max(va[active])<=GATE)
        if yes and first is None:first=step
        if va[1]<=GATE and first_target is None:first_target=step
        if passed and not yes:lost=True
        passed=passed or yes
        history.append(dict(update=step,total_updates=step+pre_steps,train_source_nmse=float(tr[0]),train_target_nmse=float(tr[1]),val_source_nmse=float(va[0]),val_target_nmse=float(va[1]),active_gate=yes,training_seconds=training_seconds,elapsed_seconds=time.perf_counter()-start))
        weights.append(w.copy())
    record(0);last=0
    for step in range(1,cap+1):
        idx=rng.integers(0,len(xs['train']),BATCH);t0=time.perf_counter()
        loss,g=loss_grad(xs['train'][idx],ys['train'][idx],w,STEPS,times,iv)
        norm=float(np.linalg.norm(g))
        if not np.isfinite(loss) or not np.isfinite(norm) or not np.all(np.isfinite(g)):
            status='nonfinite';break
        clipped+=int(norm>1)
        candidate,next_opt=adam_update(w,opt,g,lr=LR,clip=1.0)
        if not np.all(np.isfinite(candidate)):
            status='nonfinite_update';break
        w,opt=candidate,next_opt;last=step;training_seconds+=time.perf_counter()-t0
        if step in MARKS:record(step)
    if last!=history[-1]['update']:record(last)
    te=metric(w,xs['test'],ys['test'],iv)
    unit=3*BATCH*STEPS*N*N
    meta=dict(run_id=rid,N=N,P=N*N,seed=seed,data_seed=DATA_SEED,mode=mode,source_kind=kind,active_outputs=active.astype(int).tolist(),cap=cap,updates=last,pretraining_updates=pre_steps,first_gate=first,first_target_gate=first_target,gate_censored=first is None,target_gate_censored=first_target is None,lost_gate_after_pass=lost,status=status,test_source_nmse=float(te[0]),test_target_nmse=float(te[1]),test_source_pass=bool(te[0]<=GATE),test_target_pass=bool(te[1]<=GATE),test_active_pass=bool(np.max(te[active])<=GATE),inverse_variance=iv.tolist(),phase_training_MAC=unit*last,total_training_MAC=unit*(last+pre_steps),gate_phase_MAC=None if first is None else unit*first,gate_total_MAC=None if first is None else unit*(first+pre_steps),training_seconds=training_seconds,elapsed_seconds=time.perf_counter()-start,clip_fraction=clipped/max(last,1),plan_sha256=filehash(ROOT/'CONTROL_PLAN.md'),script_sha256=filehash(Path(__file__)),history=history)
    np.savez_compressed(wp,initial_w=initial_w,final_w=w,checkpoint_weights=np.array(weights),checkpoint_updates=np.array([h['update'] for h in history]),adam_m=opt.m,adam_v=opt.v,adam_step=opt.step)
    write_json(jp,meta)
    return w,meta

def group(seed):
    threadpool_limits(limits=1);data=get_data();rng=np.random.default_rng(seed)
    q,r=np.linalg.qr(rng.normal(size=(N,N)))
    w0=q*np.where(np.diag(r)>=0,1.,-1.)
    np.savez_compressed(ROOT/'initial'/f'n{N}_s{seed}.npz',w=w0,seed=seed)
    learned={};summary=[]
    for kind in KINDS:
        w,m=phase(seed,'source_'+kind,kind,w0,data,0)
        learned[kind]=w;summary.append({k:m[k] for k in ('mode','first_gate','test_source_nmse','test_target_nmse')})
    for mode,kind,start,pre in [('scratch_target','square',w0,0)]+[('transfer_'+k,k,learned[k],CAP_SOURCE) for k in KINDS]:
        _,m=phase(seed,mode,kind,start,data,pre)
        summary.append({k:m[k] for k in ('mode','first_gate','test_source_nmse','test_target_nmse')})
    return dict(seed=seed,results=summary)

def environment(workers):
    text=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    cpu=next((s.split(':',1)[1].strip() for s in text.splitlines() if s.startswith('model name')),'unavailable')
    mhz=next((s.split(':',1)[1].strip() for s in text.splitlines() if s.startswith('cpu MHz')),'unavailable')
    return dict(research_date='2026-12-15',timezone='Asia/Tokyo',recorded_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,executable=sys.executable,platform=platform.platform(),cpu=cpu,reported_mhz=mhz,effective_clock='unmeasured',gpu='not used',numpy=np.__version__,blas=threadpool_info(),precision='float64',batch=BATCH,horizon=STEPS,width=N,workers=workers,threads_per_worker=1,backend='NumPy OpenBLAS, no JIT or autograd',seeds=list(SEEDS),data_seed=DATA_SEED,core_sha256=filehash(REPO/'arc/core.py'),control_plan_sha256=filehash(ROOT/'CONTROL_PLAN.md'),control_script_sha256=filehash(Path(__file__)),parent_plan_sha256=filehash(ROOT.parent/'PLAN.md'),parent_experiment_sha256=filehash(ROOT.parent/'experiment.py'),baseline_commit='d88c382a0592202f9cce76b9206348d219532017',timing_note='Concurrent phase timings; not isolated hardware benchmark')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);args=ap.parse_args()
    for name in ('data','models','initial'):(ROOT/name).mkdir(exist_ok=True)
    get_data()
    ep=ROOT/'environment.json'
    if not ep.exists():write_json(ep,environment(args.workers))
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(group,seed) for seed in SEEDS]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
    execution=dict(finished=True,groups=len(SEEDS),phases=35,wall_seconds=time.perf_counter()-start)
    write_json(ROOT/'execution.json',execution);print(json.dumps(execution),flush=True)

if __name__=='__main__':main()

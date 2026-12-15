"""Predeclared dense ARC transfer study; no hidden targets or circuit masks."""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import sys, json, time, hashlib, platform, argparse, csv
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
sys.path.insert(0, str(REPO))
from arc.core import rollout, loss_grad, adam_update, AdamState

WIDTHS = {"explore": (14,28,56,112), "confirm": (14,56)}
SEEDS = {"explore": tuple(range(2026121511,2026121514)), "confirm": tuple(range(2026121611,2026121616))}
DATA_SEED = {"explore": 2026121501, "confirm": 2026121601}
ACQUISITION = ("scratch_target", "transfer_related", "transfer_unrelated", "joint_related", "joint_unrelated", "retain_related", "retain_unrelated")
CAP_SOURCE, CAP_ACQUIRE, BATCH, STEPS = 1000, 6000, 32, 3
GATE, LR, AMP = 0.01, 0.001, 0.5

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

def source_coord(mode):
    return 1 if "unrelated" in mode else 0

def targets(raw, coord):
    return np.column_stack((AMP*raw[:,coord]**2, AMP*raw[:,0]**4))

def embed(raw, n):
    x=np.zeros((len(raw),n), dtype=np.float64); x[:,:2]=raw
    return x

def teacher(kind, n=14):
    """Sparse witness ONLY; never used by the learner."""
    w=np.zeros((n,n)); a=AMP
    if kind=="related":
        w[12,0]=a/np.sqrt(2); w[13,0]=-a/np.sqrt(2)
        w[12,12:14]=np.sqrt(2)/a; w[13,12:14]=-np.sqrt(2)/a
    elif kind=="unrelated":
        # First output v²; new target u⁴. Feature coordinates are never forced on students.
        w[2,1]=.5; w[3,1]=-.5; w[4,0]=.5; w[5,0]=-.5
        w[6,4:6]=2; w[7,4:6]=-2
        w[12,[2,3,6,7]]=2*np.sqrt(2)*a; w[13,[2,3,6,7]]=-2*np.sqrt(2)*a
    else:
        raise ValueError(kind)
    return w

def get_data(stage):
    path=ROOT/"data"/(stage+".npz")
    if not path.exists():
        rng=np.random.default_rng(DATA_SEED[stage])
        raw=rng.uniform(-1,1,(4608,2))
        assert len(np.unique(raw,axis=0))==len(raw)
        np.savez_compressed(path, train=raw[:2048], validation=raw[2048:2560], test=raw[2560:], seed=DATA_SEED[stage])
    with np.load(path) as d:
        return {k:d[k].copy() for k in ("train","validation","test")}

def checkpoint_marks(n, cap, pre_steps):
    marks={0,25,50,100,200,400,750,1000,1500,2000,3000,4000,5000,6000,375,93,cap}
    total=int(CAP_ACQUIRE*(14/n)**2)
    if total>=pre_steps:
        marks.add(total-pre_steps)
    return sorted(x for x in marks if 0<=x<=cap)

def metric(w,x,y,iv):
    p=rollout(x,w,STEPS)[:,[1,2]]
    return np.mean((p-y)**2,axis=0)*iv

def run_phase(stage,n,seed,mode,initial_w,data,pre_steps=0):
    rid=f"{stage}_n{n}_s{seed}_{mode}"
    result_path=ROOT/"models"/(rid+".json")
    model_path=ROOT/"models"/(rid+".npz")
    if result_path.exists():
        with np.load(model_path) as f: w=f["final_w"].copy()
        return w,json.loads(result_path.read_text())
    coord=source_coord(mode)
    source=mode.startswith("source_")
    active=np.array([True,False] if source else ([False,True] if mode in ("scratch_target","transfer_related","transfer_unrelated") else [True,True]))
    times=np.array([1,2]); times[~active]=-1
    cap=CAP_SOURCE if source else CAP_ACQUIRE
    ys={split:targets(raw,coord) for split,raw in data.items()}
    xs={split:embed(raw,n) for split,raw in data.items()}
    iv=1/ys["train"].var(axis=0)
    # All phases of a paired seed use the same minibatch sequence, reset at phase start.
    rng=np.random.default_rng(seed+900000)
    w=initial_w.copy(); opt=AdamState.zeros(w)
    marks=checkpoint_marks(n,cap,pre_steps)
    checkpoint_weights=[]; history=[]; first_gate=None; first_target=None; clipped=0
    passed_previously=False; lost_gate=False
    t0=time.perf_counter(); training_seconds=0.0; status="complete"
    def record(step):
        nonlocal first_gate, first_target, passed_previously, lost_gate
        tr=metric(w,xs["train"],ys["train"],iv)
        va=metric(w,xs["validation"],ys["validation"],iv)
        yes=bool(np.max(va[active])<=GATE)
        if yes and first_gate is None: first_gate=step
        if va[1]<=GATE and first_target is None: first_target=step
        if passed_previously and not yes: lost_gate=True
        passed_previously=passed_previously or yes
        history.append(dict(update=step,total_updates=step+pre_steps,train_source_nmse=float(tr[0]),train_target_nmse=float(tr[1]),val_source_nmse=float(va[0]),val_target_nmse=float(va[1]),active_gate=yes,elapsed_seconds=time.perf_counter()-t0,training_seconds=training_seconds))
        checkpoint_weights.append(w.copy())
    record(0)
    last=0
    for step in range(1,cap+1):
        idx=rng.integers(0,len(xs["train"]),BATCH)
        t1=time.perf_counter()
        loss,g=loss_grad(xs["train"][idx],ys["train"][idx],w,STEPS,times,iv)
        if not np.isfinite(loss) or not np.all(np.isfinite(g)):
            status="nonfinite";break
        clipped+=int(np.linalg.norm(g)>1)
        w,opt=adam_update(w,opt,g,lr=LR,clip=1.0)
        training_seconds+=time.perf_counter()-t1
        last=step
        if step in marks: record(step)
    if last not in [h["update"] for h in history]: record(last)
    te=metric(w,xs["test"],ys["test"],iv)
    cont=rollout(xs["test"],w,4)[:,3]
    target8=AMP*data["test"][:,0]**8
    var8=float(np.var(AMP*data["train"][:,0]**8))
    continuation=float(np.mean((cont-target8)**2)/var8)
    result=dict(run_id=rid,stage=stage,N=n,P=n*n,seed=seed,mode=mode,source_coord=coord,active_outputs=active.astype(int).tolist(),cap=cap,updates=last,pretraining_updates=pre_steps,first_gate=first_gate,first_target_gate=first_target,gate_censored=first_gate is None,target_gate_censored=first_target is None,lost_gate_after_pass=lost_gate,status=status,test_source_nmse=float(te[0]),test_target_nmse=float(te[1]),test_active_pass=bool(np.max(te[active])<=GATE),test_target_pass=bool(te[1]<=GATE),test_source_pass=bool(te[0]<=GATE),test_continuation8_nmse=continuation,test_continuation8_pass=continuation<=GATE,elapsed_seconds=time.perf_counter()-t0,training_seconds=training_seconds,clip_fraction=clipped/max(last,1),phase_training_MAC=3*BATCH*STEPS*n*n*last,total_training_MAC=3*BATCH*STEPS*n*n*(last+pre_steps),gate_phase_MAC=None if first_gate is None else 3*BATCH*STEPS*n*n*first_gate,gate_total_MAC=None if first_gate is None else 3*BATCH*STEPS*n*n*(first_gate+pre_steps),inverse_variance=iv.tolist(),history=history)
    np.savez_compressed(model_path,initial_w=initial_w,final_w=w,checkpoint_weights=np.array(checkpoint_weights),checkpoint_updates=np.array([h["update"] for h in history]),adam_m=opt.m,adam_v=opt.v,adam_step=opt.step)
    write_json(result_path,result)
    return w,result

def run_group(args):
    stage,n,seed=args
    threadpool_limits(limits=1)
    data=get_data(stage)
    rng=np.random.default_rng(seed)
    q,r=np.linalg.qr(rng.normal(size=(n,n)))
    initial=q*np.where(np.diag(r)>=0,1.0,-1.0)
    np.savez_compressed(ROOT/"initial"/f"{stage}_n{n}_s{seed}.npz",w=initial)
    sources={}
    summaries=[]
    for mode in ("source_related","source_unrelated"):
        w,res=run_phase(stage,n,seed,mode,initial,data)
        sources[mode]=w;summaries.append({k:res[k] for k in ("mode","first_gate","test_target_nmse","test_source_nmse")})
    for mode in ACQUISITION:
        pre=mode.startswith("transfer_") or mode.startswith("retain_")
        source_name="source_unrelated" if "unrelated" in mode else "source_related"
        w0=sources[source_name] if pre else initial
        _,res=run_phase(stage,n,seed,mode,w0,data,CAP_SOURCE if pre else 0)
        summaries.append({k:res[k] for k in ("mode","first_gate","test_target_nmse","test_source_nmse")})
    return dict(stage=stage,N=n,seed=seed,results=summaries)

def environment(workers):
    info=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    model=next((s.split(':',1)[1].strip() for s in info.splitlines() if s.startswith('model name')),'unavailable')
    mhz=next((s.split(':',1)[1].strip() for s in info.splitlines() if s.startswith('cpu MHz')),'unavailable')
    return dict(user_date="2026-12-15",timezone="Asia/Tokyo",recorded_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,executable=sys.executable,platform=platform.platform(),cpu=model,cpu_reported_mhz=mhz,effective_clock="unmeasured; /proc MHz is informational, not workload frequency",gpu="not used",numpy=np.__version__,blas=threadpool_info(),precision="float64",batch=BATCH,horizon=STEPS,workers=workers,threads_per_worker=1,backend="NumPy OpenBLAS, no JIT or autograd",core_sha256=hashlib.sha256((REPO/'arc/core.py').read_bytes()).hexdigest(),plan_sha256=hashlib.sha256((ROOT/'PLAN.md').read_bytes()).hexdigest(),baseline_commit="d88c382a0592202f9cce76b9206348d219532017",timing_note="phase elapsed includes metrics; training_seconds includes BPTT+Adam; concurrent elapsed, not isolated inference benchmark")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["explore","confirm","all"]);ap.add_argument("--workers",type=int,default=3);args=ap.parse_args()
    for d in ("data","models","initial","diagnostics"): (ROOT/d).mkdir(exist_ok=True)
    if not (ROOT/'environment.json').exists(): write_json(ROOT/'environment.json',environment(args.workers))
    stages=("explore","confirm") if args.stage=="all" else (args.stage,)
    for st in stages: get_data(st)
    jobs=[(st,n,seed) for st in stages for n in WIDTHS[st] for seed in SEEDS[st]]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_group,j):j for j in jobs}
        for f in as_completed(futures):
            r=f.result(); print(json.dumps(r),flush=True)
    print(json.dumps(dict(finished=True,groups=len(jobs),wall_seconds=time.perf_counter()-start)),flush=True)

if __name__=="__main__": main()

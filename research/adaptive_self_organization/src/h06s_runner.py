"""H06/R05 circuit-sharing and strong movement-cost intervention runner (18 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs, forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h06_sharing_intervention_v1"; CONFIG_PATH=ROOT/"configs"/"h06_sharing_intervention_v1.json"; MANIFEST_PATH=EXP_OUT/"h06s_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_sharing_intervention_v1")); VERSION="h06_sharing_intervention_v1"; HIDDEN=list(range(12))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed(raw,width):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
def initial_w(width,seed):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(width,width))); return q*np.where(np.diag(r)>=0,1.0,-1.0)
def lowrank_init(width,r,seed):
    q,_=np.linalg.qr(initial_w(width,seed)); u,s,vt=np.linalg.svd(q,full_matrices=False); sr=np.sqrt(s[:r]); return u[:,:r]*sr[None,:],sr[:,None]*vt[:r,:]
def adam_multi(params,opts,grads,lr):
    norm=math.sqrt(sum(float(np.dot(g.ravel(),g.ravel())) for g in grads))
    if not math.isfinite(norm): raise FloatingPointError("non-finite grad norm")
    sc=min(1.0,1.0/max(norm,1e-12)); t=opts[0]["step"]+1; out=[]
    for p,opt,g in zip(params,opts,grads):
        gs=g*sc; m=0.9*opt["m"]+0.1*gs; v=0.999*opt["v"]+0.001*gs*gs
        newp=p-lr*(m/(1.0-0.9**t))/(np.sqrt(v/(1.0-0.999**t))+1e-8)
        opt.update(m=m,v=v,step=t); out.append(newp)
    return out,norm
def nmse(pred,target,inv,active):
    r=pred[:,list(active)]-target; return np.mean(r*r,axis=0)*inv
def forward_intervene(x,w,c,neuron_ablate=None,temporal_boundary=None):
    c0f,c1f,c2f,c3f=_poly_coeffs(c); base=_index_base(x.shape[1],c.shape[0]); out=np.empty((len(x),6),dtype=np.float64); h=np.array(x,dtype=np.float64,copy=True)
    for step in range(6):
        z=h@w.T; _finite_computation(z,"preactivation"); h=_phi0_value(z); poly,_,_=_interval_data(z,base,c0f,c1f,c2f,c3f,False); h=h+poly
        if neuron_ablate is not None: h[:,neuron_ablate]=0.0
        if temporal_boundary is not None and step==temporal_boundary: h[:,HIDDEN]=0.0
        out[:,step]=(h[:,READ[0]]-h[:,READ[1]])/SQRT2
    return out
def entropy_eff(pos):
    s=float(pos.sum())
    if s<=0: return 0.0,0.0
    q=pos/s; nz=q[q>0]; return float(np.exp(-np.sum(nz*np.log(nz)))),float(q.max())
def diagnostics(x_val,y_val,inv,active,w,c,thresh):
    base=nmse(forward_intervene(x_val,w,c),y_val,inv,active); I=np.empty((12,3))
    for idx,j in enumerate(HIDDEN): I[idx]=nmse(forward_intervene(x_val,w,c,neuron_ablate=j),y_val,inv,active)-base
    mean_imp=I.mean(axis=1); n_eff,_=entropy_eff(np.maximum(mean_imp,0.0)); profiles=[]
    for k in range(3):
        pos=np.maximum(I[:,k],0.0); s=float(pos.sum()); profiles.append(pos/s if s>0 else np.zeros(12))
    ov=[]
    for a in range(3):
        for b in range(a+1,3): ov.append(float(np.sum(np.minimum(profiles[a],profiles[b]))))
    sig=[]
    for k in range(3):
        pos=np.maximum(I[:,k],0.0); s=float(pos.sum()); sig.append(set(int(j) for j in range(12) if s>0 and I[j,k]>0 and I[j,k]>=thresh*s))
    shared=int(sum(1 for j in range(12) if sum(1 for k in range(3) if j in sig[k])>=2)); T=np.empty((5,3))
    for t in range(5): T[t]=nmse(forward_intervene(x_val,w,c,temporal_boundary=t),y_val,inv,active)-base
    mt=T.mean(axis=1); eff_paths,_=entropy_eff(np.maximum(mt,0.0)); sv=np.linalg.svd(w,compute_uv=False); p=sv*sv/max(float(np.sum(sv*sv)),1e-300); nz=p[p>0]; eff_rank=float(np.exp(-np.sum(nz*np.log(nz)))) if len(nz) else 0.0
    return {"w_l1_mass":float(np.mean(np.abs(w))),"effective_rank_w":eff_rank,"effective_neurons":n_eff,"effective_temporal_paths":eff_paths,"output_profile_overlap_mean":float(np.mean(ov)),"shared_neurons_count":shared}
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/man["dataset"]["path"]
    if raw_hash(ds)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); upd,batch,lr,gate,ev=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"]); clip=float(cfg["clip"]); r=int(cfg["lowrank_r"]); mu=float(cfg["mu_wire"]); thresh=float(cfg["shared_neuron_threshold"])
    raw={s:data[f"raw_{s}"] for s in ("train","validation","test")}; x={s:embed(raw[s],width) for s in ("train","validation","test")}
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]; total=len(cfg["arms"])*len(cfg["families"])*len(cfg["model_seeds"])
    for arm in cfg["arms"]:
        for family in cfg["families"]:
            y={s:data[f"{family}_{s}"] for s in ("train","validation","test")}; inv=1.0/y["train"].var(axis=0,ddof=0)
            for seed in cfg["model_seeds"]:
                seed=int(seed); rid=f"H06S_{arm}_{family}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time(); rng=np.random.default_rng(seed+900000); hist=[]; penalty_sum=0.0
                if arm=="SHARED_LOWRANK_R7": U,V=lowrank_init(width,r,seed); c=np.zeros((width,8)); params=[U,V,c]; w_for_eval=lambda: params[0]@params[1]
                else:
                    w=initial_w(width,seed); c=np.zeros((width,8)); params=[w,c]; w_for_eval=lambda: params[0]
                opts=[{"m":np.zeros_like(p),"v":np.zeros_like(p),"step":0} for p in params]
                def evs(s):
                    ww=w_for_eval(); return [float(v) for v in nmse(kernel_forward(x[s],ww,params[-1],horizon,"A2"),y[s],inv,active)]
                hist.append({"update":0,"val_nmse":evs("validation")})
                for step in range(1,upd+1):
                    idx=rng.integers(0,len(x["train"]),batch); ww=w_for_eval(); loss,gw,gc=kernel_loss_grad(x["train"][idx],y["train"][idx],ww,params[-1],horizon,active,inv,"A2",compute_grad_c=True)
                    if not math.isfinite(float(loss)): raise FloatingPointError("non-finite loss")
                    if arm=="SHARED_LOWRANK_R7":
                        gU=gw@params[1].T; gV=params[0].T@gw; grads=[gU,gV,gc]
                    elif arm=="MOVE_COST_MU05":
                        pen=float(np.mean(np.abs(ww))); gw=gw+mu*np.sign(ww)/(width*width); penalty_sum+=mu*pen; grads=[gw,gc]
                    else: grads=[gw,gc]
                    params,norm=adam_multi(params,opts,grads,lr)
                    if not all(np.all(np.isfinite(p)) for p in params): raise FloatingPointError("non-finite params")
                    if step%ev==0:
                        vm=evs("validation"); hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
                ww=w_for_eval(); c=params[-1]; fv=evs("validation"); ft=evs("test"); diag=diagnostics(x["validation"],y["validation"],inv,active,ww,c,thresh)
                ck=ARCHIVE/"checkpoints"/f"{rid}.npz"; payload={"w":ww,"c":c,"update":np.array(upd,dtype=np.int64)}
                if arm=="SHARED_LOWRANK_R7": payload["U"]=params[0]; payload["V"]=params[1]
                np.savez_compressed(ck,**payload); cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
                rec={"run_id":rid,"version":VERSION,"arm":arm,"family":family,"seed":seed,"width":width,"horizon":horizon,"status":"ok","updates_completed":upd,"batch":batch,"learning_rate":lr,"mu_wire":mu,"lowrank_r":r,"gate":gate,"params":int(sum(p.size for p in params)),"analytic_mac_per_example":int(horizon*width*width),"final_val_nmse":fv,"final_test_nmse":ft,"final_val_pass":bool(np.all(np.array(fv)<=gate)),"final_test_pass":bool(np.all(np.array(ft)<=gate)),"final_val_mean":float(np.mean(fv)),"final_test_mean":float(np.mean(ft)),"penalty_sum":penalty_sum,"diagnostics":diag,"validation_history":hist,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.npz","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
                (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
                print(f"[{len(records)}/{total}] {rid} pass={rec['final_test_pass']} test_mean={rec['final_test_mean']:.3e} l1={diag['w_l1_mass']:.4f} effN={diag['effective_neurons']:.3f} effT={diag['effective_temporal_paths']:.3f} rank={diag['effective_rank_w']:.2f} cpu={cpu:.2f}s",flush=True)
    fields=["run_id","arm","family","seed","final_val_pass","final_test_pass","final_val_mean","final_test_mean","w_l1_mass","effective_rank_w","effective_neurons","effective_temporal_paths","output_profile_overlap_mean","shared_neurons_count","params","cpu_seconds","checkpoint","checkpoint_sha256"]
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
        for r in records:
            row={"run_id":r["run_id"],"arm":r["arm"],"family":r["family"],"seed":r["seed"],"final_val_pass":r["final_val_pass"],"final_test_pass":r["final_test_pass"],"final_val_mean":f"{r['final_val_mean']:.17g}","final_test_mean":f"{r['final_test_mean']:.17g}","params":r["params"],"cpu_seconds":f"{r['cpu_seconds']:.17g}","checkpoint":r["checkpoint"],"checkpoint_sha256":r["checkpoint_sha256"]}
            for k in ["w_l1_mass","effective_rank_w","effective_neurons","effective_temporal_paths","output_profile_overlap_mean","shared_neurons_count"]: row[k]=f"{r['diagnostics'][k]:.17g}"
            wr.writerow(row)
    per_arm={}; per_arm_by_family={}
    for arm in cfg["arms"]:
        rs=[r for r in records if r["arm"]==arm]; per_arm[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"median_w_l1_mass":float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rs])),"median_effective_rank_w":float(statistics.median([r["diagnostics"]["effective_rank_w"] for r in rs])),"median_effective_neurons":float(statistics.median([r["diagnostics"]["effective_neurons"] for r in rs])),"median_effective_temporal_paths":float(statistics.median([r["diagnostics"]["effective_temporal_paths"] for r in rs])),"median_output_profile_overlap_mean":float(statistics.median([r["diagnostics"]["output_profile_overlap_mean"] for r in rs])),"median_shared_neurons_count":float(statistics.median([r["diagnostics"]["shared_neurons_count"] for r in rs])),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
        per_arm_by_family[arm]={}
        for fam in cfg["families"]:
            rf=[r for r in records if r["arm"]==arm and r["family"]==fam]; per_arm_by_family[arm][fam]={"n":len(rf),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rf)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rf])),"median_w_l1_mass":float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rf])),"median_effective_neurons":float(statistics.median([r["diagnostics"]["effective_neurons"] for r in rf])),"median_effective_temporal_paths":float(statistics.median([r["diagnostics"]["effective_temporal_paths"] for r in rf]))}
    b,lr7,mv=per_arm["DENSE_BASELINE"],per_arm["SHARED_LOWRANK_R7"],per_arm["MOVE_COST_MU05"]
    lrq=bool(lr7["final_test_pass_count"]>=b["final_test_pass_count"] and lr7["median_final_test_mean"]<=1.25*b["median_final_test_mean"]+1e-4); lrr=bool(lr7["median_effective_rank_w"]<b["median_effective_rank_w"]); lrn=bool(lr7["median_effective_neurons"]<=b["median_effective_neurons"]); lr_supported=bool(lrq and lrr and lrn)
    mq=bool(mv["final_test_pass_count"]>=b["final_test_pass_count"]); mw=bool(mv["median_w_l1_mass"]<b["median_w_l1_mass"]); mn=bool(mv["median_effective_neurons"]<b["median_effective_neurons"]); mt=bool(mv["median_effective_temporal_paths"]<b["median_effective_temporal_paths"]); mv_supported=bool(mq and mw and mn and mt)
    verdicts={"lowrank_sharing":"H06_LOWRANK_SHARING_SUPPORTED" if lr_supported else "H06_LOWRANK_SHARING_NOT_SUPPORTED","strong_move_cost":"H06_STRONG_MOVE_COST_SUPPORTED" if mv_supported else "H06_STRONG_MOVE_COST_NOT_SUPPORTED"}
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_sharing_intervention","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":18,"prior_learning_attempts":1550,"cumulative_learning_attempts":1568,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"per_arm":per_arm,"per_arm_by_family":per_arm_by_family,"criteria":{"lowrank":{"quality_preserved":lrq,"effective_rank_lower":lrr,"effective_neurons_le_baseline":lrn},"strong_move_cost":{"pass_ge_baseline":mq,"wire_mass_lower":mw,"effective_neurons_lower":mn,"effective_temporal_paths_lower":mt}},"verdicts":verdicts,"limits":"Width14 K1 A2, two synthetic tasks, 3 fresh seeds, 6000 updates, one low-rank rank7 structural sharing setting and one stronger mu=0.5 dense L1 setting, CPU only; causal proxies not full circuit discovery/movement-cost economics; low-rank W_eff still dense at inference (no inference speed claim); no broad H06/R05/H04/H14/R12/final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"verdicts":verdicts,"criteria":analysis["criteria"],"per_arm":per_arm},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

"""H06/R05 shared-model vs duplicated-model multi-task intervention runner (9 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h06_multitask_sharing_v1"; CONFIG_PATH=ROOT/"configs"/"h06_multitask_sharing_v1.json"; MANIFEST_PATH=EXP_OUT/"h06ms_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_multitask_sharing_v1")); VERSION="h06_multitask_sharing_v1"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed(raw,width,task_id=None):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]
    if task_id is not None: x[:,2+task_id]=0.5
    return x
def initial_w(width,seed):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(width,width))); return q*np.where(np.diag(r)>=0,1.0,-1.0)
def adaptive_adam(w,c,opt,gw,gc,lr):
    norm=math.sqrt(float(np.dot(gw.ravel(),gw.ravel()))+float(np.dot(gc.ravel(),gc.ravel()))); sc=min(1.0,1.0/max(norm,1e-12)); t=opt["step"]+1; g_w,g_c=gw*sc,gc*sc
    m_w=0.9*opt["m_w"]+0.1*g_w; v_w=0.999*opt["v_w"]+0.001*g_w*g_w; nw=w-lr*(m_w/(1.0-0.9**t))/(np.sqrt(v_w/(1.0-0.999**t))+1e-8)
    m_c=0.9*opt["m_c"]+0.1*g_c; v_c=0.999*opt["v_c"]+0.001*g_c*g_c; nc=c-lr*(m_c/(1.0-0.9**t))/(np.sqrt(v_c/(1.0-0.999**t))+1e-8)
    opt.update(m_w=m_w,v_w=v_w,m_c=m_c,v_c=v_c,step=t); return nw,nc
def nmse(pred,target,inv,active):
    cols=list(range(pred.shape[1])) if pred.shape[1]==len(active) else list(active); r=pred[:,cols]-target; return np.mean(r*r,axis=0)*inv
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/man["dataset"]["path"]
    if raw_hash(ds)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); raw={s:data[f"raw_{s}"] for s in ("train","validation","test")}; y={t:{s:data[f"{t}_{s}"] for s in ("train","validation","test")} for t in ("taskA","taskB")}; inv={t:1.0/y[t]["train"].var(axis=0,ddof=0) for t in ("taskA","taskB")}
    width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); upd,batch,lr,gate,ev=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"])
    x_single={s:embed(raw[s],width) for s in ("train","validation","test")}; x_task={t:{s:embed(raw[s],width,i) for s in ("train","validation","test")} for i,t in enumerate(("taskA","taskB"))}
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]; total=3*len(cfg["model_seeds"])
    def save(rid,group,seed,w,c,wall,cpu,extra):
        ck=ARCHIVE/"checkpoints"/f"{rid}.npz"; np.savez_compressed(ck,w=w,c=c,update=np.array(upd,dtype=np.int64)); rec={"run_id":rid,"version":VERSION,"group":group,"seed":seed,"status":"ok","updates":upd,"width":width,"horizon":horizon,"gate":gate,"params":int(w.size+c.size),"w_abs_sum":float(np.sum(np.abs(w))),"w_l1_mass":float(np.mean(np.abs(w))),"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.npz","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
        rec.update(extra); (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
    def train_dedicated(task,group,rid,seed):
        wall0,cpu0=time.perf_counter(),time.process_time(); w=initial_w(width,seed); c=np.zeros((width,8)); opt={"m_w":np.zeros_like(w),"v_w":np.zeros_like(w),"m_c":np.zeros_like(c),"v_c":np.zeros_like(c),"step":0}; rng=np.random.default_rng(seed+900000); hist=[]
        def evs(s): return [float(v) for v in nmse(kernel_forward(x_single[s],w,c,horizon,"A2"),y[task][s],inv[task],active)]
        hist.append({"update":0,"val_nmse":evs("validation")})
        for step in range(1,upd+1):
            idx=rng.integers(0,len(x_single["train"]),batch); loss,gw,gc=kernel_loss_grad(x_single["train"][idx],y[task]["train"][idx],w,c,horizon,active,inv[task],"A2"); w,c=adaptive_adam(w,c,opt,gw,gc,lr)
            if step%ev==0: vm=evs("validation"); hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
        fv=evs("validation"); ft=evs("test"); cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
        save(rid,group,seed,w,c,wall,cpu,{"task":task,"final_val_nmse":fv,"final_test_nmse":ft,"final_val_pass":bool(np.all(np.array(fv)<=gate)),"final_test_pass":bool(np.all(np.array(ft)<=gate)),"final_val_mean":float(np.mean(fv)),"final_test_mean":float(np.mean(ft)),"history":hist}); print(f"[{len(records)}/{total}] {rid} pass={bool(np.all(np.array(ft)<=gate))} mean={float(np.mean(ft)):.3e} cpu={cpu:.2f}s",flush=True)
    def train_shared(rid,seed):
        wall0,cpu0=time.perf_counter(),time.process_time(); w=initial_w(width,seed); c=np.zeros((width,8)); opt={"m_w":np.zeros_like(w),"v_w":np.zeros_like(w),"m_c":np.zeros_like(c),"v_c":np.zeros_like(c),"step":0}; rng=np.random.default_rng(seed+900000); hist=[]
        def eval_task(t):
            s="validation"; nm=nmse(kernel_forward(x_task[t][s],w,c,horizon,"A2"),y[t][s],inv[t],active); return [float(v) for v in nm]
        hist.append({"update":0,"val_nmse":{"taskA":eval_task("taskA"),"taskB":eval_task("taskB")}})
        for step in range(1,upd+1):
            gws=[]; gcs=[]; losses=[]
            for t in ("taskA","taskB"):
                idx=rng.integers(0,len(x_single["train"]),batch); loss,gw,gc=kernel_loss_grad(x_task[t]["train"][idx],y[t]["train"][idx],w,c,horizon,active,inv[t],"A2"); gws.append(gw); gcs.append(gc); losses.append(float(loss))
            w,c=adaptive_adam(w,c,opt,(gws[0]+gws[1])/2.0,(gcs[0]+gcs[1])/2.0,lr)
            if step%ev==0: hist.append({"update":step,"val_nmse":{"taskA":eval_task("taskA"),"taskB":eval_task("taskB")},"val_pass":{"taskA":bool(np.all(np.array(eval_task("taskA"))<=gate)),"taskB":bool(np.all(np.array(eval_task("taskB"))<=gate))}})
        out={}
        for t in ("taskA","taskB"):
            fv=[float(v) for v in nmse(kernel_forward(x_task[t]["validation"],w,c,horizon,"A2"),y[t]["validation"],inv[t],active)]; ft=[float(v) for v in nmse(kernel_forward(x_task[t]["test"],w,c,horizon,"A2"),y[t]["test"],inv[t],active)]; out[t]={"val_nmse":fv,"test_nmse":ft,"val_pass":bool(np.all(np.array(fv)<=gate)),"test_pass":bool(np.all(np.array(ft)<=gate)),"val_mean":float(np.mean(fv)),"test_mean":float(np.mean(ft))}
        cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0; save(rid,"SHARED_TASK_COND",seed,w,c,wall,cpu,{"task":"both","final_by_task":out,"final_val_pass":bool(out["taskA"]["val_pass"] and out["taskB"]["val_pass"]),"final_test_pass":bool(out["taskA"]["test_pass"] and out["taskB"]["test_pass"]),"final_val_mean":float(np.mean([out["taskA"]["val_mean"],out["taskB"]["val_mean"]])),"final_test_mean":float(np.mean([out["taskA"]["test_mean"],out["taskB"]["test_mean"]])),"history":hist}); print(f"[{len(records)}/{total}] {rid} passA={out['taskA']['test_pass']} passB={out['taskB']['test_pass']} meanA={out['taskA']['test_mean']:.3e} meanB={out['taskB']['test_mean']:.3e} cpu={cpu:.2f}s",flush=True)
    for seed in cfg["model_seeds"]:
        seed=int(seed); train_dedicated("taskA","DEDICATED_A",f"H06MS_DEDICATED_A_s{seed}",seed); train_dedicated("taskB","DEDICATED_B",f"H06MS_DEDICATED_B_s{seed}",seed); train_shared(f"H06MS_SHARED_TASK_COND_s{seed}",seed)
    fields=["run_id","group","seed","task","final_val_pass","final_test_pass","final_val_mean","final_test_mean","params","w_abs_sum","w_l1_mass","cpu_seconds","checkpoint","checkpoint_sha256"]
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
        for r in records: wr.writerow({k:(f"{r[k]:.17g}" if isinstance(r[k],float) else r.get(k,"")) for k in fields})
    by_seed={}
    for seed in cfg["model_seeds"]:
        seed=int(seed); A=next(r for r in records if r["group"]=="DEDICATED_A" and r["seed"]==seed); B=next(r for r in records if r["group"]=="DEDICATED_B" and r["seed"]==seed); S=next(r for r in records if r["group"]=="SHARED_TASK_COND" and r["seed"]==seed)
        ded_avg=0.5*(A["final_test_mean"]+B["final_test_mean"]); sh_avg=0.5*(S["final_by_task"]["taskA"]["test_mean"]+S["final_by_task"]["taskB"]["test_mean"]); by_seed[str(seed)]={"dedicated_A_test_mean":A["final_test_mean"],"dedicated_B_test_mean":B["final_test_mean"],"dedicated_avg":ded_avg,"shared_A_test_mean":S["final_by_task"]["taskA"]["test_mean"],"shared_B_test_mean":S["final_by_task"]["taskB"]["test_mean"],"shared_avg":sh_avg,"ratio_shared_over_dedicated_avg":sh_avg/max(ded_avg,1e-300),"dedicated_total_params":A["params"]+B["params"],"shared_params":S["params"],"dedicated_total_wiring_abs":A["w_abs_sum"]+B["w_abs_sum"],"shared_total_wiring_abs":S["w_abs_sum"],"shared_both_test_pass":bool(S["final_by_task"]["taskA"]["test_pass"] and S["final_by_task"]["taskB"]["test_pass"]),"dedicated_task_pass_count":int(A["final_test_pass"])+int(B["final_test_pass"]),"shared_task_pass_count":int(S["final_by_task"]["taskA"]["test_pass"])+int(S["final_by_task"]["taskB"]["test_pass"])}
    ded_pass=sum(by_seed[str(s)]["dedicated_task_pass_count"] for s in cfg["model_seeds"]); sh_pass=sum(by_seed[str(s)]["shared_task_pass_count"] for s in cfg["model_seeds"]); ratios=[by_seed[str(s)]["ratio_shared_over_dedicated_avg"] for s in cfg["model_seeds"]]
    ded_params=by_seed[str(cfg["model_seeds"][0])]["dedicated_total_params"]; sh_params=by_seed[str(cfg["model_seeds"][0])]["shared_params"]; ded_wire_med=float(statistics.median([by_seed[str(s)]["dedicated_total_wiring_abs"] for s in cfg["model_seeds"]])); sh_wire_med=float(statistics.median([by_seed[str(s)]["shared_total_wiring_abs"] for s in cfg["model_seeds"]]))
    crit={"shared_pass_ge_dedicated":bool(sh_pass>=ded_pass),"median_ratio_le_1p25":bool(float(statistics.median(ratios))<=1.25),"at_least_2of3_ratio_le_1p25":bool(sum(r<=1.25 for r in ratios)>=2),"shared_params_le_dedicated":bool(sh_params<=ded_params),"shared_wiring_le_dedicated":bool(sh_wire_med<=ded_wire_med)}; verdict="H06_MULTITASK_SHARING_SUPPORTED" if all(crit.values()) else "H06_MULTITASK_SHARING_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_sharing_intervention","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":9,"prior_learning_attempts":1751,"cumulative_learning_attempts":1760,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"per_seed":by_seed,"summary":{"dedicated_task_pass_count":ded_pass,"shared_task_pass_count":sh_pass,"dedicated_total_params":ded_params,"shared_params":sh_params,"median_dedicated_total_wiring_abs":ded_wire_med,"median_shared_total_wiring_abs":sh_wire_med,"median_shared_over_dedicated_avg_ratio":float(statistics.median(ratios)),"ratio_values":ratios},"criteria":crit,"verdict":verdict,"limits":"One width14 K1 A2, two composite tasks sharing quadratic basis, 3 fresh seeds, 5000 updates, task-channel input extension, CPU only; sharing = task-conditioned reuse of one small model/wiring table vs literal duplication of two models; no build/duplication/move/transport costs, contention, centralize-vs-decentralize economics or arbitrary task pairs; broad H06/R05/final targets remain NOT_VERIFIED."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"verdict":verdict,"criteria":crit,"summary":analysis["summary"],"per_seed":by_seed},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

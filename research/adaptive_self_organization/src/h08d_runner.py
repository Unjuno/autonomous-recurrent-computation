"""H08/R07 autonomous multi-task basis transfer probe v4 runner (15 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h08_autonomous_basis_v4"; CONFIG_PATH=ROOT/"configs"/"h08_autonomous_basis_v4.json"; MANIFEST_PATH=EXP_OUT/"h08d_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_autonomous_basis_v4")); VERSION="h08_autonomous_basis_v4"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed_task(raw,task_id,width):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; x[:,2+task_id]=0.5; return x
def initial_w(width,seed):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(width,width))); return q*np.where(np.diag(r)>=0,1.0,-1.0)
def adaptive_adam(w,c,opt,gw,gc,lr):
    norm=math.sqrt(float(np.dot(gw.ravel(),gw.ravel()))+float(np.dot(gc.ravel(),gc.ravel())))
    if not math.isfinite(norm): raise FloatingPointError("non-finite grad norm")
    sc=min(1.0,1.0/max(norm,1e-12)); t=opt["step"]+1; g_w,g_c=gw*sc,gc*sc
    m_w=0.9*opt["m_w"]+0.1*g_w; v_w=0.999*opt["v_w"]+0.001*g_w*g_w; nw=w-lr*(m_w/(1.0-0.9**t))/(np.sqrt(v_w/(1.0-0.999**t))+1e-8)
    m_c=0.9*opt["m_c"]+0.1*g_c; v_c=0.999*opt["v_c"]+0.001*g_c*g_c; nc=c-lr*(m_c/(1.0-0.9**t))/(np.sqrt(v_c/(1.0-0.999**t))+1e-8)
    opt.update(m_w=m_w,v_w=v_w,m_c=m_c,v_c=v_c,step=t); return nw,nc,norm
def nmse_outputs(pred,target,invvar,active):
    r=pred[:,list(active)]-target; return np.mean(r*r,axis=0)*invvar
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"pre-run text hash mismatch: {rel}")
    dp=ARCHIVE/man["dataset"]["path"]
    if raw_hash(dp)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(dp,allow_pickle=False)); width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); batch=int(cfg["batch"]); lr=float(cfg["learning_rate"]); gate=float(cfg["gate"]); ev=int(cfg["eval_interval"])
    task_ids={"P_task1":0,"P_task2":1,"P_task3":2,"Q_task1":0,"Q_task2":1}
    x={t:{s:embed_task(data[f"raw_{s}"],tid,width) for s in ("train","validation","test")} for t,tid in task_ids.items()}
    invvar={t:1.0/data[f"{t}_train"].var(axis=0,ddof=0) for t in task_ids}
    (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True)
    records=[]; rows=[]
    def row_from_rec(rec):
        cap=rec.get("captured") or {}
        return {"run_id":rec["run_id"],"group":rec["group"],"kind":rec["kind"],"seed":rec["seed"],"task":rec["task"],"updates":rec["updates"],"final_val_pass":rec.get("final_val_pass",rec.get("final_val_pass_all_tasks","")),"final_test_pass":rec.get("final_test_pass",rec.get("final_test_pass_all_tasks","")),"final_test_mean":f"{rec['final_test_mean']:.17g}" if rec.get("final_test_mean","")!="" else "","captured_test_pass":cap.get("test_pass",""),"captured_test_mean":f"{cap['test_mean']:.17g}" if cap.get("test_mean","")!="" else "","cpu_seconds":f"{rec['cpu_seconds']:.17g}","checkpoint":rec["checkpoint"],"checkpoint_sha256":rec["checkpoint_sha256"]}
    def existing(rid):
        rp=ARCHIVE/"records"/f"{rid}.json"; cp=ARCHIVE/"checkpoints"/f"{rid}.npz"
        if rp.is_file() and cp.is_file():
            rec=json.loads(rp.read_text(encoding="utf-8"))
            if rec.get("status")=="ok" and raw_hash(cp)==rec.get("checkpoint_sha256"): return rec
        return None
    def task_metric(w,c,task,split):
        nm=nmse_outputs(kernel_forward(x[task][split],w,c,horizon,"A2"),data[f"{task}_{split}"],invvar[task],active)
        return {"nmse":[float(v) for v in nm],"mean":float(np.mean(nm)),"pass":bool(np.all(nm<=gate))}
    def save_record(rid,group,kind,seed,task,tasks,updates,w,c,cpu,wall,snap=None,extra=None):
        ck=ARCHIVE/"checkpoints"/f"{rid}.npz"; payload={"w":w,"c":c,"update":np.array(updates,dtype=np.int64)}
        if snap is not None: payload["w_1000"]=snap[0]; payload["c_1000"]=snap[1]
        np.savez_compressed(ck,**payload); rec={"run_id":rid,"version":VERSION,"group":group,"kind":kind,"seed":seed,"task":task,"tasks":tasks,"status":"ok","updates":updates,"width":width,"horizon":horizon,"gate":gate,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.npz","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
        if extra: rec.update(extra)
        (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
        rows.append(row_from_rec(rec))
        return ck
    def train_single(rid,group,kind,seed,task,updates,init_ckpt=None,rng_seed=None,capture_update=None,retention_tasks=None):
        old=existing(rid)
        if old is not None:
            records.append(old); rows.append(row_from_rec(old)); print(f"skip existing {rid}",flush=True); return ARCHIVE/"checkpoints"/f"{rid}.npz"
        wall0,cpu0=time.perf_counter(),time.process_time()
        if init_ckpt is None: w=initial_w(width,seed); c=np.zeros((width,8),dtype=np.float64)
        else:
            d=np.load(init_ckpt,allow_pickle=False); w=np.asarray(d["w"]).copy(); c=np.asarray(d["c"]).copy()
        opt={"m_w":np.zeros_like(w),"v_w":np.zeros_like(w),"m_c":np.zeros_like(c),"v_c":np.zeros_like(c),"step":0}
        rng=np.random.default_rng(int(rng_seed if rng_seed is not None else seed+820000)); hist=[]
        hist.append({"update":0,"val":task_metric(w,c,task,"validation")})
        captured=None; snap=None
        for step in range(1,updates+1):
            idx=rng.integers(0,len(x[task]["train"]),batch); loss,gw,gc=kernel_loss_grad(x[task]["train"][idx],data[f"{task}_train"][idx],w,c,horizon,active,invvar[task],"A2",compute_grad_c=True)
            if not math.isfinite(float(loss)): raise FloatingPointError("non-finite loss")
            w,c,_=adaptive_adam(w,c,opt,gw,gc,lr)
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))): raise FloatingPointError("non-finite params")
            if step%ev==0: hist.append({"update":step,"val":task_metric(w,c,task,"validation")})
            if capture_update is not None and step==capture_update:
                captured={"update":step,"val":task_metric(w,c,task,"validation"),"test":task_metric(w,c,task,"test")}; captured["val_nmse"]=captured["val"]["nmse"]; captured["test_nmse"]=captured["test"]["nmse"]; captured["val_pass"]=captured["val"]["pass"]; captured["test_pass"]=captured["test"]["pass"]; captured["val_mean"]=captured["val"]["mean"]; captured["test_mean"]=captured["test"]["mean"]; snap=(w.copy(),c.copy())
        fv=task_metric(w,c,task,"validation"); ft=task_metric(w,c,task,"test")
        retention=None
        if retention_tasks:
            retention={t:{"val_nmse":task_metric(w,c,t,"validation")["nmse"],"test_nmse":task_metric(w,c,t,"test")["nmse"],"val_mean":task_metric(w,c,t,"validation")["mean"],"test_mean":task_metric(w,c,t,"test")["mean"],"val_pass":task_metric(w,c,t,"validation")["pass"],"test_pass":task_metric(w,c,t,"test")["pass"]} for t in retention_tasks}
        cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
        extra={"final_val_nmse":fv["nmse"],"final_test_nmse":ft["nmse"],"final_val_pass":fv["pass"],"final_test_pass":ft["pass"],"final_val_mean":fv["mean"],"final_test_mean":ft["mean"],"history":hist,"captured":captured,"retention_by_task":retention}
        save_record(rid,group,kind,seed,task,[task] if task else [],updates,w,c,cpu,wall,snap=snap,extra=extra)
        print(f"[{len(records)}/15] {rid} pass={ft['pass']} test_mean={ft['mean']:.3e} cpu={cpu:.2f}s",flush=True)
    def train_multitask(rid,group,kind,seed,tasks,updates):
        old=existing(rid)
        if old is not None:
            records.append(old); rows.append(row_from_rec(old)); print(f"skip existing {rid}",flush=True); return ARCHIVE/"checkpoints"/f"{rid}.npz"
        wall0,cpu0=time.perf_counter(),time.process_time(); w=initial_w(width,seed); c=np.zeros((width,8),dtype=np.float64)
        opt={"m_w":np.zeros_like(w),"v_w":np.zeros_like(w),"m_c":np.zeros_like(c),"v_c":np.zeros_like(c),"step":0}; rng=np.random.default_rng(seed+900000); hist=[]
        hist.append({"update":0,"val_by_task":{t:task_metric(w,c,t,"validation") for t in tasks}})
        for step in range(1,updates+1):
            gws=[]; gcs=[]; losses=[]
            for t in tasks:
                idx=rng.integers(0,len(x[t]["train"]),batch); loss,gw,gc=kernel_loss_grad(x[t]["train"][idx],data[f"{t}_train"][idx],w,c,horizon,active,invvar[t],"A2",compute_grad_c=True)
                if not math.isfinite(float(loss)): raise FloatingPointError("non-finite loss")
                gws.append(gw); gcs.append(gc); losses.append(float(loss))
            gw_mean=sum(gws)/len(gws); gc_mean=sum(gcs)/len(gcs); w,c,_=adaptive_adam(w,c,opt,gw_mean,gc_mean,lr)
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))): raise FloatingPointError("non-finite params")
            if step%ev==0: hist.append({"update":step,"val_by_task":{t:task_metric(w,c,t,"validation") for t in tasks}})
        final_by_task={t:{"val_nmse":task_metric(w,c,t,"validation")["nmse"],"test_nmse":task_metric(w,c,t,"test")["nmse"],"val_mean":task_metric(w,c,t,"validation")["mean"],"test_mean":task_metric(w,c,t,"test")["mean"],"val_pass":task_metric(w,c,t,"validation")["pass"],"test_pass":task_metric(w,c,t,"test")["pass"]} for t in tasks}
        fv_mean=float(np.mean([v["val_mean"] for v in final_by_task.values()])); ft_mean=float(np.mean([v["test_mean"] for v in final_by_task.values()]))
        fv_pass=all(v["val_pass"] for v in final_by_task.values()); ft_pass=all(v["test_pass"] for v in final_by_task.values())
        cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
        extra={"final_by_task":final_by_task,"final_val_pass_all_tasks":fv_pass,"final_test_pass_all_tasks":ft_pass,"final_val_mean":fv_mean,"final_test_mean":ft_mean,"final_val_pass":fv_pass,"final_test_pass":ft_pass,"history":hist}
        save_record(rid,group,kind,seed,None,tasks,updates,w,c,cpu,wall,extra=extra)
        print(f"[{len(records)}/15] {rid} alltask_pass={ft_pass} test_mean_avg={ft_mean:.3e} cpu={cpu:.2f}s",flush=True)
    seeds=[int(s) for s in cfg["model_seeds"]]; up_pre=int(cfg["updates_pretrain"]); up_ft=int(cfg["updates_finetune"]); up_sc=int(cfg["updates_scratch_total"]); cap=int(cfg["capture_update"])
    for seed in seeds: train_multitask(f"H08D_s{seed}_shared_pretrain","shared_pretrain","multitask_pretrain",seed,["P_task1","P_task2"],up_pre)
    for seed in seeds: train_multitask(f"H08D_s{seed}_disjoint_pretrain","disjoint_pretrain","multitask_pretrain",seed,["Q_task1","Q_task2"],up_pre)
    for seed in seeds:
        ck=ARCHIVE/"checkpoints"/f"H08D_s{seed}_shared_pretrain.npz"; train_single(f"H08D_s{seed}_shared_finetune","shared_finetune","finetune",seed,"P_task3",up_ft,init_ckpt=ck,rng_seed=seed+820000,retention_tasks=["P_task1","P_task2"])
    for seed in seeds:
        ck=ARCHIVE/"checkpoints"/f"H08D_s{seed}_disjoint_pretrain.npz"; train_single(f"H08D_s{seed}_disjoint_finetune","disjoint_finetune","finetune",seed,"P_task3",up_ft,init_ckpt=ck,rng_seed=seed+820000,retention_tasks=["Q_task1","Q_task2"])
    for seed in seeds: train_single(f"H08D_s{seed}_scratch_total","scratch_total","scratch",seed,"P_task3",up_sc,rng_seed=seed+820000,capture_update=cap)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    by_group={g:[r for r in records if r["group"]==g] for g in ["shared_pretrain","disjoint_pretrain","shared_finetune","disjoint_finetune","scratch_total"]}
    summ={}
    for g,rs in by_group.items():
        d={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
        if g=="scratch_total":
            d["captured_at_1000"]={"test_pass_count":int(sum(r["captured"]["test_pass"] for r in rs)),"val_pass_count":int(sum(r["captured"]["val_pass"] for r in rs)),"median_test_mean":float(statistics.median([r["captured"]["test_mean"] for r in rs])),"median_val_mean":float(statistics.median([r["captured"]["val_mean"] for r in rs]))}
        if g in ("shared_pretrain","disjoint_pretrain"):
            d["task_pass_count"]=int(sum(int(r["final_by_task"][t]["test_pass"]) for r in rs for t in r["tasks"]))
        summ[g]=d
    shared_pt_count=summ["shared_pretrain"]["task_pass_count"]; disjoint_pt_count=summ["disjoint_pretrain"]["task_pass_count"]
    control_valid=bool(shared_pt_count==6 and disjoint_pt_count==6)
    S={int(r["seed"]):r for r in by_group["shared_finetune"]}; D={int(r["seed"]):r for r in by_group["disjoint_finetune"]}; Sc={int(r["seed"]):r for r in by_group["scratch_total"]}
    rs_scratch=[S[s]["final_test_mean"]/max(Sc[s]["captured"]["test_mean"],1e-300) for s in seeds]
    rs_dis=[S[s]["final_test_mean"]/max(D[s]["final_test_mean"],1e-300) for s in seeds]
    def stats(vals): return {"values":[float(v) for v in vals],"median":float(statistics.median(vals)),"min":float(min(vals)),"max":float(max(vals)),"count_lt_1":int(sum(v<1.0 for v in vals))}
    c1=summ["shared_finetune"]["final_test_pass_count"]>=summ["scratch_total"]["captured_at_1000"]["test_pass_count"]
    c2=bool(statistics.median(rs_scratch)<1.0 and sum(v<1.0 for v in rs_scratch)>=2)
    c3=bool(statistics.median(rs_dis)<1.0 and sum(v<1.0 for v in rs_dis)>=2)
    c4=summ["shared_finetune"]["final_test_pass_count"]>=summ["disjoint_finetune"]["final_test_pass_count"]
    transfer_ok=bool(c1 and c2 and c3 and c4)
    if transfer_ok and control_valid: verdict="H08_V4_TRANSFER_SUPPORTED"
    elif transfer_ok and not control_valid: verdict="H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED"
    else: verdict="H08_V4_TRANSFER_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_training_study","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":15,"prior_learning_attempts":1973,"cumulative_learning_attempts":1988,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"summary":summ,"pretrain_task_pass_counts":{"shared":int(shared_pt_count),"disjoint":int(disjoint_pt_count),"out_of_each":6},"control_valid":bool(control_valid),"paired_ratios":{"shared_over_scratch1000":stats(rs_scratch),"shared_over_disjoint":stats(rs_dis)},"primary_criteria":{"shared_test_pass_ge_scratch1000":bool(c1),"shared_ratio_scratch_median_lt_1_and_2of3":bool(c2),"shared_ratio_disjoint_median_lt_1_and_2of3":bool(c3),"shared_pass_ge_disjoint":bool(c4),"control_valid":bool(control_valid)},"verdict":verdict,"h08_broad_claim":"NOT_VERIFIED: narrow multi-task transfer probe only; no unknown primitive count/type/scale discovery, unnamed primitive, independence/equivalence, or circuit specialization claim.","limits":"One width14 K1 A2, quadratic P vs disjoint nonpolynomial Q latent basis, two pretraining composites each, one held-out composite, 3 fresh seeds, task-channel input extension, 10000+1000/11000 updates, CPU only."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"verdict":verdict,"summary":summ,"pretrain_task_pass_counts":analysis["pretrain_task_pass_counts"],"paired_ratios":analysis["paired_ratios"],"primary_criteria":analysis["primary_criteria"]},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

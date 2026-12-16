"""H03/R09 anomaly-triggered activation plasticity v1 runner (18 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h03_anomaly_plasticity_v1"; CONFIG_PATH=ROOT/"configs"/"h03_anomaly_plasticity_v1.json"; MANIFEST_PATH=EXP_OUT/"h03a_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_anomaly_plasticity_v1")); VERSION="h03_anomaly_plasticity_v1"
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
def adaptive_adam(w,c,opt,gw,gc,update_c,lr):
    arrays=[gw.ravel()]+([gc.ravel()] if update_c else [])
    norm=math.sqrt(sum(float(np.dot(a,a)) for a in arrays))
    if not math.isfinite(norm): raise FloatingPointError("non-finite joint gradient norm")
    scale=min(1.0,1.0/max(norm,1e-12)); t=opt["step"]+1; g_w=gw*scale
    m_w=0.9*opt["m_w"]+0.1*g_w; v_w=0.999*opt["v_w"]+0.001*g_w*g_w
    new_w=w-lr*(m_w/(1.0-0.9**t))/(np.sqrt(v_w/(1.0-0.999**t))+1e-8); opt["m_w"],opt["v_w"]=m_w,v_w; new_c=c
    if update_c:
        g_c=gc*scale; m_c=0.9*opt["m_c"]+0.1*g_c; v_c=0.999*opt["v_c"]+0.001*g_c*g_c
        new_c=c-lr*(m_c/(1.0-0.9**t))/(np.sqrt(v_c/(1.0-0.999**t))+1e-8); opt["m_c"],opt["v_c"]=m_c,v_c
    opt["step"]=t; return new_w,new_c,norm
def nmse_outputs(pred,target,invvar,active):
    r=pred[:,list(active)]-target; return np.mean(r*r,axis=0)*invvar
def mx(a,b): return float(np.max(np.abs(a-b)))
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"pre-run text hash mismatch: {rel}")
    dp=ARCHIVE/man["dataset"]["path"]
    if raw_hash(dp)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(dp,allow_pickle=False)); width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); upd=int(cfg["updates"]); sw=int(cfg["switch_update"]); batch=int(cfg["batch"]); lr=float(cfg["learning_rate"]); gate=float(cfg["gate"]); tau=float(cfg["anomaly_threshold"]); p_int=int(cfg["probe_interval"]); val_updates=set(int(v) for v in cfg["validation_updates"])
    x_train=embed(data["raw_train"],width); x_val=embed(data["raw_validation"],width); x_test=embed(data["raw_test"],width); x_probe=embed(data["raw_probe"],width)
    (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); records=[]; rows=[]; total=len(cfg["arms"])*len(cfg["directions"])*len(cfg["model_seeds"])
    for arm in cfg["arms"]:
        for direction in cfg["directions"]:
            f1,f2=str(direction[0]),str(direction[1])
            y1_tr,y1_va,y1_te=data[f"{f1}_train"],data[f"{f1}_validation"],data[f"{f1}_test"]; inv1=1.0/y1_tr.var(axis=0,ddof=0)
            y2_tr,y2_va,y2_te,y2_pr=data[f"{f2}_train"],data[f"{f2}_validation"],data[f"{f2}_test"],data[f"{f2}_probe"]; inv2=1.0/y2_tr.var(axis=0,ddof=0)
            for seed in cfg["model_seeds"]:
                seed=int(seed); rid=f"H03A_{arm}_{f1}_to_{f2}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time()
                w=initial_w(width,seed); c=np.zeros((width,8),dtype=np.float64); w_0=w.copy(); c_0=c.copy()
                opt={"m_w":np.zeros_like(w),"v_w":np.zeros_like(w),"m_c":np.zeros_like(c),"v_c":np.zeros_like(c),"step":0}; rng=np.random.default_rng(seed+900000)
                p1_val_hist=[]; p2_val_hist=[]
                def eval_phase1_val(update):
                    nm=nmse_outputs(kernel_forward(x_val,w,c,horizon,"A2"),y1_va,inv1,active); p1_val_hist.append({"update":update,"val_nmse":[float(v) for v in nm],"val_mean":float(np.mean(nm)),"val_pass":bool(np.all(nm<=gate))})
                def eval_phase2_val(update):
                    nm=nmse_outputs(kernel_forward(x_val,w,c,horizon,"A2"),y2_va,inv2,active); p2_val_hist.append({"update":update,"val_nmse":[float(v) for v in nm],"val_mean":float(np.mean(nm)),"val_pass":bool(np.all(nm<=gate))})
                eval_phase1_val(0)
                for step in range(1,sw+1):
                    idx=rng.integers(0,len(x_train),batch); loss,gw,gc=kernel_loss_grad(x_train[idx],y1_tr[idx],w,c,horizon,active,inv1,"A2",compute_grad_c=True)
                    if not math.isfinite(float(loss)): raise FloatingPointError("non-finite phase1 loss")
                    w,c,_=adaptive_adam(w,c,opt,gw,gc,True,lr)
                    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))): raise FloatingPointError("non-finite phase1 params")
                    if step in val_updates: eval_phase1_val(step)
                c_3000=c.copy(); eval_phase2_val(sw)
                probe_initial=float(np.mean(nmse_outputs(kernel_forward(x_probe,w,c,horizon,"A2"),y2_pr,inv2,active)))
                anomaly_on=False; trigger_events=0; probe_hist=[]; c_steps=0
                if arm=="ANOMALY_TRIGGERED":
                    anomaly_on=bool(probe_initial>tau)
                    if anomaly_on: trigger_events=1
                    probe_hist.append({"update":sw,"probe_mean":probe_initial,"anomaly_on":anomaly_on})
                for step in range(sw+1,upd+1):
                    if arm=="ALWAYS": upd_c=True
                    elif arm=="FROZEN_PHASE2": upd_c=False
                    else: upd_c=anomaly_on
                    idx=rng.integers(0,len(x_train),batch); loss,gw,gc=kernel_loss_grad(x_train[idx],y2_tr[idx],w,c,horizon,active,inv2,"A2",compute_grad_c=upd_c)
                    if not math.isfinite(float(loss)): raise FloatingPointError("non-finite phase2 loss")
                    w,c,_=adaptive_adam(w,c,opt,gw,gc if upd_c else None,upd_c,lr)
                    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))): raise FloatingPointError("non-finite phase2 params")
                    if upd_c: c_steps+=1
                    if step in val_updates: eval_phase2_val(step)
                    if arm=="ANOMALY_TRIGGERED" and step%p_int==0:
                        score=float(np.mean(nmse_outputs(kernel_forward(x_probe,w,c,horizon,"A2"),y2_pr,inv2,active)))
                        was=anomaly_on; anomaly_on=bool(score>tau)
                        if anomaly_on and not was: trigger_events+=1
                        probe_hist.append({"update":step,"probe_mean":score,"anomaly_on":anomaly_on})
                c_6000=c.copy(); probe_final=float(np.mean(nmse_outputs(kernel_forward(x_probe,w,c,horizon,"A2"),y2_pr,inv2,active)))
                p2_val=nmse_outputs(kernel_forward(x_val,w,c,horizon,"A2"),y2_va,inv2,active); p2_test=nmse_outputs(kernel_forward(x_test,w,c,horizon,"A2"),y2_te,inv2,active)
                p1_val=nmse_outputs(kernel_forward(x_val,w,c,horizon,"A2"),y1_va,inv1,active); p1_test=nmse_outputs(kernel_forward(x_test,w,c,horizon,"A2"),y1_te,inv1,active)
                ck=ARCHIVE/"checkpoints"/f"{rid}.npz"; np.savez_compressed(ck,w=w,c=c,w_0=w_0,c_0=c_0,c_3000=c_3000,c_6000=c_6000,update=np.array(upd,dtype=np.int64))
                cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
                diffs={"c_0_vs_3000":mx(c_0,c_3000),"c_3000_vs_6000":mx(c_3000,c_6000),"c_0_vs_6000":mx(c_0,c_6000),"w_0_vs_final":mx(w,w_0)}
                rec={"run_id":rid,"version":VERSION,"arm":arm,"phase1_family":f1,"phase2_family":f2,"direction":f"{f1}->{f2}","seed":seed,"width":width,"horizon":horizon,"status":"ok","updates_completed":upd,"switch_update":sw,"batch":batch,"learning_rate":lr,"gate":gate,"anomaly_threshold":tau,"probe_interval":p_int,"final_val_nmse":[float(v) for v in p2_val],"final_test_nmse":[float(v) for v in p2_test],"final_val_pass":bool(np.all(p2_val<=gate)),"final_test_pass":bool(np.all(p2_test<=gate)),"final_val_mean":float(np.mean(p2_val)),"final_test_mean":float(np.mean(p2_test)),"phase1_retention_val_nmse":[float(v) for v in p1_val],"phase1_retention_test_nmse":[float(v) for v in p1_test],"phase1_retention_val_pass":bool(np.all(p1_val<=gate)),"phase1_retention_test_pass":bool(np.all(p1_test<=gate)),"phase1_retention_val_mean":float(np.mean(p1_val)),"phase1_retention_test_mean":float(np.mean(p1_test)),"phase1_val_history":p1_val_hist,"phase2_val_history":p2_val_hist,"probe_initial_mean":probe_initial,"probe_final_mean":probe_final,"phase2_c_update_steps":int(c_steps),"trigger_events":int(trigger_events),"anomaly_probe_history":probe_hist,"snapshot_diffs":diffs,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.npz","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
                (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
                rows.append({"run_id":rid,"arm":arm,"phase1_family":f1,"phase2_family":f2,"seed":seed,"final_val_pass":rec["final_val_pass"],"final_test_pass":rec["final_test_pass"],"final_val_mean":f"{rec['final_val_mean']:.17g}","final_test_mean":f"{rec['final_test_mean']:.17g}","phase1_retention_test_mean":f"{rec['phase1_retention_test_mean']:.17g}","phase2_c_update_steps":c_steps,"trigger_events":trigger_events,"probe_initial_mean":f"{probe_initial:.17g}","probe_final_mean":f"{probe_final:.17g}","cpu_seconds":f"{cpu:.17g}","checkpoint":rec["checkpoint"],"checkpoint_sha256":rec["checkpoint_sha256"]})
                print(f"[{len(records)}/{total}] {rid} pass={rec['final_test_pass']} test_mean={rec['final_test_mean']:.3e} c_steps={c_steps} triggers={trigger_events} cpu={cpu:.2f}s",flush=True)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    per_arm={}
    for arm in cfg["arms"]:
        rs=[r for r in records if r["arm"]==arm]
        per_arm[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"median_phase1_retention_test_mean":float(statistics.median([r["phase1_retention_test_mean"] for r in rs])),"phase1_retention_test_pass_count":int(sum(r["phase1_retention_test_pass"] for r in rs)),"median_phase2_c_update_steps":float(statistics.median([r["phase2_c_update_steps"] for r in rs])),"median_trigger_events":float(statistics.median([r["trigger_events"] for r in rs])),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    an=[r for r in records if r["arm"]=="ANOMALY_TRIGGERED"]; audit=all(r["trigger_events"]>=1 and 0<int(r["phase2_c_update_steps"])<sw for r in an)
    c_quality=per_arm["ANOMALY_TRIGGERED"]["final_test_pass_count"]>=5
    c_always=per_arm["ANOMALY_TRIGGERED"]["median_final_test_mean"]<=1.25*per_arm["ALWAYS"]["median_final_test_mean"]+1e-4
    c_frozen=per_arm["ANOMALY_TRIGGERED"]["final_test_pass_count"]>=per_arm["FROZEN_PHASE2"]["final_test_pass_count"]
    verdict="H03_ANOMALY_PLASTICITY_SUPPORTED" if (audit and c_quality and c_always and c_frozen) else "H03_ANOMALY_PLASTICITY_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_training_study","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":18,"prior_learning_attempts":1445,"cumulative_learning_attempts":1463,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"per_arm":per_arm,"primary_criteria":{"anomaly_trigger_audit_all_6":bool(audit),"anomaly_pass_ge_5_of_6":bool(c_quality),"anomaly_median_nmse_le_1p25_always_plus_1e-4":bool(c_always),"anomaly_pass_ge_frozen":bool(c_frozen)},"verdict":verdict,"limits":"One width14 K1 A2, two synthetic families, two switch directions, 3 fresh seeds, one threshold tau=0.05 and probe interval 25, 6000 total updates, CPU only; tests activation-coefficient re-adaptation, not reward-driven circuit reorganization, specialist circuits, basis formation, or inference cost."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"verdict":verdict,"per_arm":per_arm,"primary_criteria":analysis["primary_criteria"]},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

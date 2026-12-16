"""Independent verifier for h03_anomaly_plasticity_v1."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
OUT=ROOT/"experiments"/"h03_anomaly_plasticity_v1"; CFG=ROOT/"configs"/"h03_anomaly_plasticity_v1.json"; MAN=OUT/"h03a_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_anomaly_plasticity_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed(raw,width):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
def nmse_outputs(pred,target,invvar,active):
    r=pred[:,list(active)]-target; return np.mean(r*r,axis=0)*invvar
def mx(a,b): return float(np.max(np.abs(a-b)))
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=37,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); gate=float(cfg["gate"]); sw=int(cfg["switch_update"]); tau=float(cfg["anomaly_threshold"]); p_int=int(cfg["probe_interval"])
    seen=[]; recs={}; gb=[]
    for row in runs:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec; seen.append((rec["arm"],rec["direction"],int(rec["seed"])))
        if rec.get("status")!="ok" or int(rec.get("updates_completed",-1))!=int(cfg["updates"]): gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"checkpoint_mismatch"])
    exp_keys={(a,d, int(s)) for a in cfg["arms"] for d in [f"{x[0]}->{x[1]}" for x in cfg["directions"]] for s in cfg["model_seeds"]}
    if set(seen)!=exp_keys or len(runs)!=18: gb.append(["grid",len(runs)])
    check("run_grid_and_records",len(gb)==0,f"runs={len(runs)} bad={gb[:5]}")
    qb=[]; maxd=0.0; x_val=embed(data["raw_validation"],width); x_test=embed(data["raw_test"],width)
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        d=np.load(ck,allow_pickle=False); w,c=np.asarray(d["w"],dtype=np.float64),np.asarray(d["c"],dtype=np.float64); f1,f2=rec["phase1_family"],rec["phase2_family"]
        inv1=1.0/data[f"{f1}_train"].var(axis=0,ddof=0); inv2=1.0/data[f"{f2}_train"].var(axis=0,ddof=0)
        p2v=nmse_outputs(kernel_forward(x_val,w,c,horizon,"A2"),data[f"{f2}_validation"],inv2,active); p2t=nmse_outputs(kernel_forward(x_test,w,c,horizon,"A2"),data[f"{f2}_test"],inv2,active)
        p1v=nmse_outputs(kernel_forward(x_val,w,c,horizon,"A2"),data[f"{f1}_validation"],inv1,active); p1t=nmse_outputs(kernel_forward(x_test,w,c,horizon,"A2"),data[f"{f1}_test"],inv1,active)
        for name,vec,recv in [("p2v",p2v,"final_val_nmse"),("p2t",p2t,"final_test_nmse"),("p1v",p1v,"phase1_retention_val_nmse"),("p1t",p1t,"phase1_retention_test_nmse")]:
            df=float(np.max(np.abs(vec-np.array(rec[recv])))); maxd=max(maxd,df)
            if df>1e-10: qb.append([rid,name,df])
        if bool(np.all(p2v<=gate))!=bool(rec["final_val_pass"]) or bool(np.all(p2t<=gate))!=bool(rec["final_test_pass"]): qb.append([rid,"pass_flag"])
        if bool(np.all(p1v<=gate))!=bool(rec["phase1_retention_val_pass"]) or bool(np.all(p1t<=gate))!=bool(rec["phase1_retention_test_pass"]): qb.append([rid,"retention_flag"])
        if abs(float(rec["final_test_mean"])-float(np.mean(p2t)))>1e-12: qb.append([rid,"mean"])
        diffs=rec["snapshot_diffs"]
        for k,a,b in [("c_0_vs_3000",d["c_0"],d["c_3000"]),("c_3000_vs_6000",d["c_3000"],d["c_6000"]),("c_0_vs_6000",d["c_0"],d["c_6000"]),("w_0_vs_final",d["w"],d["w_0"])]:
            if mx(a,b)!=float(diffs[k]): qb.append([rid,k])
    check("final_quality_and_snapshot_replay",len(qb)==0 and maxd<=1e-10,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    sb=[]
    for rid,rec in recs.items():
        d=np.load(ARCH/rec["checkpoint"],allow_pickle=False); arm=rec["arm"]; steps=int(rec["phase2_c_update_steps"]); trig=int(rec["trigger_events"])
        if arm=="ALWAYS":
            if steps!=sw or mx(d["c_3000"],d["c_6000"])==0.0: sb.append([rid,"always"])
        elif arm=="FROZEN_PHASE2":
            if steps!=0 or mx(d["c_3000"],d["c_6000"])!=0.0: sb.append([rid,"frozen"])
        else:
            hist=rec["anomaly_probe_history"]; onboard=sum(1 for h in hist if h["anomaly_on"])
            calc_trig=(1 if hist and hist[0]["anomaly_on"] else 0)+sum(1 for a,b in zip(hist,hist[1:]) if b["anomaly_on"] and not a["anomaly_on"])
            ok_hist=bool(hist) and hist[0]["update"]==sw and all(h["update"]==sw+i*p_int for i,h in enumerate(hist))
            if not ok_hist or trig!=calc_trig or steps<0 or steps>sw or (steps>0)!=(mx(d["c_3000"],d["c_6000"])>0.0): sb.append([rid,"anomaly_record",trig,calc_trig,steps])
            if steps<sw and hist and hist[-1]["anomaly_on"]: sb.append([rid,"anomaly_end_state"])
            if abs(hist[0]["probe_mean"]-float(rec["probe_initial_mean"]))>1e-12 or abs(hist[-1]["probe_mean"]-float(rec["probe_final_mean"]))>1e-12: sb.append([rid,"probe_endpoint"])
    check("trigger_and_freeze_audit",len(sb)==0,f"bad={sb[:5]}")
    per_arm={}
    for arm in cfg["arms"]:
        rs=[recs[r["run_id"]] for r in runs if r["arm"]==arm]
        per_arm[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"median_phase1_retention_test_mean":float(statistics.median([r["phase1_retention_test_mean"] for r in rs])),"phase1_retention_test_pass_count":int(sum(r["phase1_retention_test_pass"] for r in rs)),"median_phase2_c_update_steps":float(statistics.median([r["phase2_c_update_steps"] for r in rs])),"median_trigger_events":float(statistics.median([r["trigger_events"] for r in rs])),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    an=[recs[r["run_id"]] for r in runs if r["arm"]=="ANOMALY_TRIGGERED"]; audit=all(r["trigger_events"]>=1 and 0<int(r["phase2_c_update_steps"])<sw for r in an)
    cq=per_arm["ANOMALY_TRIGGERED"]["final_test_pass_count"]>=5
    ca=per_arm["ANOMALY_TRIGGERED"]["median_final_test_mean"]<=1.25*per_arm["ALWAYS"]["median_final_test_mean"]+1e-4
    cf=per_arm["ANOMALY_TRIGGERED"]["final_test_pass_count"]>=per_arm["FROZEN_PHASE2"]["final_test_pass_count"]
    verdict="H03_ANOMALY_PLASTICITY_SUPPORTED" if (audit and cq and ca and cf) else "H03_ANOMALY_PLASTICITY_NOT_SUPPORTED"
    vb=[]
    if ana["verdict"]!=verdict: vb.append("verdict")
    if ana["per_arm"]!=per_arm: vb.append("per_arm")
    crit=ana["primary_criteria"]
    if (crit.get("anomaly_trigger_audit_all_6")!=bool(audit) or crit.get("anomaly_pass_ge_5_of_6")!=bool(cq) or crit.get("anomaly_median_nmse_le_1p25_always_plus_1e-4")!=bool(ca) or crit.get("anomaly_pass_ge_frozen")!=bool(cf)): vb.append("criteria")
    if ana["new_learning_attempts"]!=18 or ana["prior_learning_attempts"]!=1445 or ana["cumulative_learning_attempts"]!=1463 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdict={verdict} criteria={crit} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h03_anomaly_plasticity_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdict":verdict,"new_learning_attempts":18}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

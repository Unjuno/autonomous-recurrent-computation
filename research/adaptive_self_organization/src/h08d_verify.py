"""Independent verifier for h08_autonomous_basis_v4."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
OUT=ROOT/"experiments"/"h08_autonomous_basis_v4"; CFG=ROOT/"configs"/"h08_autonomous_basis_v4.json"; MAN=OUT/"h08d_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_autonomous_basis_v4"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed_task(raw,task_id,width):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; x[:,2+task_id]=0.5; return x
def nmse_outputs(pred,target,invvar,active):
    r=pred[:,list(active)]-target; return np.mean(r*r,axis=0)*invvar
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=31,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); gate=float(cfg["gate"]); seeds=[int(s) for s in cfg["model_seeds"]]
    task_ids={"P_task1":0,"P_task2":1,"P_task3":2,"Q_task1":0,"Q_task2":1}
    x={t:{s:embed_task(data[f"raw_{s}"],tid,width) for s in ("train","validation","test")} for t,tid in task_ids.items()}
    invvar={t:1.0/data[f"{t}_train"].var(axis=0,ddof=0) for t in task_ids}
    expected=set()
    for s in seeds:
        for tag in ["shared_pretrain","disjoint_pretrain","shared_finetune","disjoint_finetune","scratch_total"]: expected.add(f"H08D_s{s}_{tag}")
    seen=[r["run_id"] for r in runs]; recs={}; gb=[]
    if set(seen)!=expected or len(runs)!=15: gb.append(["grid",len(runs)])
    for row in runs:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec
        if rec.get("status")!="ok": gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"mismatch"])
    check("run_grid_and_records",len(gb)==0,f"runs={len(runs)} bad={gb[:5]}")
    qb=[]; maxd=0.0
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        d=np.load(ck,allow_pickle=False); w=np.asarray(d["w"],dtype=np.float64); c=np.asarray(d["c"],dtype=np.float64)
        if rec["kind"]=="multitask_pretrain":
            for t in rec["tasks"]:
                for split,key in [("validation","val"),("test","test")]:
                    nm=nmse_outputs(kernel_forward(x[t][split],w,c,horizon,"A2"),data[f"{t}_{split}"],invvar[t],active); ref=rec["final_by_task"][t]
                    df=float(np.max(np.abs(nm-np.array(ref[f"{key}_nmse"])))); maxd=max(maxd,df)
                    if df>1e-10: qb.append([rid,t,split,df])
                    if bool(np.all(nm<=gate))!=bool(ref[f"{key}_pass"]): qb.append([rid,t,split,"pass_flag"])
                    if abs(float(np.mean(nm))-float(ref[f"{key}_mean"]))>1e-12: qb.append([rid,t,split,"mean"])
            if bool(all(rec["final_by_task"][t]["val_pass"] for t in rec["tasks"]))!=bool(rec["final_val_pass_all_tasks"]) or bool(all(rec["final_by_task"][t]["test_pass"] for t in rec["tasks"]))!=bool(rec["final_test_pass_all_tasks"]): qb.append([rid,"top_pass"])
            if abs(float(np.mean([rec["final_by_task"][t]["val_mean"] for t in rec["tasks"]]))-float(rec["final_val_mean"]))>1e-12 or abs(float(np.mean([rec["final_by_task"][t]["test_mean"] for t in rec["tasks"]]))-float(rec["final_test_mean"]))>1e-12: qb.append([rid,"top_mean"])
        else:
            t=rec["task"]
            for split,key in [("validation","final_val"),("test","final_test")]:
                nm=nmse_outputs(kernel_forward(x[t][split],w,c,horizon,"A2"),data[f"{t}_{split}"],invvar[t],active); df=float(np.max(np.abs(nm-np.array(rec[f"{key}_nmse"])))); maxd=max(maxd,df)
                if df>1e-10: qb.append([rid,t,split,df])
                if bool(np.all(nm<=gate))!=bool(rec[f"{key}_pass"]): qb.append([rid,t,split,"pass_flag"])
                if abs(float(np.mean(nm))-float(rec[f"{key}_mean"]))>1e-12: qb.append([rid,t,split,"mean"])
            if rec.get("retention_by_task"):
                for t2,ref in rec["retention_by_task"].items():
                    for split,key in [("validation","val"),("test","test")]:
                        nm=nmse_outputs(kernel_forward(x[t2][split],w,c,horizon,"A2"),data[f"{t2}_{split}"],invvar[t2],active); df=float(np.max(np.abs(nm-np.array(ref[f"{key}_nmse"])))); maxd=max(maxd,df)
                        if df>1e-10: qb.append([rid,"ret",t2,split,df])
                        if bool(np.all(nm<=gate))!=bool(ref[f"{key}_pass"]): qb.append([rid,"ret",t2,split,"pass_flag"])
                        if abs(float(np.mean(nm))-float(ref[f"{key}_mean"]))>1e-12: qb.append([rid,"ret",t2,split,"mean"])
            if rec.get("captured"):
                w1=np.asarray(d["w_1000"],dtype=np.float64); c1=np.asarray(d["c_1000"],dtype=np.float64); cap=rec["captured"]
                for split,key in [("validation","val"),("test","test")]:
                    nm=nmse_outputs(kernel_forward(x[t][split],w1,c1,horizon,"A2"),data[f"{t}_{split}"],invvar[t],active); df=float(np.max(np.abs(nm-np.array(cap[f"{key}_nmse"])))); maxd=max(maxd,df)
                    if df>1e-10: qb.append([rid,"cap",t,split,df])
                    if bool(np.all(nm<=gate))!=bool(cap[f"{key}_pass"]): qb.append([rid,"cap",t,split,"pass_flag"])
                    if abs(float(np.mean(nm))-float(cap[f"{key}_mean"]))>1e-12: qb.append([rid,"cap",t,split,"mean"])
    check("checkpoint_and_captured_metrics_replay",len(qb)==0 and maxd<=1e-10,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    by_group={g:[recs[r["run_id"]] for r in runs if r["group"]==g] for g in ["shared_pretrain","disjoint_pretrain","shared_finetune","disjoint_finetune","scratch_total"]}
    summ={}
    for g,rs in by_group.items():
        d={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
        if g=="scratch_total":
            d["captured_at_1000"]={"test_pass_count":int(sum(r["captured"]["test_pass"] for r in rs)),"val_pass_count":int(sum(r["captured"]["val_pass"] for r in rs)),"median_test_mean":float(statistics.median([r["captured"]["test_mean"] for r in rs])),"median_val_mean":float(statistics.median([r["captured"]["val_mean"] for r in rs]))}
        if g in ("shared_pretrain","disjoint_pretrain"):
            d["task_pass_count"]=int(sum(int(r["final_by_task"][t]["test_pass"]) for r in rs for t in r["tasks"]))
        summ[g]=d
    S={int(r["seed"]):r for r in by_group["shared_finetune"]}; D={int(r["seed"]):r for r in by_group["disjoint_finetune"]}; Sc={int(r["seed"]):r for r in by_group["scratch_total"]}
    rs_scratch=[S[s]["final_test_mean"]/max(Sc[s]["captured"]["test_mean"],1e-300) for s in seeds]; rs_dis=[S[s]["final_test_mean"]/max(D[s]["final_test_mean"],1e-300) for s in seeds]
    def stats(vals): return {"values":[float(v) for v in vals],"median":float(statistics.median(vals)),"min":float(min(vals)),"max":float(max(vals)),"count_lt_1":int(sum(v<1.0 for v in vals))}
    shared_pt_count=summ["shared_pretrain"]["task_pass_count"]; disjoint_pt_count=summ["disjoint_pretrain"]["task_pass_count"]
    control_valid=bool(shared_pt_count==6 and disjoint_pt_count==6)
    c1=summ["shared_finetune"]["final_test_pass_count"]>=summ["scratch_total"]["captured_at_1000"]["test_pass_count"]
    c2=bool(statistics.median(rs_scratch)<1.0 and sum(v<1.0 for v in rs_scratch)>=2)
    c3=bool(statistics.median(rs_dis)<1.0 and sum(v<1.0 for v in rs_dis)>=2)
    c4=summ["shared_finetune"]["final_test_pass_count"]>=summ["disjoint_finetune"]["final_test_pass_count"]
    transfer_ok=bool(c1 and c2 and c3 and c4)
    if transfer_ok and control_valid: verdict="H08_V4_TRANSFER_SUPPORTED"
    elif transfer_ok and not control_valid: verdict="H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED"
    else: verdict="H08_V4_TRANSFER_NOT_SUPPORTED"
    vb=[]
    if ana["verdict"]!=verdict: vb.append("verdict")
    if ana["summary"]!=summ: vb.append("summary")
    if ana["pretrain_task_pass_counts"]!={"shared":int(shared_pt_count),"disjoint":int(disjoint_pt_count),"out_of_each":6}: vb.append("pretrain_counts")
    if bool(ana["control_valid"])!=bool(control_valid): vb.append("control_valid")
    if ana["paired_ratios"]!={"shared_over_scratch1000":stats(rs_scratch),"shared_over_disjoint":stats(rs_dis)}: vb.append("ratios")
    crit=ana["primary_criteria"]
    if crit.get("shared_test_pass_ge_scratch1000")!=bool(c1) or crit.get("shared_ratio_scratch_median_lt_1_and_2of3")!=bool(c2) or crit.get("shared_ratio_disjoint_median_lt_1_and_2of3")!=bool(c3) or crit.get("shared_pass_ge_disjoint")!=bool(c4) or crit.get("control_valid")!=bool(control_valid): vb.append("criteria")
    if ana["new_learning_attempts"]!=15 or ana["prior_learning_attempts"]!=1973 or ana["cumulative_learning_attempts"]!=1988 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdict={verdict} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h08_autonomous_basis_v4","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdict":verdict,"new_learning_attempts":15}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

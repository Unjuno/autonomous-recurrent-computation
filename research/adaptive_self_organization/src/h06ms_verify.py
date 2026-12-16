"""Independent verifier for h06_multitask_sharing_v1."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
OUT=ROOT/"experiments"/"h06_multitask_sharing_v1"; CFG=ROOT/"configs"/"h06_multitask_sharing_v1.json"; MAN=OUT/"h06ms_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_multitask_sharing_v1"))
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
def nmse(pred,target,inv,active):
    cols=list(range(pred.shape[1])) if pred.shape[1]==len(active) else list(active); r=pred[:,cols]-target; return np.mean(r*r,axis=0)*inv
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); synthetic=json.loads((OUT/"runs.csv").read_text(encoding="utf-8")) if False else None; checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=19,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); raw={s:data[f"raw_{s}"] for s in ("train","validation","test")}; y={t:{s:data[f"{t}_{s}"] for s in ("train","validation","test")} for t in ("taskA","taskB")}; inv={t:1.0/y[t]["train"].var(axis=0,ddof=0) for t in ("taskA","taskB")}; width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); gate=float(cfg["gate"])
    expected={f"H06MS_DEDICATED_A_s{s}" for s in cfg["model_seeds"]}|{f"H06MS_DEDICATED_B_s{s}" for s in cfg["model_seeds"]}|{f"H06MS_SHARED_TASK_COND_s{s}" for s in cfg["model_seeds"]}
    rows=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); seen={r["run_id"] for r in rows}; recs={}; gb=[] if seen==expected and len(rows)==9 else [["grid",len(rows)]]
    for row in rows:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec
        if rec.get("status")!="ok": gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"mismatch"])
    check("run_grid_and_records",len(gb)==0,f"runs={len(rows)} bad={gb[:5]}")
    qb=[]; maxd=0.0
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        d=np.load(ck,allow_pickle=False); w=np.asarray(d["w"],dtype=np.float64); c=np.asarray(d["c"],dtype=np.float64)
        if int(rec["params"])!=int(w.size+c.size) or abs(float(rec["w_abs_sum"])-float(np.sum(np.abs(w))))>1e-12 or abs(float(rec["w_l1_mass"])-float(np.mean(np.abs(w))))>1e-12: qb.append([rid,"params_wiring"])
        if rec["group"] in ("DEDICATED_A","DEDICATED_B"):
            t=rec["task"]
            for split,key in [("validation","final_val_nmse"),("test","final_test_nmse")]:
                pred=kernel_forward(embed(raw[split],width),w,c,horizon,"A2"); nm=nmse(pred,y[t][split],inv[t],active); df=float(np.max(np.abs(nm-np.array(rec[key])))); maxd=max(maxd,df)
                if df>1e-10: qb.append([rid,split,df])
        else:
            for ti,t in enumerate(("taskA","taskB")):
                for split,key in [("validation","val_nmse"),("test","test_nmse")]:
                    pred=kernel_forward(embed(raw[split],width,ti),w,c,horizon,"A2"); nm=nmse(pred,y[t][split],inv[t],active); df=float(np.max(np.abs(nm-np.array(rec["final_by_task"][t][key])))); maxd=max(maxd,df)
                    if df>1e-10: qb.append([rid,t,split,df])
    check("checkpoint_quality_and_wiring_replay",len(qb)==0 and maxd<=1e-10,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    by_seed={}
    for s0 in cfg["model_seeds"]:
        s=int(s0); A=recs[f"H06MS_DEDICATED_A_s{s}"]; B=recs[f"H06MS_DEDICATED_B_s{s}"]; S=recs[f"H06MS_SHARED_TASK_COND_s{s}"]; ded_avg=0.5*(A["final_test_mean"]+B["final_test_mean"]); sh_avg=0.5*(S["final_by_task"]["taskA"]["test_mean"]+S["final_by_task"]["taskB"]["test_mean"]); by_seed[str(s)]={"dedicated_A_test_mean":A["final_test_mean"],"dedicated_B_test_mean":B["final_test_mean"],"dedicated_avg":ded_avg,"shared_A_test_mean":S["final_by_task"]["taskA"]["test_mean"],"shared_B_test_mean":S["final_by_task"]["taskB"]["test_mean"],"shared_avg":sh_avg,"ratio_shared_over_dedicated_avg":sh_avg/max(ded_avg,1e-300),"dedicated_total_params":int(A["params"]+B["params"]),"shared_params":int(S["params"]),"dedicated_total_wiring_abs":float(A["w_abs_sum"]+B["w_abs_sum"]),"shared_total_wiring_abs":float(S["w_abs_sum"]),"shared_both_test_pass":bool(S["final_by_task"]["taskA"]["test_pass"] and S["final_by_task"]["taskB"]["test_pass"]),"dedicated_task_pass_count":int(A["final_test_pass"])+int(B["final_test_pass"]),"shared_task_pass_count":int(S["final_by_task"]["taskA"]["test_pass"])+int(S["final_by_task"]["taskB"]["test_pass"])}
    ded_pass=sum(by_seed[str(s)]["dedicated_task_pass_count"] for s in cfg["model_seeds"]); sh_pass=sum(by_seed[str(s)]["shared_task_pass_count"] for s in cfg["model_seeds"]); ratios=[by_seed[str(s)]["ratio_shared_over_dedicated_avg"] for s in cfg["model_seeds"]]; ded_params=by_seed[str(cfg["model_seeds"][0])]["dedicated_total_params"]; sh_params=by_seed[str(cfg["model_seeds"][0])]["shared_params"]; ded_wire=float(statistics.median([by_seed[str(s)]["dedicated_total_wiring_abs"] for s in cfg["model_seeds"]])); sh_wire=float(statistics.median([by_seed[str(s)]["shared_total_wiring_abs"] for s in cfg["model_seeds"]]))
    crit={"shared_pass_ge_dedicated":bool(sh_pass>=ded_pass),"median_ratio_le_1p25":bool(float(statistics.median(ratios))<=1.25),"at_least_2of3_ratio_le_1p25":bool(sum(r<=1.25 for r in ratios)>=2),"shared_params_le_dedicated":bool(sh_params<=ded_params),"shared_wiring_le_dedicated":bool(sh_wire<=ded_wire)}; verdict="H06_MULTITASK_SHARING_SUPPORTED" if all(crit.values()) else "H06_MULTITASK_SHARING_NOT_SUPPORTED"
    summary={"dedicated_task_pass_count":ded_pass,"shared_task_pass_count":sh_pass,"dedicated_total_params":ded_params,"shared_params":sh_params,"median_dedicated_total_wiring_abs":ded_wire,"median_shared_total_wiring_abs":sh_wire,"median_shared_over_dedicated_avg_ratio":float(statistics.median(ratios)),"ratio_values":ratios}
    vb=[]
    if ana["per_seed"]!=by_seed or ana["summary"]!=summary or ana["criteria"]!=crit or ana["verdict"]!=verdict: vb.append("analysis")
    if ana["new_learning_attempts"]!=9 or ana["prior_learning_attempts"]!=1751 or ana["cumulative_learning_attempts"]!=1760 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdict={verdict} criteria={crit} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h06_multitask_sharing_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdict":verdict,"new_learning_attempts":9}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

"""Independent verifier for h06_sharing_intervention_v1."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs, forward as kernel_forward  # noqa: E402
OUT=ROOT/"experiments"/"h06_sharing_intervention_v1"; CFG=ROOT/"configs"/"h06_sharing_intervention_v1.json"; MAN=OUT/"h06s_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_sharing_intervention_v1")); HIDDEN=list(range(12))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed(raw,width):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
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
    if s<=0: return 0.0
    q=pos/s; nz=q[q>0]; return float(np.exp(-np.sum(nz*np.log(nz))))
def diag_metrics(x_val,y_val,inv,active,w,c,thresh):
    base=nmse(forward_intervene(x_val,w,c),y_val,inv,active); I=np.empty((12,3))
    for idx,j in enumerate(HIDDEN): I[idx]=nmse(forward_intervene(x_val,w,c,neuron_ablate=j),y_val,inv,active)-base
    n_eff=entropy_eff(np.maximum(I.mean(axis=1),0.0)); profiles=[]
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
    eff_paths=entropy_eff(np.maximum(T.mean(axis=1),0.0)); sv=np.linalg.svd(w,compute_uv=False); p=sv*sv/max(float(np.sum(sv*sv)),1e-300); nz=p[p>0]; eff_rank=float(np.exp(-np.sum(nz*np.log(nz)))) if len(nz) else 0.0
    return {"w_l1_mass":float(np.mean(np.abs(w))),"effective_rank_w":eff_rank,"effective_neurons":n_eff,"effective_temporal_paths":eff_paths,"output_profile_overlap_mean":float(np.mean(ov)),"shared_neurons_count":shared}
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=37,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); raw={s:data[f"raw_{s}"] for s in ("train","validation","test")}; width=int(cfg["width"]); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); gate=float(cfg["gate"]); thresh=float(cfg["shared_neuron_threshold"]); x_val=embed(raw["validation"],width)
    expected={(a,f,int(s)) for a in cfg["arms"] for f in cfg["families"] for s in cfg["model_seeds"]}; seen=[(r["arm"],r["family"],int(r["seed"])) for r in runs]; recs={}; gb=[]
    if sorted(seen)!=sorted(expected) or len(runs)!=18: gb.append(["grid",len(runs)])
    for row in runs:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec
        if rec.get("status")!="ok": gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"mismatch"])
    check("run_grid_and_records",len(gb)==0,f"runs={len(runs)} bad={gb[:5]}")
    qb=[]; maxd=0.0
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]; fam=rec["family"]; y={s:data[f"{fam}_{s}"] for s in ("train","validation","test")}; inv=1.0/y["train"].var(axis=0,ddof=0)
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        d=np.load(ck,allow_pickle=False); w=np.asarray(d["w"],dtype=np.float64); c=np.asarray(d["c"],dtype=np.float64)
        if rec["arm"]=="SHARED_LOWRANK_R7":
            if "U" not in d or "V" not in d or np.max(np.abs(np.asarray(d["U"])@np.asarray(d["V"])-w))>1e-10: qb.append([rid,"factorization"])
        fv=nmse(kernel_forward(x_val,w,c,horizon,"A2"),y["validation"],inv,active); ft=nmse(kernel_forward(embed(raw["test"],width),w,c,horizon,"A2"),y["test"],inv,active)
        diffs=[float(np.max(np.abs(fv-np.array(rec["final_val_nmse"])))),float(np.max(np.abs(ft-np.array(rec["final_test_nmse"]))))]; maxd=max(maxd,max(diffs))
        if max(diffs)>1e-10: qb.append([rid,"quality",diffs])
        if bool(np.all(fv<=gate))!=bool(rec["final_val_pass"]) or bool(np.all(ft<=gate))!=bool(rec["final_test_pass"]): qb.append([rid,"pass_flag"])
        dg=diag_metrics(x_val,y["validation"],inv,active,w,c,thresh)
        for k,v in dg.items():
            if k=="shared_neurons_count":
                if int(v)!=int(rec["diagnostics"][k]): qb.append([rid,k])
            else:
                e=abs(float(v)-float(rec["diagnostics"][k])); maxd=max(maxd,e)
                if e>1e-10: qb.append([rid,k,e])
    check("quality_and_circuit_diagnostics_replayed",len(qb)==0 and maxd<=1e-10,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    per_arm={}; per_arm_by_family={}
    for arm in cfg["arms"]:
        rs=[recs[r["run_id"]] for r in runs if r["arm"]==arm]; per_arm[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"median_w_l1_mass":float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rs])),"median_effective_rank_w":float(statistics.median([r["diagnostics"]["effective_rank_w"] for r in rs])),"median_effective_neurons":float(statistics.median([r["diagnostics"]["effective_neurons"] for r in rs])),"median_effective_temporal_paths":float(statistics.median([r["diagnostics"]["effective_temporal_paths"] for r in rs])),"median_output_profile_overlap_mean":float(statistics.median([r["diagnostics"]["output_profile_overlap_mean"] for r in rs])),"median_shared_neurons_count":float(statistics.median([r["diagnostics"]["shared_neurons_count"] for r in rs])),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
        per_arm_by_family[arm]={}
        for fam in cfg["families"]:
            rf=[recs[r["run_id"]] for r in runs if r["arm"]==arm and r["family"]==fam]; per_arm_by_family[arm][fam]={"n":len(rf),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rf)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rf])),"median_w_l1_mass":float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rf])),"median_effective_neurons":float(statistics.median([r["diagnostics"]["effective_neurons"] for r in rf])),"median_effective_temporal_paths":float(statistics.median([r["diagnostics"]["effective_temporal_paths"] for r in rf]))}
    b,lr7,mv=per_arm["DENSE_BASELINE"],per_arm["SHARED_LOWRANK_R7"],per_arm["MOVE_COST_MU05"]
    lrq=bool(lr7["final_test_pass_count"]>=b["final_test_pass_count"] and lr7["median_final_test_mean"]<=1.25*b["median_final_test_mean"]+1e-4); lrr=bool(lr7["median_effective_rank_w"]<b["median_effective_rank_w"]); lrn=bool(lr7["median_effective_neurons"]<=b["median_effective_neurons"]); lrs=bool(lrq and lrr and lrn)
    mq=bool(mv["final_test_pass_count"]>=b["final_test_pass_count"]); mw=bool(mv["median_w_l1_mass"]<b["median_w_l1_mass"]); mn=bool(mv["median_effective_neurons"]<b["median_effective_neurons"]); mt=bool(mv["median_effective_temporal_paths"]<b["median_effective_temporal_paths"]); mvs=bool(mq and mw and mn and mt)
    verdicts={"lowrank_sharing":"H06_LOWRANK_SHARING_SUPPORTED" if lrs else "H06_LOWRANK_SHARING_NOT_SUPPORTED","strong_move_cost":"H06_STRONG_MOVE_COST_SUPPORTED" if mvs else "H06_STRONG_MOVE_COST_NOT_SUPPORTED"}
    crit={"lowrank":{"quality_preserved":lrq,"effective_rank_lower":lrr,"effective_neurons_le_baseline":lrn},"strong_move_cost":{"pass_ge_baseline":mq,"wire_mass_lower":mw,"effective_neurons_lower":mn,"effective_temporal_paths_lower":mt}}
    vb=[]
    if ana["per_arm"]!=per_arm or ana["per_arm_by_family"]!=per_arm_by_family: vb.append("summary")
    if ana["criteria"]!=crit or ana["verdicts"]!=verdicts: vb.append("criteria_or_verdict")
    if ana["new_learning_attempts"]!=18 or ana["prior_learning_attempts"]!=1550 or ana["cumulative_learning_attempts"]!=1568 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdicts_and_ledger_recomputed",len(vb)==0,f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h06_sharing_intervention_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdicts":verdicts,"new_learning_attempts":18}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

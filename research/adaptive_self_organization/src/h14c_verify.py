"""Independent verifier for h14_circuit_interventions_v2 (zero new learning)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs  # noqa: E402
OUT=ROOT/"experiments"/"h14_circuit_interventions_v2"; H04_EXP=ROOT/"experiments"/"h04_h06_aggregation_cost_v1"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1")); WIDTH=14; HORIZON=6; ACTIVE=(1,3,5); HIDDEN=list(range(12))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def embed(raw):
    x=np.zeros((len(raw),WIDTH),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
def forward_intervene(x,w,c,neuron_ablate=None,temporal_boundary=None):
    c0f,c1f,c2f,c3f=_poly_coeffs(c); base=_index_base(WIDTH,c.shape[0]); out=np.empty((len(x),HORIZON),dtype=np.float64); h=np.array(x,dtype=np.float64,copy=True)
    for step in range(HORIZON):
        z=h@w.T; _finite_computation(z,"preactivation"); h=_phi0_value(z); poly,_,_=_interval_data(z,base,c0f,c1f,c2f,c3f,False); h=h+poly
        if neuron_ablate is not None: h[:,neuron_ablate]=0.0
        if temporal_boundary is not None and step==temporal_boundary: h[:,HIDDEN]=0.0
        out[:,step]=(h[:,READ[0]]-h[:,READ[1]])/SQRT2
    return out
def nmse(pred,target,invvar):
    r=pred[:,list(ACTIVE)]-target; return np.mean(r*r,axis=0)*invvar
def entropy_eff(pos):
    s=float(pos.sum())
    if s<=0: return 0.0,0.0
    q=pos/s; nz=q[q>0]; return float(np.exp(-np.sum(nz*np.log(nz)))),float(q.max())
def stats(vals): return {"median":float(statistics.median(vals)),"min":float(min(vals)),"max":float(max(vals)),"values":[float(v) for v in vals]}
def main():
    cfg=json.loads((ROOT/"configs"/"h14_circuit_interventions_v2.json").read_text(encoding="utf-8")); man=json.loads((OUT/"h14c_manifest.json").read_text(encoding="utf-8")); result=json.loads((OUT/"result.json").read_text(encoding="utf-8")); rows=list(csv.DictReader((OUT/"models.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    expected={(a,f,int(s)) for a in cfg["arms"] for f in cfg["families"] for s in cfg["model_seeds"]}
    seen={(r["arm"],r["family"],int(r["seed"])) for r in rows}
    check("version_zero_learning_and_grid",result.get("version")=="h14_circuit_interventions_v2" and result.get("new_learning_attempts")==0 and len(rows)==48 and seen==expected,f"models={len(rows)}")
    h04_manifest=json.loads((H04_EXP/"h04_manifest.json").read_text(encoding="utf-8")); archive_index={r["relative_path"]:r for r in csv.DictReader((H04_EXP/"archive_manifest.csv").open(encoding="utf-8",newline=""))}
    ds_path=ARCHIVE/h04_manifest["dataset"]["path"]; ds_ok=ds_path.is_file() and raw_hash(ds_path)==h04_manifest["dataset"]["sha256_raw"]==result.get("source_dataset_sha256")
    hash_bad=[]
    for r in rows:
        rel=r["checkpoint"]; cp=ARCHIVE/rel
        if rel not in archive_index or not cp.is_file() or raw_hash(cp)!=archive_index[rel]["sha256"] or archive_index[rel]["sha256"]!=r["checkpoint_sha256"]: hash_bad.append(r["run_id"])
    check("source_dataset_and_checkpoint_hashes",ds_ok and len(hash_bad)==0,f"dataset_ok={ds_ok} bad={hash_bad[:5]}")
    data=dict(np.load(ds_path,allow_pickle=False)); x_val=embed(data["raw_validation"]); metric_bad=[]; maxd=0.0
    for r in rows:
        rid=r["run_id"]; rec=json.loads((ARCHIVE/"records"/f"{rid}.json").read_text(encoding="utf-8")); fam=r["family"]; ytr,yva=data[f"{fam}_train"],data[f"{fam}_validation"]; invvar=1.0/ytr.var(axis=0,ddof=0)
        d=np.load(ARCHIVE/r["checkpoint"],allow_pickle=False); w=np.asarray(d["w"],dtype=np.float64); c=np.asarray(d["c"],dtype=np.float64)
        base_vec=nmse(forward_intervene(x_val,w,c),yva,invvar); I=np.empty((12,3),dtype=np.float64)
        for idx,j in enumerate(HIDDEN): I[idx]=nmse(forward_intervene(x_val,w,c,neuron_ablate=j),yva,invvar)-base_vec
        mean_imp=I.mean(axis=1); n_eff,top1=entropy_eff(np.maximum(mean_imp,0.0)); profiles=[]
        for k in range(3):
            pos=np.maximum(I[:,k],0.0); s=float(pos.sum()); profiles.append(pos/s if s>0 else np.zeros(12))
        pair_ov=[]
        for a in range(3):
            for b in range(a+1,3): pair_ov.append(float(np.sum(np.minimum(profiles[a],profiles[b]))))
        overlap_mean=float(np.mean(pair_ov)); top3=[]
        for k in range(3):
            if profiles[k].sum()>0: top3.append(set(int(i) for i in np.argsort(-profiles[k],kind="stable")[:3]))
            else: top3.append(set())
        jac=[]
        for a in range(3):
            for b in range(a+1,3):
                u=top3[a]|top3[b]; jac.append(len(top3[a]&top3[b])/len(u) if u else 0.0)
        top3_jac=float(np.mean(jac)); thresh=float(cfg["shared_neuron_threshold"]); sig=[]
        for k in range(3):
            pos=np.maximum(I[:,k],0.0); s=float(pos.sum()); sig.append(set(int(j) for j in range(12) if s>0 and I[j,k]>0 and I[j,k]>=thresh*s))
        shared=int(sum(1 for j in range(12) if sum(1 for k in range(3) if j in sig[k])>=2)); T=np.empty((5,3),dtype=np.float64)
        for t in range(5): T[t]=nmse(forward_intervene(x_val,w,c,temporal_boundary=t),yva,invvar)-base_vec
        mt=T.mean(axis=1); eff_paths,top1_t=entropy_eff(np.maximum(mt,0.0)); active_paths=int(np.sum(mt>0))
        vals={"effective_neurons":n_eff,"top1_neuron_share":top1,"output_profile_overlap_mean":overlap_mean,"top3_jaccard_mean":top3_jac,"shared_neurons_count":shared,"effective_temporal_paths":eff_paths,"top1_temporal_share":top1_t,"active_positive_temporal_paths":active_paths}
        diffs=[abs(vals[k]-float(r[k])) for k in vals]; maxd=max(maxd,max(diffs))
        if max(diffs)>1e-10: metric_bad.append([rid,max(diffs)])
        if (r["final_test_pass"]=="True")!=bool(rec["final_test_pass"]) or abs(float(r["final_test_mean"])-float(rec["final_test_mean"]))>1e-12: metric_bad.append([rid,"record_quality"])
    check("model_metrics_replayed",len(metric_bad)==0 and maxd<=1e-10,f"max_abs_diff={maxd:.3e} bad={metric_bad[:5]}")
    per_arm={}
    for arm in cfg["arms"]:
        rs=[r for r in rows if r["arm"]==arm]
        per_arm[arm]={"n":len(rs),"final_test_pass_count":int(sum(r["final_test_pass"]=="True" for r in rs)),"median_final_test_mean":float(statistics.median([float(r["final_test_mean"]) for r in rs])),"median_effective_neurons":float(statistics.median([float(r["effective_neurons"]) for r in rs])),"median_top1_neuron_share":float(statistics.median([float(r["top1_neuron_share"]) for r in rs])),"median_output_profile_overlap_mean":float(statistics.median([float(r["output_profile_overlap_mean"]) for r in rs])),"median_top3_jaccard_mean":float(statistics.median([float(r["top3_jaccard_mean"]) for r in rs])),"median_shared_neurons_count":float(statistics.median([float(r["shared_neurons_count"]) for r in rs])),"median_effective_temporal_paths":float(statistics.median([float(r["effective_temporal_paths"]) for r in rs])),"median_top1_temporal_share":float(statistics.median([float(r["top1_temporal_share"]) for r in rs])),"median_active_positive_temporal_paths":float(statistics.median([float(r["active_positive_temporal_paths"]) for r in rs]))}
    def paired(arm_x,arm_y,metric):
        x={r["family"]+":"+str(r["seed"]):r for r in rows if r["arm"]==arm_x}; y={r["family"]+":"+str(r["seed"]):r for r in rows if r["arm"]==arm_y}
        return stats([float(x[k][metric])/max(float(y[k][metric]),1e-300) for k in sorted(y)])
    ratios={"causal_over_baseline_overlap":paired("CAUSAL_AGG","BASELINE","output_profile_overlap_mean"),"causal_over_shape_overlap":paired("CAUSAL_AGG","SHAPE_AGG","output_profile_overlap_mean"),"move_over_baseline_effective_temporal_paths":paired("MOVE_COST","BASELINE","effective_temporal_paths"),"move_over_baseline_effective_neurons":paired("MOVE_COST","BASELINE","effective_neurons"),"move_over_baseline_overlap":paired("MOVE_COST","BASELINE","output_profile_overlap_mean")}
    b,cagg,sagg,mv=per_arm["BASELINE"],per_arm["CAUSAL_AGG"],per_arm["SHAPE_AGG"],per_arm["MOVE_COST"]
    h04c={"causal_pass_ge_baseline":bool(cagg["final_test_pass_count"]>=b["final_test_pass_count"]),"causal_overlap_gt_baseline":bool(cagg["median_output_profile_overlap_mean"]>b["median_output_profile_overlap_mean"]),"causal_overlap_gt_shape":bool(cagg["median_output_profile_overlap_mean"]>sagg["median_output_profile_overlap_mean"])}
    h14c={"move_pass_ge_baseline":bool(mv["final_test_pass_count"]>=b["final_test_pass_count"]),"move_effective_temporal_paths_lt_baseline":bool(mv["median_effective_temporal_paths"]<b["median_effective_temporal_paths"])}
    h04v="H04_CIRCUIT_SHARING_SUPPORTED" if all(h04c.values()) else "H04_CIRCUIT_SHARING_NOT_SUPPORTED"; h14v="H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED" if all(h14c.values()) else "H14_TEMPORAL_PATH_OPTIMIZATION_NOT_SUPPORTED"
    vb=[]
    if result.get("per_arm")!=per_arm: vb.append("per_arm")
    if result.get("paired_ratios")!=ratios: vb.append("ratios")
    if result.get("h04_criteria")!=h04c or result.get("h14_criteria")!=h14c: vb.append("criteria")
    if result.get("h04_verdict")!=h04v or result.get("h14_verdict")!=h14v: vb.append("verdict")
    if result.get("new_learning_attempts")!=0 or result.get("prior_learning_attempts")!=1490 or result.get("global_learning_run_cap")!=2000: vb.append("ledger")
    check("analysis_and_verdicts_recomputed",len(vb)==0,f"h04={h04v} h14={h14v} bad={vb[:5]}")
    mbad=[]
    for item in man["files"]:
        p=REPO/item["path"]
        if not p.is_file() or raw_hash(p)!=item["sha256"]: mbad.append(item["path"])
    check("manifest_hashes",len(mbad)==0,f"files={len(man['files'])} bad={mbad}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h14_circuit_interventions_v2","kind":"zero_new_learning_independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"h04_verdict":h04v,"h14_verdict":h14v,"new_learning_attempts":0}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

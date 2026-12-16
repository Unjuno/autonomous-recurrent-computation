"""H14/R10/H04/R12 circuit-level intervention analysis v2 (zero new learning)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs  # noqa: E402
H04_EXP=ROOT/"experiments"/"h04_h06_aggregation_cost_v1"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1")); OUT=ROOT/"experiments"/"h14_circuit_interventions_v2"; CFG=ROOT/"configs"/"h14_circuit_interventions_v2.json"; MAN=OUT/"h14c_manifest.json"; VERSION="h14_circuit_interventions_v2"; WIDTH=14; HORIZON=6; ACTIVE=(1,3,5); HIDDEN=list(range(12))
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
def stats(vals):
    return {"median":float(statistics.median(vals)),"min":float(min(vals)),"max":float(max(vals)),"values":[float(v) for v in vals]}
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8"))
    for item in man["files"]:
        p=REPO/item["path"]
        if not p.is_file() or raw_hash(p)!=item["sha256"]: raise SystemExit(f"manifest hash mismatch: {item['path']}")
    if man.get("new_learning_attempts")!=0: raise SystemExit("manifest learning count mismatch")
    h04_manifest=json.loads((H04_EXP/"h04_manifest.json").read_text(encoding="utf-8")); archive_index={r["relative_path"]:r for r in csv.DictReader((H04_EXP/"archive_manifest.csv").open(encoding="utf-8",newline=""))}
    ds_path=ARCHIVE/h04_manifest["dataset"]["path"]
    if raw_hash(ds_path)!=h04_manifest["dataset"]["sha256_raw"]: raise SystemExit("source dataset hash mismatch")
    data=dict(np.load(ds_path,allow_pickle=False)); x_val=embed(data["raw_validation"])
    rows=[]
    for arm in cfg["arms"]:
        for family in cfg["families"]:
            y_train,y_val=data[f"{family}_train"],data[f"{family}_validation"]; invvar=1.0/y_train.var(axis=0,ddof=0)
            for seed in cfg["model_seeds"]:
                seed=int(seed); run_id=f"H04_{arm}_{family}_s{seed}"; rel=f"checkpoints/{run_id}.npz"
                if rel not in archive_index or raw_hash(ARCHIVE/rel)!=archive_index[rel]["sha256"]: raise SystemExit(f"checkpoint hash mismatch {run_id}")
                rec=json.loads((ARCHIVE/"records"/f"{run_id}.json").read_text(encoding="utf-8"))
                d=np.load(ARCHIVE/rel,allow_pickle=False); w=np.asarray(d["w"],dtype=np.float64); c=np.asarray(d["c"],dtype=np.float64)
                base_vec=nmse(forward_intervene(x_val,w,c),y_val,invvar)
                I=np.empty((len(HIDDEN),3),dtype=np.float64)
                for idx,j in enumerate(HIDDEN): I[idx]=nmse(forward_intervene(x_val,w,c,neuron_ablate=j),y_val,invvar)-base_vec
                mean_imp=I.mean(axis=1); n_eff,top1=entropy_eff(np.maximum(mean_imp,0.0))
                profiles=[]
                for k in range(3):
                    pos=np.maximum(I[:,k],0.0); s=float(pos.sum()); profiles.append(pos/s if s>0 else np.zeros(len(HIDDEN)))
                pair_ov=[]
                for a in range(3):
                    for b in range(a+1,3): pair_ov.append(float(np.sum(np.minimum(profiles[a],profiles[b]))))
                overlap_mean=float(np.mean(pair_ov))
                top3=[]
                for k in range(3):
                    if profiles[k].sum()>0:
                        order=np.argsort(-profiles[k],kind="stable")[:3]; top3.append(set(int(i) for i in order))
                    else: top3.append(set())
                jac=[]
                for a in range(3):
                    for b in range(a+1,3):
                        u=top3[a]|top3[b]; jac.append(len(top3[a]&top3[b])/len(u) if u else 0.0)
                top3_jac=float(np.mean(jac))
                thresh=float(cfg["shared_neuron_threshold"]); sig=[]
                for k in range(3):
                    pos=np.maximum(I[:,k],0.0); s=float(pos.sum()); sig.append(set(int(j) for j in range(len(HIDDEN)) if s>0 and I[j,k]>0 and I[j,k]>=thresh*s))
                shared=int(sum(1 for j in range(len(HIDDEN)) if sum(1 for k in range(3) if j in sig[k])>=2))
                T=np.empty((5,3),dtype=np.float64)
                for t in range(5): T[t]=nmse(forward_intervene(x_val,w,c,temporal_boundary=t),y_val,invvar)-base_vec
                mt=T.mean(axis=1); eff_paths,top1_t=entropy_eff(np.maximum(mt,0.0)); active_paths=int(np.sum(mt>0))
                row={"run_id":run_id,"arm":arm,"family":family,"seed":seed,"final_test_pass":bool(rec["final_test_pass"]),"final_test_mean":float(rec["final_test_mean"]),"effective_neurons":n_eff,"top1_neuron_share":top1,"output_profile_overlap_mean":overlap_mean,"top3_jaccard_mean":top3_jac,"shared_neurons_count":shared,"effective_temporal_paths":eff_paths,"top1_temporal_share":top1_t,"active_positive_temporal_paths":active_paths,"checkpoint":rel,"checkpoint_sha256":archive_index[rel]["sha256"]}
                rows.append(row)
    with (OUT/"models.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    per_arm={}
    for arm in cfg["arms"]:
        rs=[r for r in rows if r["arm"]==arm]
        per_arm[arm]={"n":len(rs),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_effective_neurons":float(statistics.median([r["effective_neurons"] for r in rs])),"median_top1_neuron_share":float(statistics.median([r["top1_neuron_share"] for r in rs])),"median_output_profile_overlap_mean":float(statistics.median([r["output_profile_overlap_mean"] for r in rs])),"median_top3_jaccard_mean":float(statistics.median([r["top3_jaccard_mean"] for r in rs])),"median_shared_neurons_count":float(statistics.median([r["shared_neurons_count"] for r in rs])),"median_effective_temporal_paths":float(statistics.median([r["effective_temporal_paths"] for r in rs])),"median_top1_temporal_share":float(statistics.median([r["top1_temporal_share"] for r in rs])),"median_active_positive_temporal_paths":float(statistics.median([r["active_positive_temporal_paths"] for r in rs]))}
    def paired(arm_x,arm_y,metric): 
        x={r["family"]+":"+str(r["seed"]):r for r in rows if r["arm"]==arm_x}; y={r["family"]+":"+str(r["seed"]):r for r in rows if r["arm"]==arm_y}
        vals=[x[k][metric]/max(y[k][metric],1e-300) for k in sorted(y)]; return stats(vals)
    ratios={"causal_over_baseline_overlap":paired("CAUSAL_AGG","BASELINE","output_profile_overlap_mean"),"causal_over_shape_overlap":paired("CAUSAL_AGG","SHAPE_AGG","output_profile_overlap_mean"),"move_over_baseline_effective_temporal_paths":paired("MOVE_COST","BASELINE","effective_temporal_paths"),"move_over_baseline_effective_neurons":paired("MOVE_COST","BASELINE","effective_neurons"),"move_over_baseline_overlap":paired("MOVE_COST","BASELINE","output_profile_overlap_mean")}
    b,cagg,sagg,mv=per_arm["BASELINE"],per_arm["CAUSAL_AGG"],per_arm["SHAPE_AGG"],per_arm["MOVE_COST"]
    h04_criteria={"causal_pass_ge_baseline":bool(cagg["final_test_pass_count"]>=b["final_test_pass_count"]),"causal_overlap_gt_baseline":bool(cagg["median_output_profile_overlap_mean"]>b["median_output_profile_overlap_mean"]),"causal_overlap_gt_shape":bool(cagg["median_output_profile_overlap_mean"]>sagg["median_output_profile_overlap_mean"])}
    h14_criteria={"move_pass_ge_baseline":bool(mv["final_test_pass_count"]>=b["final_test_pass_count"]),"move_effective_temporal_paths_lt_baseline":bool(mv["median_effective_temporal_paths"]<b["median_effective_temporal_paths"])}
    h04_verdict="H04_CIRCUIT_SHARING_SUPPORTED" if all(h04_criteria.values()) else "H04_CIRCUIT_SHARING_NOT_SUPPORTED"
    h14_verdict="H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED" if all(h14_criteria.values()) else "H14_TEMPORAL_PATH_OPTIMIZATION_NOT_SUPPORTED"
    result={"study":"ARC-AOS","version":VERSION,"kind":"zero_new_learning_circuit_intervention_analysis","generated_utc":datetime.now(timezone.utc).isoformat(),"new_learning_attempts":0,"prior_learning_attempts":1490,"global_learning_run_cap":2000,"source_study":"h04_h06_aggregation_cost_v1","source_dataset_sha256":h04_manifest["dataset"]["sha256_raw"],"counts":{"models":len(rows)},"metric_definitions":{"output_profile_overlap_mean":"mean pairwise sum_j min(v_kj,v_lj) of positive output-normalized neuron-ablation profiles over hidden neurons0..11 on validation512","effective_temporal_paths":"exp entropy of positive normalized temporal-boundary knockout impacts at boundaries after steps1..5, hidden coords0..11 zeroed, readout12/13 kept","effective_neurons":"exp entropy of positive normalized mean neuron-ablation impacts (H14 v1 definition)"},"per_arm":per_arm,"paired_ratios":ratios,"h04_criteria":h04_criteria,"h14_criteria":h14_criteria,"h04_verdict":h04_verdict,"h14_verdict":h14_verdict,"r12_scope_note":"Within-model three-output circuit overlap computed as narrow structural context only; no cumulative cross-task reuse test; broad R12 remains NOT_VERIFIED. H06/R05 movement-cost/circuit sharing remains NOT_VERIFIED.","limits":"Fixed width14 horizon6 K1 A2, four synthetic families, H04 arms, validation512 causal interventions; temporal-boundary/output-overlap probes are narrow operational proxies, not exhaustive circuit discovery or movement-cost economics; no new learning, specialist-circuit/basis/language/Transformer/final-target claim."}
    (OUT/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"h04_verdict":h04_verdict,"h14_verdict":h14_verdict,"per_arm":per_arm,"h04_criteria":h04_criteria,"h14_criteria":h14_criteria,"paired_ratios_medians":{k:v["median"] for k,v in ratios.items()}},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

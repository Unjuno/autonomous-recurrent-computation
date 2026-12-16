"""R12 circuit-level cumulative-reuse intervention analysis v1 (zero new learning)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs  # noqa: E402
H08_EXP=ROOT/"experiments"/"h08_h09_basis_composite_v1"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_h09_v1")); OUT=ROOT/"experiments"/"r12_circuit_reuse_v1"; CFG=ROOT/"configs"/"r12_circuit_reuse_v1.json"; MAN=OUT/"r12c_manifest.json"; VERSION="r12_circuit_reuse_v1"; WIDTH=14; HORIZON=6; ACTIVE=(1,3,5); HIDDEN=list(range(12))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def embed(raw):
    x=np.zeros((len(raw),WIDTH),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
def forward_intervene(x,w,c,neuron_ablate=None):
    c0f,c1f,c2f,c3f=_poly_coeffs(c); base=_index_base(WIDTH,c.shape[0]); out=np.empty((len(x),HORIZON),dtype=np.float64); h=np.array(x,dtype=np.float64,copy=True)
    for step in range(HORIZON):
        z=h@w.T; _finite_computation(z,"preactivation"); h=_phi0_value(z); poly,_,_=_interval_data(z,base,c0f,c1f,c2f,c3f,False); h=h+poly
        if neuron_ablate is not None: h[:,neuron_ablate]=0.0
        out[:,step]=(h[:,READ[0]]-h[:,READ[1]])/SQRT2
    return out
def nmse(pred,target,inv):
    r=pred[:,list(ACTIVE)]-target; return np.mean(r*r,axis=0)*inv
def profile_metrics(x,y,inv,w,c):
    base=nmse(forward_intervene(x,w,c),y,inv); I=np.empty((12,3),dtype=np.float64)
    for j in range(12): I[j]=nmse(forward_intervene(x,w,c,neuron_ablate=j),y,inv)-base
    m=I.mean(axis=1); pos=np.maximum(m,0.0); s=float(pos.sum()); q=pos/s if s>0 else np.zeros(12)
    top4=[int(i) for i in np.argsort(-m,kind="stable")[:4]]; bottom4=[int(i) for i in np.argsort(m,kind="stable")[:4]]
    return {"base_nmse":float(np.mean(base)),"base_vec":[float(v) for v in base],"mean_impact":[float(v) for v in m],"profile":[float(v) for v in q],"top4":top4,"bottom4":bottom4,"I":I}
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8"))
    for item in man["files"]:
        p=REPO/item["path"]
        if not p.is_file() or raw_hash(p)!=item["sha256"]: raise SystemExit(f"manifest hash mismatch: {item['path']}")
    h08=json.loads((H08_EXP/"h08_manifest.json").read_text(encoding="utf-8")); archive_index={r["relative_path"]:r for r in csv.DictReader((H08_EXP/"archive_manifest.csv").open(encoding="utf-8",newline=""))}
    ds_path=ARCHIVE/h08["dataset"]["path"]
    if raw_hash(ds_path)!=h08["dataset"]["sha256_raw"]: raise SystemExit("source dataset hash mismatch")
    data=dict(np.load(ds_path,allow_pickle=False)); x_val=embed(data["raw_validation"])
    for kind in ("basis","composite"):
        pass
    y_basis=data["basis_validation"]; inv_basis=1.0/data["basis_train"].var(axis=0,ddof=0); y_comp=data["composite_validation"]; inv_comp=1.0/data["composite_train"].var(axis=0,ddof=0)
    per_seed={}; rows=[]
    for seed in cfg["model_seeds"]:
        seed=int(seed)
        ids={k:f"H08_s{seed}_{k}" for k in ("stageA_basis","stageB_pretrain","stageB_scratch")}
        for k,rid in ids.items():
            rel=f"checkpoints/{rid}.npz"
            if rel not in archive_index or raw_hash(ARCHIVE/rel)!=archive_index[rel]["sha256"]: raise SystemExit(f"checkpoint hash mismatch {rid}")
        rec_pre=json.loads((ARCHIVE/"records"/f"{ids['stageB_pretrain']}.json").read_text(encoding="utf-8")); rec_scr=json.loads((ARCHIVE/"records"/f"{ids['stageB_scratch']}.json").read_text(encoding="utf-8"))
        dA=np.load(ARCHIVE/"checkpoints"/f"{ids['stageA_basis']}.npz",allow_pickle=False); wA,cA=np.asarray(dA["w"],dtype=np.float64),np.asarray(dA["c"],dtype=np.float64)
        mA=profile_metrics(x_val,y_basis,inv_basis,wA,cA); SA=set(mA["top4"]); LA=set(mA["bottom4"]); qA=np.array(mA["profile"])
        def eval_ckpt(w,c):
            mb=profile_metrics(x_val,y_comp,inv_comp,w,c); qB=np.array(mb["profile"]); SB=set(mb["top4"])
            base_vec=np.array([float(v) for v in mb["base_vec"]])
            def set_inc(indices):
                nm=nmse(forward_intervene(x_val,w,c,neuron_ablate=list(indices)),y_comp,inv_comp); return float(np.mean(nm-base_vec))
            it=set_inc(SA); ib=set_inc(LA); spec=it-ib; ov=float(np.sum(np.minimum(qA,qB))); jac=float(len(SA&SB)/len(SA|SB))
            return {"base_composite_nmse":float(np.mean(base_vec)),"impact_top4":it,"impact_bottom4":ib,"specificity":spec,"profile_overlap":ov,"top4_jaccard":jac,"composite_top4":mb["top4"]}
        dP=np.load(ARCHIVE/"checkpoints"/f"{ids['stageB_pretrain']}.npz",allow_pickle=False); wP,cP=np.asarray(dP["w"],dtype=np.float64),np.asarray(dP["c"],dtype=np.float64)
        dS=np.load(ARCHIVE/"checkpoints"/f"{ids['stageB_scratch']}.npz",allow_pickle=False); wS3,cS3=np.asarray(dS["w_3000"],dtype=np.float64),np.asarray(dS["c_3000"],dtype=np.float64); wS6,cS6=np.asarray(dS["w"],dtype=np.float64),np.asarray(dS["c"],dtype=np.float64)
        p=eval_ckpt(wP,cP); s3=eval_ckpt(wS3,cS3); s6=eval_ckpt(wS6,cS6)
        per_seed[str(seed)]={"stageA_basis_top4":mA["top4"],"stageA_basis_bottom4":mA["bottom4"],"stageA_basis_profile":[float(v) for v in qA],"pretrain":p,"scratch3000":s3,"scratch6000":s6,"pretrain_test_pass":bool(rec_pre["final_test_pass"]),"scratch3000_test_pass":bool(rec_scr["captured"]["test_pass"]),"scratch6000_test_pass":bool(rec_scr["final_test_pass"])}
        for name,x in [("pretrain",p),("scratch3000",s3),("scratch6000",s6)]:
            rows.append({"seed":seed,"checkpoint_kind":name,"base_composite_nmse":x["base_composite_nmse"],"impact_top4":x["impact_top4"],"impact_bottom4":x["impact_bottom4"],"specificity":x["specificity"],"profile_overlap":x["profile_overlap"],"top4_jaccard":x["top4_jaccard"],"composite_top4":json.dumps(x["composite_top4"]),"stageA_top4":json.dumps(mA["top4"])})
    with (OUT/"models.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    seeds=[str(s) for s in cfg["model_seeds"]]
    def paired(metric): return [per_seed[s]["pretrain"][metric]-per_seed[s]["scratch3000"][metric] for s in seeds]
    deltas={"specificity":paired("specificity"),"profile_overlap":paired("profile_overlap"),"top4_jaccard":paired("top4_jaccard")}
    med=lambda vals: float(statistics.median(vals))
    pre_pass=int(sum(per_seed[s]["pretrain_test_pass"] for s in seeds)); scr3_pass=int(sum(per_seed[s]["scratch3000_test_pass"] for s in seeds))
    crit={"pretrain_pass_ge_scratch3000":bool(pre_pass>=scr3_pass)}
    for k in ("specificity","profile_overlap","top4_jaccard"):
        crit[f"median_delta_{k}_gt_0"]=bool(med(deltas[k])>0.0); crit[f"at_least_2of3_delta_{k}_gt_0"]=bool(sum(v>0 for v in deltas[k])>=2)
    verdict="R12_CIRCUIT_REUSE_SUPPORTED" if all(crit.values()) else "R12_CIRCUIT_REUSE_NOT_SUPPORTED"
    summary={}
    for kind in ("pretrain","scratch3000","scratch6000"):
        summary[kind]={m:med([per_seed[s][kind][m] for s in seeds]) for m in ("base_composite_nmse","impact_top4","impact_bottom4","specificity","profile_overlap","top4_jaccard")}
    result={"study":"ARC-AOS","version":VERSION,"kind":"zero_new_learning_circuit_reuse_intervention","generated_utc":datetime.now(timezone.utc).isoformat(),"new_learning_attempts":0,"prior_learning_attempts":1568,"global_learning_run_cap":2000,"source_study":"h08_h09_basis_composite_v1","source_dataset_sha256":h08["dataset"]["sha256_raw"],"counts":{"seeds":len(seeds),"rows":len(rows)},"per_seed":per_seed,"paired_deltas_pretrain_minus_scratch3000":deltas,"medians_by_checkpoint":summary,"pass_counts":{"pretrain_final":pre_pass,"scratch3000_captured":scr3_pass,"scratch6000_final":int(sum(per_seed[s]["scratch6000_test_pass"] for s in seeds))},"criteria":crit,"verdict":verdict,"r12_scope_note":"Narrow Stage-A-important-neuron persistence/causal-impact test under Stage-B pretraining vs scratch only; no full function/circuit equivalence, cross-task cost saving or cumulative capability claim; broad R12/H08/H09/final targets remain NOT_VERIFIED.","limits":"Zero-learning reanalysis of 9 frozen H08/H09 checkpoints, 3 seeds, width14/horizon6, validation512 neuron set-ablation/profile proxies only; no new learning, language, Transformer, specialist-circuit or final-target claim."}
    (OUT/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"verdict":verdict,"criteria":crit,"medians_by_checkpoint":summary,"paired_deltas":deltas,"pass_counts":result["pass_counts"]},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

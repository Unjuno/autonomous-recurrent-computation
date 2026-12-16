"""Independent verifier for r12_circuit_reuse_v1 (zero new learning)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs  # noqa: E402
OUT=ROOT/"experiments"/"r12_circuit_reuse_v1"; H08_EXP=ROOT/"experiments"/"h08_h09_basis_composite_v1"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_h09_v1")); CFG=ROOT/"configs"/"r12_circuit_reuse_v1.json"; MAN=OUT/"r12c_manifest.json"; WIDTH=14; HORIZON=6; ACTIVE=(1,3,5)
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
    return {"base_vec":base,"mean":float(np.mean(base)),"mean_impact":m,"profile":q,"top4":[int(i) for i in np.argsort(-m,kind="stable")[:4]],"bottom4":[int(i) for i in np.argsort(m,kind="stable")[:4]]}
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); res=json.loads((OUT/"result.json").read_text(encoding="utf-8")); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    mbad=[]
    for item in man["files"]:
        p=REPO/item["path"]
        if not p.is_file() or raw_hash(p)!=item["sha256"]: mbad.append(item["path"])
    check("manifest_hashes",len(mbad)==0,f"files={len(man['files'])} bad={mbad}")
    h08=json.loads((H08_EXP/"h08_manifest.json").read_text(encoding="utf-8")); archive_index={r["relative_path"]:r for r in csv.DictReader((H08_EXP/"archive_manifest.csv").open(encoding="utf-8",newline=""))}; ds_path=ARCHIVE/h08["dataset"]["path"]
    ds_ok=ds_path.is_file() and raw_hash(ds_path)==h08["dataset"]["sha256_raw"]==man["source_dataset_sha256"]==res["source_dataset_sha256"]
    hbad=[]
    for seed in cfg["model_seeds"]:
        for k in ("stageA_basis","stageB_pretrain","stageB_scratch"):
            rid=f"H08_s{seed}_{k}"; rel=f"checkpoints/{rid}.npz"
            if rel not in archive_index or not (ARCHIVE/rel).is_file() or raw_hash(ARCHIVE/rel)!=archive_index[rel]["sha256"]: hbad.append(rid)
            rr=f"records/{rid}.json"
            if rr not in archive_index or not (ARCHIVE/rr).is_file() or raw_hash(ARCHIVE/rr)!=archive_index[rr]["sha256"]: hbad.append(rr)
    check("source_dataset_and_checkpoint_hashes",ds_ok and len(hbad)==0,f"dataset_ok={ds_ok} bad={hbad[:5]}")
    data=dict(np.load(ds_path,allow_pickle=False)); x_val=embed(data["raw_validation"]); y_basis=data["basis_validation"]; inv_basis=1.0/data["basis_train"].var(axis=0,ddof=0); y_comp=data["composite_validation"]; inv_comp=1.0/data["composite_train"].var(axis=0,ddof=0)
    seeds=[str(s) for s in cfg["model_seeds"]]; per_seed={}; maxd=0.0
    for seed_s in seeds:
        seed=int(seed_s); ids={k:f"H08_s{seed}_{k}" for k in ("stageA_basis","stageB_pretrain","stageB_scratch")}
        dA=np.load(ARCHIVE/"checkpoints"/f"{ids['stageA_basis']}.npz",allow_pickle=False); wA,cA=np.asarray(dA["w"],dtype=np.float64),np.asarray(dA["c"],dtype=np.float64); mA=profile_metrics(x_val,y_basis,inv_basis,wA,cA); SA=set(mA["top4"]); LA=set(mA["bottom4"]); qA=mA["profile"]
        dP=np.load(ARCHIVE/"checkpoints"/f"{ids['stageB_pretrain']}.npz",allow_pickle=False); wP,cP=np.asarray(dP["w"],dtype=np.float64),np.asarray(dP["c"],dtype=np.float64)
        dS=np.load(ARCHIVE/"checkpoints"/f"{ids['stageB_scratch']}.npz",allow_pickle=False); wS3,cS3=np.asarray(dS["w_3000"],dtype=np.float64),np.asarray(dS["c_3000"],dtype=np.float64); wS6,cS6=np.asarray(dS["w"],dtype=np.float64),np.asarray(dS["c"],dtype=np.float64)
        def ev(w,c):
            mb=profile_metrics(x_val,y_comp,inv_comp,w,c); SB=set(mb["top4"]); bv=mb["base_vec"]
            def inc(idset):
                nm=nmse(forward_intervene(x_val,w,c,neuron_ablate=list(idset)),y_comp,inv_comp); return float(np.mean(nm-bv))
            it=inc(SA); ib=inc(LA); return {"base_composite_nmse":float(mb["mean"]),"impact_top4":it,"impact_bottom4":ib,"specificity":it-ib,"profile_overlap":float(np.sum(np.minimum(qA,mb["profile"]))),"top4_jaccard":float(len(SA&SB)/len(SA|SB)),"composite_top4":mb["top4"]}
        p=ev(wP,cP); s3=ev(wS3,cS3); s6=ev(wS6,cS6); rec_pre=json.loads((ARCHIVE/"records"/f"{ids['stageB_pretrain']}.json").read_text(encoding="utf-8")); rec_scr=json.loads((ARCHIVE/"records"/f"{ids['stageB_scratch']}.json").read_text(encoding="utf-8"))
        per_seed[seed_s]={"stageA_basis_top4":mA["top4"],"stageA_basis_bottom4":mA["bottom4"],"stageA_basis_profile":[float(v) for v in qA],"pretrain":p,"scratch3000":s3,"scratch6000":s6,"pretrain_test_pass":bool(rec_pre["final_test_pass"]),"scratch3000_test_pass":bool(rec_scr["captured"]["test_pass"]),"scratch6000_test_pass":bool(rec_scr["final_test_pass"])}
        ref=res["per_seed"][seed_s]
        for kk in ("pretrain","scratch3000","scratch6000"):
            for m in ("base_composite_nmse","impact_top4","impact_bottom4","specificity","profile_overlap","top4_jaccard"):
                df=abs(float(per_seed[seed_s][kk][m])-float(ref[kk][m])); maxd=max(maxd,df)
                if df>1e-10: hbad.append([seed_s,kk,m,df])
            if per_seed[seed_s][kk]["composite_top4"]!=ref[kk]["composite_top4"]: hbad.append([seed_s,kk,"top4"])
        if per_seed[seed_s]["stageA_basis_top4"]!=ref["stageA_basis_top4"] or per_seed[seed_s]["stageA_basis_bottom4"]!=ref["stageA_basis_bottom4"]: hbad.append([seed_s,"stageA_sets"])
    check("per_seed_metrics_replayed",len(hbad)==0 and maxd<=1e-10,f"max_abs_diff={maxd:.3e} bad={hbad[:5]}")
    def paired(metric): return [per_seed[s]["pretrain"][metric]-per_seed[s]["scratch3000"][metric] for s in seeds]
    deltas={"specificity":paired("specificity"),"profile_overlap":paired("profile_overlap"),"top4_jaccard":paired("top4_jaccard")}; med=lambda vals: float(statistics.median(vals))
    pre_pass=int(sum(per_seed[s]["pretrain_test_pass"] for s in seeds)); scr3_pass=int(sum(per_seed[s]["scratch3000_test_pass"] for s in seeds)); crit={"pretrain_pass_ge_scratch3000":bool(pre_pass>=scr3_pass)}
    for k in ("specificity","profile_overlap","top4_jaccard"): crit[f"median_delta_{k}_gt_0"]=bool(med(deltas[k])>0.0); crit[f"at_least_2of3_delta_{k}_gt_0"]=bool(sum(v>0 for v in deltas[k])>=2)
    verdict="R12_CIRCUIT_REUSE_SUPPORTED" if all(crit.values()) else "R12_CIRCUIT_REUSE_NOT_SUPPORTED"; summary={kind:{m:med([per_seed[s][kind][m] for s in seeds]) for m in ("base_composite_nmse","impact_top4","impact_bottom4","specificity","profile_overlap","top4_jaccard")} for kind in ("pretrain","scratch3000","scratch6000")}
    vb=[]
    if res["verdict"]!=verdict or res["criteria"]!=crit or res["paired_deltas_pretrain_minus_scratch3000"]!=deltas or res["medians_by_checkpoint"]!=summary: vb.append("analysis")
    if res["new_learning_attempts"]!=0 or res["prior_learning_attempts"]!=1568 or res["global_learning_run_cap"]!=2000: vb.append("ledger")
    if res["pass_counts"]!={"pretrain_final":pre_pass,"scratch3000_captured":scr3_pass,"scratch6000_final":int(sum(per_seed[s]["scratch6000_test_pass"] for s in seeds))}: vb.append("pass_counts")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdict={verdict} criteria={crit} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"r12_circuit_reuse_v1","kind":"zero_new_learning_independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdict":verdict,"new_learning_attempts":0}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

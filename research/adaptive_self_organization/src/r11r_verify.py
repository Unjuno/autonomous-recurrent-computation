"""Independent verifier for r11_rule_agreement_v1 (zero new learning)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.h10_arc_model import ArcJepaNet  # noqa: E402
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
OUT=ROOT/"experiments"/"r11_rule_agreement_v1"; CFG=ROOT/"configs"/"r11_rule_agreement_v1.json"; MAN=OUT/"r11r_manifest.json"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def targets_np(raw):
    u,v=raw[:,0],raw[:,1]; return np.column_stack([0.5*u*u,0.5*v*v,0.5*u*v])
def cka(a,b):
    a=a-a.mean(0,keepdims=True); b=b-b.mean(0,keepdims=True)
    return float(np.linalg.norm(a.T@b,"fro")**2/max((np.linalg.norm(a.T@a,"fro")**2*np.linalg.norm(b.T@b,"fro")**2)**0.5,1e-300))
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); res=json.loads((OUT/"result.json").read_text(encoding="utf-8")); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    mbad=[]
    for item in man["files"]:
        p=REPO/item["path"]
        if not p.is_file() or raw_hash(p)!=item["sha256"]: mbad.append(item["path"])
    check("manifest_hashes",len(mbad)==0,f"files={len(man['files'])} bad={mbad}")
    hbad=[]; recomputed={}; maxd=0.0
    for study in cfg["source_studies"]:
        exp=ROOT/"experiments"/study; arch=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_"+study)); cr=json.loads((exp/("h10_arc_manifest.json" if study=="h10_arc_jepa_v1" else "h10v2_manifest.json")).read_text(encoding="utf-8")); idx={r["relative_path"]:r for r in csv.DictReader((exp/"archive_manifest.csv").open(encoding="utf-8",newline=""))}; ds=arch/cr["dataset"]["path"]
        if raw_hash(ds)!=cr["dataset"]["sha256_raw"]: hbad.append(study+"_dataset")
        data=dict(np.load(ds,allow_pickle=False)); xa_tr=data["raw_train"]; xa_te=data["raw_test"]; xb_tr=xa_tr[:,[1,0]]; xb_te=xa_te[:,[1,0]]; ya_tr,yb_tr=targets_np(xa_tr),targets_np(xb_tr); ya_te,yb_te=targets_np(xa_te),targets_np(xb_te); invvar=1.0/np.vstack([ya_tr,yb_tr]).var(axis=0,ddof=0); denom=float(np.var(np.concatenate([ya_tr[:,0]*ya_tr[:,1],yb_tr[:,0]*yb_tr[:,1]]),ddof=0)); recs=[]
        for p in sorted((arch/"records").glob("*.json")):
            rec=json.loads(p.read_text(encoding="utf-8")); rid=rec["run_id"]; rel=f"checkpoints/{rid}.pt"
            if rel not in idx or raw_hash(arch/rel)!=idx[rel]["sha256"] or raw_hash(arch/rel)!=rec["checkpoint_sha256"]: hbad.append(rid); continue
            if "records/"+f"{rid}.json" not in idx or raw_hash(arch/"records"/f"{rid}.json")!=idx["records/"+f"{rid}.json"]["sha256"]: hbad.append(rid+"_rec")
            if study=="h10_arc_jepa_v1": net=ArcJepaNet(int(cfg["width"]),int(cfg["pred_hidden"]),int(cfg["horizon"]))
            else: net=ArcJEPA2Net(int(cfg["width"]),int(cfg["pred_hidden"]),int(cfg["horizon"]),float(rec.get("ema_tau",0.99)))
            net.load_state_dict(torch.load(arch/rel,map_location="cpu")); net.eval()
            with torch.no_grad():
                oa,sa=net.forward_raw(torch.tensor(xa_te,dtype=torch.float32)); ob,sb=net.forward_raw(torch.tensor(xb_te,dtype=torch.float32)); oa=oa.numpy().astype(np.float64); ob=ob.numpy().astype(np.float64); hA=sa[-1].numpy().astype(np.float64); hB=sb[-1].numpy().astype(np.float64)
            va=np.mean((oa-ya_te)**2,axis=0)*invvar; vb=np.mean((ob-yb_te)**2,axis=0)*invvar; test_vec=np.concatenate([va,vb]); test_mean=float(np.mean(test_vec)); test_pass=bool(np.all(test_vec<=float(cfg["gate"]))); swap_err=float(np.mean(np.mean((ob-oa[:,[1,0,2]])**2,axis=0)*invvar)); rA=oa[:,0]*oa[:,1]-oa[:,2]**2; rB=ob[:,0]*ob[:,1]-ob[:,2]**2; alg_err=float(np.mean((rA*rA+rB*rB)/2.0)/denom); ckv=cka(hA,hB)
            recs.append({"run_id":rid,"study":study,"arm":rec["arm"],"seed":int(rec["seed"]),"task_test_mean":test_mean,"task_test_pass":test_pass,"latent_cka":ckv,"swap_equivariance_error":swap_err,"algebraic_identity_error":alg_err,"record_final_test_mean":float(rec["final_test_mean"]),"record_latent_cka":float(rec.get("latent_cka",float("nan"))),"checkpoint":f"../{study}/checkpoints/{rid}.pt"})
        recomputed[study]=recs
    check("source_hashes_and_checkpoint_metrics_replayed",len(hbad)==0,f"bad={hbad[:5]}")
    # compare rows and medians/verdict with result
    rb=[]
    for study in cfg["source_studies"]:
        ref=res["per_study"][study]; recs=recomputed[study]
        for arm in sorted(set(r["arm"] for r in recs)):
            rs=[r for r in recs if r["arm"]==arm]; med=lambda key: float(statistics.median([r[key] for r in rs])); sref=ref["arms"][arm]
            for k in ("median_task_test_mean","median_latent_cka","median_swap_equivariance_error","median_algebraic_identity_error"):
                val=med({"median_task_test_mean":"task_test_mean","median_latent_cka":"latent_cka","median_swap_equivariance_error":"swap_equivariance_error","median_algebraic_identity_error":"algebraic_identity_error"}[k]); df=abs(val-float(sref[k])); maxd=max(maxd,df)
                if df>1e-12: rb.append([study,arm,k,df])
            if int(sref["task_test_pass_count"])!=int(sum(r["task_test_pass"] for r in rs)) or int(sref["n"])!=len(rs): rb.append([study,arm,"counts"])
        # per-seed compare
        refmap={r["run_id"]:r for r in ref["per_seed"]}
        for r in recs:
            rr=refmap.get(r["run_id"])
            if rr is None: rb.append([study,r["run_id"],"missing"]); continue
            for k in ("task_test_mean","latent_cka","swap_equivariance_error","algebraic_identity_error"):
                df=abs(float(r[k])-float(rr[k])); maxd=max(maxd,df)
                if df>1e-12: rb.append([study,r["run_id"],k,df])
            if r["task_test_pass"]!=rr["task_test_pass"]: rb.append([study,r["run_id"],"pass"])
    v2=res["per_study"]["h10_arc_jepa_v2"]["arms"]; s2=v2["SUPERVISED"]; j2=v2["JEPA_EMA"]; s_imp=bool(j2["median_latent_cka"]>s2["median_latent_cka"]); r_imp=bool(j2["median_swap_equivariance_error"]<s2["median_swap_equivariance_error"] and j2["median_algebraic_identity_error"]<s2["median_algebraic_identity_error"]); verdict="R11_STATE_RULE_DISSOCIATION_SUPPORTED" if (s_imp and not r_imp) else "R11_STATE_RULE_DISSOCIATION_NOT_SUPPORTED"; crit={"median_cka_jepa_gt_supervised":s_imp,"median_swap_error_jepa_lt_supervised":bool(j2["median_swap_equivariance_error"]<s2["median_swap_equivariance_error"]),"median_alg_error_jepa_lt_supervised":bool(j2["median_algebraic_identity_error"]<s2["median_algebraic_identity_error"])}
    if res["verdict"]!=verdict or res["primary_comparison"]["criteria"]!=crit or bool(res["primary_comparison"]["state_alignment_improved"])!=s_imp or bool(res["primary_comparison"]["rule_agreement_improved"])!=r_imp: rb.append("verdict")
    if res["new_learning_attempts"]!=0 or res["prior_learning_attempts"]!=1625 or res["global_learning_run_cap"]!=2000: rb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(rb)==0,f"verdict={verdict} criteria={crit} bad={rb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"r11_rule_agreement_v1","kind":"zero_new_learning_independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdict":verdict,"new_learning_attempts":0}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

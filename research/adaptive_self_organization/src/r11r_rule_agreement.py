"""R11 state-agreement vs computation-rule-agreement analysis v1 (zero new learning)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from datetime import datetime, timezone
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
OUT=ROOT/"experiments"/"r11_rule_agreement_v1"; CFG=ROOT/"configs"/"r11_rule_agreement_v1.json"; MAN=OUT/"r11r_manifest.json"; VERSION="r11_rule_agreement_v1"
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
def load_study(name):
    exp=ROOT/"experiments"/name; arch=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_"+name))
    cr=json.loads((exp/("h10_arc_manifest.json" if name=="h10_arc_jepa_v1" else "h10v2_manifest.json")).read_text(encoding="utf-8"))
    idx={r["relative_path"]:r for r in csv.DictReader((exp/"archive_manifest.csv").open(encoding="utf-8",newline=""))}
    ds=arch/cr["dataset"]["path"]
    if raw_hash(ds)!=cr["dataset"]["sha256_raw"]: raise SystemExit(f"dataset hash mismatch {name}")
    return exp,arch,cr,idx,ds
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8"))
    for item in man["files"]:
        p=REPO/item["path"]
        if not p.is_file() or raw_hash(p)!=item["sha256"]: raise SystemExit(f"manifest hash mismatch {item['path']}")
    rows=[]; per_study={}
    for study in cfg["source_studies"]:
        exp,arch,cr,idx,ds=load_study(study); data=dict(np.load(ds,allow_pickle=False))
        xa_tr=data["raw_train"]; xa_te=data["raw_test"]; xb_tr=xa_tr[:,[1,0]]; xb_te=xa_te[:,[1,0]]; ya_tr,yb_tr=targets_np(xa_tr),targets_np(xb_tr); ya_te,yb_te=targets_np(xa_te),targets_np(xb_te)
        invvar=1.0/np.vstack([ya_tr,yb_tr]).var(axis=0,ddof=0); denom=float(np.var(np.concatenate([ya_tr[:,0]*ya_tr[:,1],yb_tr[:,0]*yb_tr[:,1]]),ddof=0))
        recs=[]
        for p in sorted((arch/"records").glob("*.json")):
            rec=json.loads(p.read_text(encoding="utf-8")); rid=rec["run_id"]; rel=f"checkpoints/{rid}.pt"
            if rel not in idx or raw_hash(arch/rel)!=idx[rel]["sha256"] or raw_hash(arch/rel)!=rec["checkpoint_sha256"]: raise SystemExit(f"checkpoint hash mismatch {rid}")
            if rel not in idx or raw_hash(arch/"records"/f"{rid}.json")!=idx["records/"+f"{rid}.json"]["sha256"]: raise SystemExit(f"record hash mismatch {rid}")
            if study=="h10_arc_jepa_v1": net=ArcJepaNet(int(cfg["width"]),int(cfg["pred_hidden"]),int(cfg["horizon"]))
            else: net=ArcJEPA2Net(int(cfg["width"]),int(cfg["pred_hidden"]),int(cfg["horizon"]),float(rec.get("ema_tau",0.99)))
            net.load_state_dict(torch.load(arch/rel,map_location="cpu")); net.eval()
            with torch.no_grad():
                oa,sa=net.forward_raw(torch.tensor(xa_te,dtype=torch.float32)); ob,sb=net.forward_raw(torch.tensor(xb_te,dtype=torch.float32))
                oa=oa.numpy().astype(np.float64); ob=ob.numpy().astype(np.float64); hA=sa[-1].numpy().astype(np.float64); hB=sb[-1].numpy().astype(np.float64)
            va=np.mean((oa-ya_te)**2,axis=0)*invvar; vb=np.mean((ob-yb_te)**2,axis=0)*invvar; test_vec=np.concatenate([va,vb]); test_mean=float(np.mean(test_vec)); test_pass=bool(np.all(test_vec<=float(cfg["gate"])))
            swap_err=float(np.mean(np.mean((ob-oa[:,[1,0,2]])**2,axis=0)*invvar)); rA=oa[:,0]*oa[:,1]-oa[:,2]**2; rB=ob[:,0]*ob[:,1]-ob[:,2]**2; alg_err=float(np.mean((rA*rA+rB*rB)/2.0)/denom); ckv=cka(hA,hB)
            recs.append({"run_id":rid,"study":study,"arm":rec["arm"],"seed":int(rec["seed"]),"task_test_mean":test_mean,"task_test_pass":test_pass,"latent_cka":ckv,"swap_equivariance_error":swap_err,"algebraic_identity_error":alg_err,"record_final_test_mean":float(rec["final_test_mean"]),"record_latent_cka":float(rec.get("latent_cka",float("nan"))),"checkpoint":f"../{study}/checkpoints/{rid}.pt"})
            rows.append(recs[-1])
        per_study[study]={"arms":{}}
        for arm in sorted(set(r["arm"] for r in recs)):
            rs=[r for r in recs if r["arm"]==arm]; per_study[study]["arms"][arm]={"n":len(rs),"median_task_test_mean":float(statistics.median([r["task_test_mean"] for r in rs])),"task_test_pass_count":int(sum(r["task_test_pass"] for r in rs)),"median_latent_cka":float(statistics.median([r["latent_cka"] for r in rs])),"median_swap_equivariance_error":float(statistics.median([r["swap_equivariance_error"] for r in rs])),"median_algebraic_identity_error":float(statistics.median([r["algebraic_identity_error"] for r in rs])),"median_cpu_seconds":None}
        per_study[study]["per_seed"]=recs
    v2=per_study["h10_arc_jepa_v2"]["arms"]; s2=v2["SUPERVISED"]; j2=v2["JEPA_EMA"]
    state_improved=bool(j2["median_latent_cka"]>s2["median_latent_cka"]); rule_improved=bool(j2["median_swap_equivariance_error"]<s2["median_swap_equivariance_error"] and j2["median_algebraic_identity_error"]<s2["median_algebraic_identity_error"])
    verdict="R11_STATE_RULE_DISSOCIATION_SUPPORTED" if (state_improved and not rule_improved) else "R11_STATE_RULE_DISSOCIATION_NOT_SUPPORTED"
    with (OUT/"models.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader()
        for r in rows:
            rr={k:(f"{v:.17g}" if isinstance(v,float) else v) for k,v in r.items()}; wr.writerow(rr)
    result={"study":"ARC-AOS","version":VERSION,"kind":"zero_new_learning_rule_agreement_analysis","generated_utc":datetime.now(timezone.utc).isoformat(),"new_learning_attempts":0,"prior_learning_attempts":1625,"global_learning_run_cap":2000,"source_studies":cfg["source_studies"],"counts":{"models":len(rows),"by_study":{s:len(per_study[s]["per_seed"]) for s in cfg["source_studies"]}},"per_study":per_study,"primary_comparison":{"study":"h10_arc_jepa_v2","arms":["SUPERVISED","JEPA_EMA"],"state_alignment_improved":state_improved,"rule_agreement_improved":rule_improved,"criteria":{"median_cka_jepa_gt_supervised":state_improved,"median_swap_error_jepa_lt_supervised":bool(j2["median_swap_equivariance_error"]<s2["median_swap_equivariance_error"]),"median_alg_error_jepa_lt_supervised":bool(j2["median_algebraic_identity_error"]<s2["median_algebraic_identity_error"])}},"verdict":verdict,"limits":"Zero-learning reanalysis of 15 frozen tiny fixed-phi quadratic two-view H10 checkpoints (3 seeds each), output-level swap-equivariance and algebraic-identity proxies only; no new learning, natural language, KV cache, circuit sharing, theorem or broad H10/R11/final-target claim."}
    (OUT/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"verdict":verdict,"primary_comparison":result["primary_comparison"],"per_study_arms":{s:per_study[s]["arms"] for s in cfg["source_studies"]}},indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

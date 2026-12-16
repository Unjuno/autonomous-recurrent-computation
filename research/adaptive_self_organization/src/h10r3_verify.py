"""Independent verifier for h10_rule_consistency_v3."""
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
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
OUT=ROOT/"experiments"/"h10_rule_consistency_v3"; CFG=ROOT/"configs"/"h10_rule_consistency_v3.json"; MAN=OUT/"h10r3_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_rule_consistency_v3"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def targets_np(raw):
    u,v=raw[:,0],raw[:,1]; return np.column_stack([0.5*u*u,0.5*v*v,0.5*u*v])
def cka(a,b):
    a=a-a.mean(0,keepdims=True); b=b-b.mean(0,keepdims=True)
    return float(np.linalg.norm(a.T@b,"fro")**2/max((np.linalg.norm(a.T@a,"fro")**2*np.linalg.norm(b.T@b,"fro")**2)**0.5,1e-300))
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=19,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); xa_tr=data["raw_train"]; xa_te=data["raw_test"]; xb_tr=xa_tr[:,[1,0]]; xb_te=xa_te[:,[1,0]]; ya_tr,yb_tr=targets_np(xa_tr),targets_np(xb_tr); ya_te,yb_te=targets_np(xa_te),targets_np(xb_te); invvar=1.0/np.vstack([ya_tr,yb_tr]).var(axis=0,ddof=0); denom=float(np.var(np.concatenate([ya_tr[:,0]*ya_tr[:,1],yb_tr[:,0]*yb_tr[:,1]]),ddof=0)); width=int(cfg["width"]); horizon=int(cfg["horizon"]); pred_h=int(cfg["pred_hidden"]); gate=float(cfg["gate"])
    expected={f"H10R3_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}; seen={r["run_id"] for r in runs}; recs={}; gb=[] if seen==expected and len(runs)==9 else [["grid",len(runs)]]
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
        torch.manual_seed(0); net=ArcJEPA2Net(width,pred_h,horizon,float(cfg["ema_tau"])); net.load_state_dict(torch.load(ck,map_location="cpu")); net.eval()
        def metric(raw_np,tgt):
            with torch.no_grad(): out,_=net.forward_raw(torch.tensor(raw_np,dtype=torch.float32)); return np.mean((out.numpy().astype(np.float64)-tgt)**2,axis=0)*invvar
        fv=np.concatenate([metric(data["raw_validation"],targets_np(data["raw_validation"])),metric(data["raw_validation"][:,[1,0]],targets_np(data["raw_validation"][:,[1,0]]))]); ft=np.concatenate([metric(xa_te,ya_te),metric(xb_te,yb_te)])
        diffs=[float(np.max(np.abs(fv-np.array(rec["final_val_nmse"])))),float(np.max(np.abs(ft-np.array(rec["final_test_nmse"]))))]
        with torch.no_grad():
            oa,sa=net.forward_raw(torch.tensor(xa_te,dtype=torch.float32)); ob,sb=net.forward_raw(torch.tensor(xb_te,dtype=torch.float32)); oa=oa.numpy().astype(np.float64); ob=ob.numpy().astype(np.float64); hA=sa[-1].numpy().astype(np.float64); hB=sb[-1].numpy().astype(np.float64); jpm=0.0
            for ha,hb in zip(sa,sb): jpm+=0.5*float(((net.pred(ha)-hb)**2).mean())+0.5*float(((net.pred(hb)-ha)**2).mean())
            jpm/=len(sa)
        swap_err=float(np.mean(np.mean((ob-oa[:,[1,0,2]])**2,axis=0)*invvar)); rA=oa[:,0]*oa[:,1]-oa[:,2]**2; rB=ob[:,0]*ob[:,1]-ob[:,2]**2; alg_err=float(np.mean((rA*rA+rB*rB)/2.0)/denom); ckv=cka(hA,hB)
        diffs.extend([abs(ckv-float(rec["latent_cka"])),abs(swap_err-float(rec["swap_equivariance_error"])),abs(alg_err-float(rec["algebraic_identity_error"])),abs(jpm-float(rec["jepa_prediction_mse"]))]); maxd=max(maxd,max(diffs))
        if max(diffs)>1e-6 or bool(np.all(fv<=gate))!=bool(rec["final_val_pass"]) or bool(np.all(ft<=gate))!=bool(rec["final_test_pass"]): qb.append([rid,diffs])
        if int(rec["params_W"])!=int(net.W.numel()) or int(rec["params_pred"])!=int(sum(p.numel() for p in net.pred.parameters())): qb.append([rid,"params"])
    check("checkpoint_quality_rule_and_cka_replay",len(qb)==0 and maxd<=1e-6,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summ={}
    for arm in cfg["arms"]:
        rs=[recs[r["run_id"]] for r in runs if r["arm"]==arm]; summ[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_latent_cka":float(statistics.median([r["latent_cka"] for r in rs])),"median_swap_equivariance_error":float(statistics.median([r["swap_equivariance_error"] for r in rs])),"median_algebraic_identity_error":float(statistics.median([r["algebraic_identity_error"] for r in rs])),"median_jepa_prediction_mse":float(statistics.median([r["jepa_prediction_mse"] for r in rs])),"params_W":int(rs[0]["params_W"]),"params_pred":int(rs[0]["params_pred"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    s,r3,j=summ["SUPERVISED"],summ["RULE_EQUIV"],summ["JEPA_EMA"]; quality=bool(r3["final_test_pass_count"]>=s["final_test_pass_count"] and r3["median_final_test_mean"]<=s["median_final_test_mean"]); rule=bool(r3["median_swap_equivariance_error"]<s["median_swap_equivariance_error"] and r3["median_algebraic_identity_error"]<s["median_algebraic_identity_error"]); primary="H10_RULE_CONSISTENCY_SUPPORTED" if (quality and rule) else "H10_RULE_CONSISTENCY_NOT_SUPPORTED"; verdicts={"quality_preserved":"H10_RULE_QUALITY_PRESERVED" if quality else "H10_RULE_QUALITY_NOT_PRESERVED","rule_agreement_improved":"H10_RULE_AGREEMENT_IMPROVED" if rule else "H10_RULE_AGREEMENT_NOT_IMPROVED","primary":primary}
    vb=[]
    if ana["arms"]!=summ or ana["criteria"]!={"quality_preserved":quality,"rule_agreement_improved":rule} or ana["verdicts"]!=verdicts: vb.append("analysis")
    if ana["new_learning_attempts"]!=9 or ana["prior_learning_attempts"]!=1760 or ana["cumulative_learning_attempts"]!=1769 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdicts={verdicts} criteria={ana['criteria']} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h10_rule_consistency_v3","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdicts":verdicts,"new_learning_attempts":9}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

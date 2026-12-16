"""Independent verifier for h10_arc_jepa_v1."""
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
OUT=ROOT/"experiments"/"h10_arc_jepa_v1"; CFG=ROOT/"configs"/"h10_arc_jepa_v1.json"; MAN=OUT/"h10_arc_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_arc_jepa_v1"))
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
    return float(np.linalg.norm(a.T@b,'fro')**2/max((np.linalg.norm(a.T@a,'fro')**2*np.linalg.norm(b.T@b,'fro')**2)**0.5,1e-300))
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=13,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); xa=data["raw_test"]; xb=xa[:,[1,0]]; ya=targets_np(xa); yb=targets_np(xb); ytr=np.vstack([targets_np(data["raw_train"]),targets_np(data["raw_train"][:,[1,0]])]); inv=1.0/ytr.var(axis=0,ddof=0)
    expected={f"H10ARC_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}; seen={r["run_id"] for r in runs}; recs={}; gb=[] if seen==expected and len(runs)==6 else [["grid",len(runs)]]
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
        torch.manual_seed(0); net=ArcJepaNet(int(cfg["width"]),16,int(cfg["horizon"])); net.load_state_dict(torch.load(ck,map_location="cpu")); net.eval()
        with torch.no_grad():
            oa,sa=net.forward_raw(torch.tensor(xa,dtype=torch.float32)); ob,sb=net.forward_raw(torch.tensor(xb,dtype=torch.float32))
            oa=oa.numpy().astype(np.float64); ob=ob.numpy().astype(np.float64)
            nm=list(np.mean((oa-ya)**2,axis=0)*inv)+list(np.mean((ob-yb)**2,axis=0)*inv)
            ck_v=cka(sa[-1].numpy().astype(np.float64),sb[-1].numpy().astype(np.float64))
            aux=0.0
            for ha,hb in zip(sa,sb): aux+=0.5*float(((net.pred(ha)-hb)**2).mean())+0.5*float(((net.pred(hb)-ha)**2).mean())
            aux/=len(sa); ck_v2=float(np.mean([0.0]))
        diffs=[float(np.max(np.abs(np.array(nm)-np.array(rec["final_test_nmse"])))),abs(ck_v-float(rec["latent_cka"])),abs(aux-float(rec["jepa_prediction_mse"]))]; maxd=max(maxd,max(diffs))
        if max(diffs)>1e-8 or bool(np.all(np.array(nm)<=float(cfg["gate"])))!=bool(rec["final_test_pass"]): qb.append([rid,diffs])
        if int(rec["params_W"])!=196: qb.append([rid,"paramsW"])
    check("checkpoint_quality_alignment_replay",len(qb)==0 and maxd<=1e-8,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summ={}
    for arm in cfg["arms"]:
        rs=[recs[r["run_id"]] for r in runs if r["arm"]==arm]
        summ[arm]={"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_latent_cka":float(statistics.median([r["latent_cka"] for r in rs])),"median_jepa_prediction_mse":float(statistics.median([r["jepa_prediction_mse"] for r in rs]))}
    j,s=summ["JEPA_AUX"],summ["SUPERVISED"]; verdict="H10_ARC_JEPA_SUPPORTED" if (j["final_test_pass_count"]>=s["final_test_pass_count"] and j["median_final_test_mean"]<=s["median_final_test_mean"]) else "H10_ARC_JEPA_NOT_SUPPORTED"
    vb=[]
    if ana["verdict"]!=verdict: vb.append("verdict")
    for arm in cfg["arms"]:
        if ana["arms"][arm]["final_test_pass_count"]!=summ[arm]["final_test_pass_count"] or abs(ana["arms"][arm]["median_final_test_mean"]-summ[arm]["median_final_test_mean"])>1e-12: vb.append(arm)
    if ana["new_learning_attempts"]!=6 or ana["prior_learning_attempts"]!=1373 or ana["cumulative_learning_attempts"]!=1379: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdict={verdict} arms={summ} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h10_arc_jepa_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdict":verdict,"new_learning_attempts":6}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

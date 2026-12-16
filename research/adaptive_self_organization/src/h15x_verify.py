"""Independent verifier for h15_extra_arch_v1."""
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
from src.h15_extra_models import SelectiveSSMBaseline, GatedDecayRNNBaseline  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
OUT=ROOT/"experiments"/"h15_extra_arch_v1"; CFG=ROOT/"configs"/"h15_extra_arch_v1.json"; MAN=OUT/"h15x_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_extra_arch_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed(raw,w):
    x=np.zeros((len(raw),w),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
def nmse(pred,target,inv,active):
    cols=list(range(pred.shape[1])) if pred.shape[1]==len(active) else list(active); r=pred[:,cols]-target; return np.mean(r*r,axis=0)*inv
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=25,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); y={s:data[f"target_{s}"] for s in ("train","validation","test")}; raw={s:data[f"raw_{s}"] for s in ("train","validation","test")}; inv=1.0/y["train"].var(axis=0,ddof=0); specs={m["name"]:m for m in cfg["models"]}; horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); gate=float(cfg["gate"])
    expected={f"H15X_{m['name']}_s{s}" for m in cfg["models"] for s in cfg["model_seeds"]}; seen={r["run_id"] for r in runs}; recs={}; gb=[] if seen==expected and len(runs)==12 else [["grid",len(runs)]]
    for row in runs:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec
        if rec.get("status")!="ok": gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"mismatch"])
    check("run_grid_and_records",len(gb)==0,f"runs={len(runs)} bad={gb[:5]}")
    qb=[]; maxd=0.0
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]; spec=specs[rec["model"]]
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        if spec["kind"]=="ARC":
            wdt=int(spec["width"]); d=np.load(ck,allow_pickle=False); w,c=np.asarray(d["w"]),np.asarray(d["c"]); pv=kernel_forward(embed(raw["validation"],wdt),w,c,horizon,"A2"); pt=kernel_forward(embed(raw["test"],wdt),w,c,horizon,"A2"); params=int(w.size+c.size); mac=int(horizon*wdt*wdt)
        else:
            hid=int(spec["hidden"]); torch.manual_seed(0); net=SelectiveSSMBaseline(hid,horizon) if spec["kind"]=="SSM" else GatedDecayRNNBaseline(hid,horizon); net.load_state_dict(torch.load(ck,map_location="cpu")); net.eval()
            with torch.no_grad():
                pv=net(torch.tensor(raw["validation"],dtype=torch.float32)).numpy().astype(np.float64); pt=net(torch.tensor(raw["test"],dtype=torch.float32)).numpy().astype(np.float64)
            params=int(sum(p.numel() for p in net.parameters())); mac=int(horizon*7*hid+3*hid)
        vv=nmse(pv,y["validation"],inv,active); vt=nmse(pt,y["test"],inv,active); diffs=[float(np.max(np.abs(vv-np.array(rec["final_val_nmse"])))),float(np.max(np.abs(vt-np.array(rec["final_test_nmse"]))))]; maxd=max(maxd,max(diffs))
        if max(diffs)>1e-6 or bool(np.all(vv<=gate))!=bool(rec["final_val_pass"]) or bool(np.all(vt<=gate))!=bool(rec["final_test_pass"]): qb.append([rid,diffs])
        if int(rec["params"])!=params or int(rec["analytic_mac_per_example"])!=mac: qb.append([rid,"params_or_mac"])
    check("checkpoint_quality_replay",len(qb)==0 and maxd<=1e-6,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summ={}
    for name in specs:
        rs=[recs[r["run_id"]] for r in runs if r["model"]==name]
        summ[name]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"params":int(rs[0]["params"]),"analytic_mac_per_example":int(rs[0]["analytic_mac_per_example"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    def cmp(tag,bname):
        a,b=summ["ARC_N14"],summ[bname]; q=bool(a["final_test_pass_count"]>=b["final_test_pass_count"] and a["median_final_test_mean"]<=b["median_final_test_mean"]); pm=bool(q and a["params"]<=b["params"] and a["analytic_mac_per_example"]<=b["analytic_mac_per_example"])
        return (f"H15_{tag}_ARC_QUALITY_SUPPORTED" if q else f"H15_{tag}_ARC_QUALITY_NOT_SUPPORTED", f"H15_{tag}_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED" if pm else f"H15_{tag}_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", bool(q), bool(pm))
    qs,ps,ss_q,ss_pm=cmp("SSM","SELECTIVE_SSM_D16"); qw,pw,rw_q,rw_pm=cmp("RWKV","RWKV_STYLE_D16")
    oq="H15_EXTRA_ARCH_ARC_QUALITY_SUPPORTED" if (ss_q and rw_q) else "H15_EXTRA_ARCH_ARC_QUALITY_NOT_SUPPORTED"; op="H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_SUPPORTED" if (ss_pm and rw_pm) else "H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
    verdicts={"ssm_quality":qs,"ssm_param_mac_efficiency":ps,"rwkv_quality":qw,"rwkv_param_mac_efficiency":pw,"overall_quality":oq,"overall_param_mac_efficiency":op}; vb=[]
    if ana["verdicts"]!=verdicts: vb.append("verdicts")
    for name in specs:
        pub=ana["models"][name]
        if int(pub["final_test_pass_count"])!=summ[name]["final_test_pass_count"] or abs(pub["median_final_test_mean"]-summ[name]["median_final_test_mean"])>1e-12 or int(pub["params"])!=summ[name]["params"] or int(pub["analytic_mac_per_example"])!=summ[name]["analytic_mac_per_example"]: vb.append(name)
    if ana["new_learning_attempts"]!=12 or ana["prior_learning_attempts"]!=1478 or ana["cumulative_learning_attempts"]!=1490 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h15_extra_arch_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"verdicts":verdicts,"new_learning_attempts":12}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

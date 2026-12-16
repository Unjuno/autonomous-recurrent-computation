"""Independent verifier for h11_language_v1."""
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
from src.h11_language_model import LangTokenRNN  # noqa: E402
OUT=ROOT/"experiments"/"h11_language_v1"; CFG=ROOT/"configs"/"h11_language_v1.json"; MAN=OUT/"h11lang_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_language_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def task_verdict(name, by_width, cfg):
    widths=[int(w) for w in cfg["widths"]]; thresholds=next(t["thresholds"] for t in cfg["tasks"] if t["name"]==name)
    supported=False; learned_any=False
    for w in widths:
        s=by_width[str(w)]; learned=bool(s["val_pass_count"]==len(cfg["model_seeds"])); s["learned"]=learned
        ok=learned and all(s["median_test_accuracy"][str(L)]>=float(thresholds[str(L)]) for L in thresholds)
        s["length_generalization_supported"]=bool(ok); learned_any=learned_any or learned; supported=supported or ok
    if supported: return f"H11_LANG_{name}_SUPPORTED"
    if learned_any: return f"H11_LANG_{name}_NOT_SUPPORTED"
    return f"H11_LANG_{name}_NOT_LEARNED"
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=25,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); widths=[int(w) for w in cfg["widths"]]; specs={(t["name"],w):t for t in cfg["tasks"] for w in widths}
    expected={f"H11LANG_{t['name']}_{w}_s{s}" for t in cfg["tasks"] for w in widths for s in cfg["model_seeds"]}; seen={r["run_id"] for r in runs}; recs={}; gb=[] if seen==expected and len(runs)==12 else [["grid",len(runs)]]
    for row in runs:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec
        if rec.get("status")!="ok": gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"mismatch"])
    check("run_grid_and_records",len(gb)==0,f"runs={len(runs)} bad={gb[:5]}")
    qb=[]; maxd=0.0; gate=float(cfg["gate"])
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]; task=specs[(rec["task"],int(rec["width"]))]
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        net=LangTokenRNN(int(rec["width"]),int(task["vocab"]),int(task["n_classes"])); net.load_state_dict(torch.load(ck,map_location="cpu")); net.eval()
        def ev(x,t,c):
            with torch.no_grad(): logits=net(torch.tensor(x,dtype=torch.long)).numpy().astype(np.float64)
            return float(np.mean(logits.argmax(1)==c)), float(np.mean((logits-t)**2))
        name=task["name"]; va,vm=ev(np.asarray(data[f"{name}_val_tokens"],dtype=np.int64),np.asarray(data[f"{name}_val_target"],dtype=np.float64),np.asarray(data[f"{name}_val_class"],dtype=np.int64))
        diffs=[abs(va-float(rec["final_val_acc"])),abs(vm-float(rec["final_val_mse"]))]; maxd=max(maxd,max(diffs))
        if max(diffs)>1e-6 or bool(va>=gate)!=bool(rec["final_val_pass"]): qb.append([rid,"val",diffs])
        for L in task["test_lengths"]:
            acc,mse=ev(np.asarray(data[f"{name}_test_tokens_{L}"],dtype=np.int64),np.asarray(data[f"{name}_test_target_{L}"],dtype=np.float64),np.asarray(data[f"{name}_test_class_{L}"],dtype=np.int64)); d=max(abs(acc-rec["final_test"][str(L)]["acc"]),abs(mse-rec["final_test"][str(L)]["mse"])); maxd=max(maxd,d)
            if d>1e-6: qb.append([rid,L,d])
        if int(rec["params"])!=int(net.W.numel()+net.E.numel()): qb.append([rid,"params"])
    check("checkpoint_quality_replay_all_tasks_lengths",len(qb)==0 and maxd<=1e-6,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary={}; verdicts={}
    for task in cfg["tasks"]:
        name=task["name"]; by_width={}
        for width in widths:
            rs=[recs[r["run_id"]] for r in runs if r["task"]==name and int(r["width"])==width]
            med={str(L):float(statistics.median([r["final_test"][str(L)]["acc"] for r in rs])) for L in task["test_lengths"]}
            by_width[str(width)]={"n":len(rs),"val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"median_final_val_acc":float(statistics.median([r["final_val_acc"] for r in rs])),"median_test_accuracy":med,"params":int(rs[0]["params"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
        verdicts[f"{name}_task_verdict"]=task_verdict(name,by_width,cfg); summary[name]=by_width
    if all(verdicts[f"{t['name']}_task_verdict"]==f"H11_LANG_{t['name']}_SUPPORTED" for t in cfg["tasks"]): overall="H11_LANGUAGE_PROTOTYPE_SUPPORTED"
    elif any(verdicts[f"{t['name']}_task_verdict"]==f"H11_LANG_{t['name']}_SUPPORTED" for t in cfg["tasks"]): overall="H11_LANGUAGE_PROTOTYPE_PARTIAL"
    else: overall="H11_LANGUAGE_PROTOTYPE_NOT_SUPPORTED"
    vb=[]
    if ana["overall_verdict"]!=overall or ana["verdicts"]!=verdicts: vb.append("verdicts")
    if ana["summary"]!=summary: vb.append("summary")
    if ana["new_learning_attempts"]!=12 or ana["prior_learning_attempts"]!=1433 or ana["cumulative_learning_attempts"]!=1445 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"overall={overall} verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h11_language_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"overall_verdict":overall,"verdicts":verdicts,"new_learning_attempts":12}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

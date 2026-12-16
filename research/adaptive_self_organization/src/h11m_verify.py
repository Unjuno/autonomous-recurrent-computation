"""Independent verifier for h11_markov_v1."""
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
from src.h11_markov_model import MarkovTokenRNN  # noqa: E402
OUT=ROOT/"experiments"/"h11_markov_v1"; CFG=ROOT/"configs"/"h11_markov_v1.json"; MAN=OUT/"h11m_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_markov_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def metrics_from_tokens(net,tokens_np):
    with torch.no_grad(): logits=net(torch.tensor(tokens_np,dtype=torch.long)).numpy().astype(np.float64)
    pred=logits[:,1:-1,:]; target=tokens_np[:,2:]; acc=float(np.mean(pred.argmax(axis=2)==target)); oh=np.eye(4,dtype=np.float64)[target]; mse=float(np.mean((pred-oh)**2)); return acc,mse
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=13,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); val=data["val_tokens"]; widths=[int(w) for w in cfg["widths"]]; gate=float(cfg["gate"])
    expected={f"H11M_{w}_s{s}" for w in widths for s in cfg["model_seeds"]}; seen={r["run_id"] for r in runs}; recs={}; gb=[] if seen==expected and len(runs)==6 else [["grid",len(runs)]]
    for row in runs:
        rid=row["run_id"]; rp=ARCH/"records"/f"{rid}.json"
        if not rp.is_file(): gb.append([rid,"missing_record"]); continue
        rec=json.loads(rp.read_text(encoding="utf-8")); recs[rid]=rec
        if rec.get("status")!="ok": gb.append([rid,"status"])
        if rec.get("checkpoint")!=row["checkpoint"] or rec.get("checkpoint_sha256")!=row["checkpoint_sha256"]: gb.append([rid,"mismatch"])
    check("run_grid_and_records",len(gb)==0,f"runs={len(runs)} bad={gb[:5]}")
    qb=[]; maxd=0.0
    for rid,rec in recs.items():
        ck=ARCH/rec["checkpoint"]; width=int(rec["width"])
        if not ck.is_file() or raw_hash(ck)!=rec["checkpoint_sha256"]: qb.append([rid,"hash"]); continue
        torch.manual_seed(0); net=MarkovTokenRNN(width,int(cfg["vocab"])); net.load_state_dict(torch.load(ck,map_location="cpu")); net.eval()
        va,vm=metrics_from_tokens(net,val); diffs=[abs(va-rec["final_val_acc"]),abs(vm-rec["final_val_mse"])]
        if bool(va>=gate)!=bool(rec["final_val_pass"]) or max(diffs)>1e-6: qb.append([rid,"val",diffs])
        for L in cfg["test_lengths"]:
            acc,mse=metrics_from_tokens(net,data[f"test_tokens_{L}"]); diffs=[abs(acc-rec["final_test"][str(L)]["acc"]),abs(mse-rec["final_test"][str(L)]["mse"])]; maxd=max(maxd,max(diffs))
            if max(diffs)>1e-6: qb.append([rid,L,diffs])
        if int(rec["params"])!=int(net.W.numel()+net.E.numel()): qb.append([rid,"params"])
    check("checkpoint_quality_replay_all_lengths",len(qb)==0 and maxd<=1e-6,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary={}; width_verdicts={}
    for w in widths:
        rs=[recs[r["run_id"]] for r in runs if int(r["width"])==w]; learned=bool(all(r["final_val_acc"]>=gate for r in rs)); med={str(L):float(statistics.median([r["final_test"][str(L)]["acc"] for r in rs])) for L in cfg["test_lengths"]}
        meets=bool(learned and all(med[k]>=float(v) for k,v in cfg["thresholds"].items()))
        summary[str(w)]={"n":len(rs),"val_pass_count":int(sum(r["final_val_acc"]>=gate for r in rs)),"median_final_val_acc":float(statistics.median([r["final_val_acc"] for r in rs])),"median_test_accuracy":med,"params":int(rs[0]["params"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs])),"learned":learned,"length_generalization_supported":meets}
        width_verdicts[str(w)]="SUPPORTED" if meets else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
    if any(v=="SUPPORTED" for v in width_verdicts.values()): overall="H11_MARKOV_LENGTH_GENERALIZATION_SUPPORTED"
    elif any(v in ("SUPPORTED","NOT_SUPPORTED") for v in width_verdicts.values()): overall="H11_MARKOV_LENGTH_GENERALIZATION_NOT_SUPPORTED"
    else: overall="H11_MARKOV_NOT_LEARNED"
    vb=[]
    if ana["overall_verdict"]!=overall or ana["width_verdicts"]!=width_verdicts: vb.append("verdicts")
    if ana["summary"]!=summary: vb.append("summary")
    if ana["new_learning_attempts"]!=6 or ana["prior_learning_attempts"]!=1499 or ana["cumulative_learning_attempts"]!=1505 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed",len(vb)==0,f"overall={overall} width_verdicts={width_verdicts} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h11_markov_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"overall_verdict":overall,"width_verdicts":width_verdicts,"new_learning_attempts":6}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

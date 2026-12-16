"""Independent verifier for h11_kv_comparison_v1."""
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
from src.h11_kv_transformer_model import CausalTransformerLM  # noqa: E402
OUT=ROOT/"experiments"/"h11_kv_comparison_v1"; CFG=ROOT/"configs"/"h11_kv_comparison_v1.json"; MAN=OUT/"h11kv_manifest.json"; ARCH=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_kv_comparison_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def metrics_from_tokens(model,tokens_np):
    with torch.no_grad(): logits=model(torch.tensor(tokens_np,dtype=torch.long)).numpy().astype(np.float64)
    pred=logits[:,1:-1,:]; target=tokens_np[:,2:]; acc=float(np.mean(pred.argmax(axis=2)==target)); oh=np.eye(4,dtype=np.float64)[target]; mse=float(np.mean((pred-oh)**2)); return acc,mse
def main():
    cfg=json.loads(CFG.read_text(encoding="utf-8")); man=json.loads(MAN.read_text(encoding="utf-8")); ana=json.loads((OUT/"analysis.json").read_text(encoding="utf-8")); runs=list(csv.DictReader((OUT/"runs.csv").open(encoding="utf-8",newline=""))); checks=[]
    def check(n,ok,d): checks.append({"name":n,"pass":bool(ok),"detail":d})
    bad=[r for r,i in man["text_files"].items() if not (REPO/r).is_file() or text_hash(REPO/r)!=i["sha256"]]
    ds=ARCH/man["dataset"]["path"]; ds_ok=ds.is_file() and raw_hash(ds)==man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes",len(bad)==0 and ds_ok,f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch=list(csv.DictReader((OUT/"archive_manifest.csv").open(encoding="utf-8",newline="")))
    ab=[r["relative_path"] for r in arch if not (ARCH/r["relative_path"]).is_file() or str((ARCH/r["relative_path"]).stat().st_size)!=r["bytes"] or raw_hash(ARCH/r["relative_path"])!=r["sha256"]]
    check("archive_manifest_full_hash",len(ab)==0 and len(arch)>=19,f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data=dict(np.load(ds,allow_pickle=False)); val=data["val_tokens"]; specs={m["name"]:m for m in cfg["models"]}; gate=float(cfg["gate"])
    expected={f"H11KV_{m['name']}_s{s}" for m in cfg["models"] for s in cfg["model_seeds"]}; seen={r["run_id"] for r in runs}; recs={}; gb=[] if seen==expected and len(runs)==9 else [["grid",len(runs)]]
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
        if spec["arch"]=="ARC": model=MarkovTokenRNN(int(spec["width"]),int(cfg["vocab"]))
        else: model=CausalTransformerLM(int(cfg["vocab"]),int(spec["d_model"]),int(spec["nhead"]),int(spec["ff"]),int(spec["nlayers"]),int(spec["max_rel"]))
        model.load_state_dict(torch.load(ck,map_location="cpu")); model.eval()
        va,vm=metrics_from_tokens(model,val); diffs=[abs(va-rec["final_val_acc"]),abs(vm-rec["final_val_mse"])]
        if bool(va>=gate)!=bool(rec["final_val_pass"]) or max(diffs)>1e-6: qb.append([rid,"val",diffs])
        for L in cfg["test_lengths"]:
            acc,mse=metrics_from_tokens(model,data[f"test_tokens_{L}"]); dd=[abs(acc-rec["final_test"][str(L)]["acc"]),abs(mse-rec["final_test"][str(L)]["mse"])]; maxd=max(maxd,max(dd))
            if max(dd)>1e-6: qb.append([rid,L,dd])
        if int(rec["params"])!=int(sum(p.numel() for p in model.parameters())): qb.append([rid,"params"])
        if spec["arch"]=="TF":
            if rec["memory"]["state_bytes"] is not None: qb.append([rid,"tf_state_bytes_not_none"])
            for L in cfg["test_lengths"]:
                one=torch.tensor(data[f"test_tokens_{L}"][:1],dtype=torch.long)
                with torch.no_grad(): full=model(one); cached,bytes_total=model.forward_cached_logits_and_bytes(one)
                if int(bytes_total)!=int(rec["memory"]["kv_cache_bytes_by_length"][str(L)]): qb.append([rid,"cachebytes",L])
                dmax=float(torch.max(torch.abs(full-cached)).item()); maxd=max(maxd,dmax)
                if dmax>1e-5: qb.append([rid,"cached_logits",L,dmax])
        else:
            if int(rec["memory"]["state_bytes"])!=int(spec["width"]*4): qb.append([rid,"statebytes"])
    check("checkpoint_quality_and_kv_cache_replay",len(qb)==0 and maxd<=1e-5,f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary={}; model_verdicts={}
    for spec in cfg["models"]:
        name=spec["name"]; rs=[recs[r["run_id"]] for r in runs if r["model"]==name]; learned=bool(all(r["final_val_acc"]>=gate for r in rs)); med={str(L):float(statistics.median([r["final_test"][str(L)]["acc"] for r in rs])) for L in cfg["test_lengths"]}; meets=bool(learned and all(med[k]>=float(v) for k,v in cfg["thresholds"].items()))
        summary[name]={"n":len(rs),"val_pass_count":int(sum(r["final_val_acc"]>=gate for r in rs)),"median_final_val_acc":float(statistics.median([r["final_val_acc"] for r in rs])),"median_test_accuracy":med,"params":int(rs[0]["params"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs])),"learned":learned,"length_generalization_supported":meets,"memory_example":rs[0]["memory"]}
        model_verdicts[name]="SUPPORTED" if meets else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
    arc_supported=any(model_verdicts[n]=="SUPPORTED" for n in ("ARC_W14","ARC_W28")); tf_supported=model_verdicts["TRANSFORMER_LM_D16"]=="SUPPORTED"; overall="H11_MARKOV_KV_COMPARISON_SUPPORTED" if (arc_supported and tf_supported) else "H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED"
    comparison={"arc_any_width_supported":bool(arc_supported),"transformer_supported":bool(tf_supported),"arc_state_bytes_by_width":{"ARC_W14":summary["ARC_W14"]["memory_example"]["state_bytes"],"ARC_W28":summary["ARC_W28"]["memory_example"]["state_bytes"]},"transformer_kv_cache_bytes_by_length":summary["TRANSFORMER_LM_D16"]["memory_example"]["kv_cache_bytes_by_length"],"transformer_kv_cache_L128_over_L8":summary["TRANSFORMER_LM_D16"]["memory_example"]["kv_cache_L128_over_L8"]}
    vb=[]
    if ana["overall_verdict"]!=overall or ana["model_verdicts"]!=model_verdicts: vb.append("verdicts")
    if ana["summary"]!=summary: vb.append("summary")
    if ana["memory_comparison"]!=comparison: vb.append("memory")
    if ana["new_learning_attempts"]!=9 or ana["prior_learning_attempts"]!=1541 or ana["cumulative_learning_attempts"]!=1550 or ana["global_learning_run_cap"]!=2000: vb.append("ledger")
    check("analysis_verdicts_memory_and_ledger_recomputed",len(vb)==0,f"overall={overall} model_verdicts={model_verdicts} bad={vb[:5]}")
    check("all_published_checks_final",all(c["pass"] for c in checks),f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep={"study":"ARC-AOS","version":"h11_kv_comparison_v1","kind":"independent_verification","pass":all(c["pass"] for c in checks),"checks_passed":sum(c["pass"] for c in checks),"checks_total":len(checks),"checks":checks,"overall_verdict":overall,"model_verdicts":model_verdicts,"new_learning_attempts":9}
    (OUT/"verification.json").write_text(json.dumps(rep,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rep,indent=2)); return 0 if rep["pass"] else 1
if __name__=="__main__": raise SystemExit(main())

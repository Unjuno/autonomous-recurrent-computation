"""H11/R14/R15 tiny language prototype runner (12 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.h11_language_model import LangTokenRNN  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h11_language_v1"; CONFIG_PATH=ROOT/"configs"/"h11_language_v1.json"; MANIFEST_PATH=EXP_OUT/"h11lang_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_language_v1")); VERSION="h11_language_v1"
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
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/man["dataset"]["path"]
    if raw_hash(ds)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); upd,batch,lr0,gate,ev=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"]); clip=float(cfg["clip"]); widths=[int(w) for w in cfg["widths"]]
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]; total_runs=len(cfg["tasks"])*len(widths)*len(cfg["model_seeds"])
    for task in cfg["tasks"]:
        name=task["name"]; vocab=int(task["vocab"]); ncls=int(task["n_classes"]); xtr=torch.tensor(data[f"{name}_train_tokens"],dtype=torch.long); ytr=torch.tensor(data[f"{name}_train_target"],dtype=torch.float32)
        xva=np.asarray(data[f"{name}_val_tokens"],dtype=np.int64); yva=np.asarray(data[f"{name}_val_target"],dtype=np.float64); cva=np.asarray(data[f"{name}_val_class"],dtype=np.int64)
        for width in widths:
            for seed in cfg["model_seeds"]:
                seed=int(seed); rid=f"H11LANG_{name}_{width}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time(); torch.manual_seed(seed); net=LangTokenRNN(width,vocab,ncls); opt=torch.optim.Adam(net.parameters(),lr=lr0); rng=np.random.default_rng(seed+900000); hist=[]
                def eval_np(x,t,c):
                    with torch.no_grad(): logits=net(torch.tensor(x,dtype=torch.long)).numpy().astype(np.float64)
                    return float(np.mean(logits.argmax(1)==c)), float(np.mean((logits-t)**2))
                def mval():
                    return eval_np(xva,yva,cva)
                hist.append({"update":0,"val_acc":mval()[0],"val_mse":mval()[1]})
                for step in range(1,upd+1):
                    idx=rng.integers(0,len(xtr),batch); xb=xtr[torch.from_numpy(idx)]; yb=ytr[torch.from_numpy(idx)]
                    opt.zero_grad(); loss=((net(xb)-yb)**2).mean()
                    if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
                    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),clip); opt.step()
                    if step%ev==0:
                        va,vm=mval(); hist.append({"update":step,"val_acc":va,"val_mse":vm,"val_pass":bool(va>=gate)})
                va,vm=mval(); test={}
                for L in task["test_lengths"]:
                    acc,mse=eval_np(np.asarray(data[f"{name}_test_tokens_{L}"],dtype=np.int64),np.asarray(data[f"{name}_test_target_{L}"],dtype=np.float64),np.asarray(data[f"{name}_test_class_{L}"],dtype=np.int64))
                    test[str(L)]={"acc":acc,"mse":mse}
                ck=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(net.state_dict(),ck); cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
                rec={"run_id":rid,"version":VERSION,"task":name,"width":width,"vocab":vocab,"n_classes":ncls,"seed":seed,"status":"ok","updates":upd,"params":int(net.W.numel()+net.E.numel()),"final_val_acc":va,"final_val_mse":vm,"final_val_pass":bool(va>=gate),"final_test":test,"history":hist,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.pt","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
                (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
                print(f"[{len(records)}/{total_runs}] {rid} val_acc={va:.3f} test_acc="+",".join(f"{L}:{test[str(L)]['acc']:.3f}" for L in task["test_lengths"])+f" cpu={cpu:.2f}s",flush=True)
    fields=["run_id","task","width","seed","final_val_acc","final_val_mse","final_val_pass"]+[f"acc_{t['name']}_L{L}" for t in cfg["tasks"] for L in t["test_lengths"]]+["params","cpu_seconds","checkpoint","checkpoint_sha256"]
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records:
            row={k:r[k] for k in ["run_id","task","width","seed","final_val_acc","final_val_mse","final_val_pass","params","cpu_seconds","checkpoint","checkpoint_sha256"]}
            for t in cfg["tasks"]:
                for L in t["test_lengths"]: row[f"acc_{t['name']}_L{L}"]=r["final_test"][str(L)]["acc"] if r["task"]==t["name"] else ""
            w.writerow(row)
    summary={}; verdicts={}
    for task in cfg["tasks"]:
        name=task["name"]; by_width={}
        for width in widths:
            rs=[r for r in records if r["task"]==name and r["width"]==width]
            med={str(L):float(statistics.median([r["final_test"][str(L)]["acc"] for r in rs])) for L in task["test_lengths"]}
            by_width[str(width)]={"n":len(rs),"val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"median_final_val_acc":float(statistics.median([r["final_val_acc"] for r in rs])),"median_test_accuracy":med,"params":int(rs[0]["params"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
        verdicts[f"{name}_task_verdict"]=task_verdict(name,by_width,cfg); summary[name]=by_width
    if all(verdicts[f"{t['name']}_task_verdict"]==f"H11_LANG_{t['name']}_SUPPORTED" for t in cfg["tasks"]): overall="H11_LANGUAGE_PROTOTYPE_SUPPORTED"
    elif any(verdicts[f"{t['name']}_task_verdict"]==f"H11_LANG_{t['name']}_SUPPORTED" for t in cfg["tasks"]): overall="H11_LANGUAGE_PROTOTYPE_PARTIAL"
    else: overall="H11_LANGUAGE_PROTOTYPE_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_language_prototype","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":12,"prior_learning_attempts":1433,"cumulative_learning_attempts":1445,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"summary":summary,"verdicts":verdicts,"overall_verdict":overall,"limits":"Two tiny synthetic tasks (in-context associative recall, Dyck-1 classification), widths14/28, 3 fresh seeds each, one data seed, fixed readout pairs, CPU only; no natural language/semantics/KV-cache baseline/capacity bound/GPU/FLOP matching or broad H11/R14/R15/final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

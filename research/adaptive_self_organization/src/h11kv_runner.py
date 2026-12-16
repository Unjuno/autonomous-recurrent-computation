"""H11/R14/R15 ARC vs causal Transformer KV-cache comparison runner (9 fresh runs)."""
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
from src.h11_markov_model import MarkovTokenRNN  # noqa: E402
from src.h11_kv_transformer_model import CausalTransformerLM  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h11_kv_comparison_v1"; CONFIG_PATH=ROOT/"configs"/"h11_kv_comparison_v1.json"; MANIFEST_PATH=EXP_OUT/"h11kv_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_kv_comparison_v1")); VERSION="h11_kv_comparison_v1"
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
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/man["dataset"]["path"]
    if raw_hash(ds)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); train_tok=data["train_tokens"]; val_tok=data["val_tokens"]; vocab=int(cfg["vocab"]); upd,batch,lr,gate,ev=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"]); clip=float(cfg["clip"])
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]; total=len(cfg["models"])*len(cfg["model_seeds"])
    for spec in cfg["models"]:
        for seed in cfg["model_seeds"]:
            seed=int(seed); name=spec["name"]; rid=f"H11KV_{name}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time(); torch.manual_seed(seed)
            if spec["arch"]=="ARC": model=MarkovTokenRNN(int(spec["width"]),vocab)
            else: model=CausalTransformerLM(vocab,int(spec["d_model"]),int(spec["nhead"]),int(spec["ff"]),int(spec["nlayers"]),int(spec["max_rel"]))
            opt=torch.optim.Adam(model.parameters(),lr=lr); rng=np.random.default_rng(seed+900000); hist=[]
            def loss_for_idx(idx):
                xb=torch.tensor(train_tok[idx],dtype=torch.long); logits=model(xb)[:,1:-1,:]; tgt=torch.tensor(train_tok[idx,2:],dtype=torch.long); oh=torch.nn.functional.one_hot(tgt,num_classes=vocab).float(); return ((logits-oh)**2).mean()
            va,vm=metrics_from_tokens(model,val_tok); hist.append({"update":0,"val_acc":va,"val_mse":vm,"val_pass":bool(va>=gate)})
            for step in range(1,upd+1):
                idx=rng.integers(0,len(train_tok),batch); opt.zero_grad(); loss=loss_for_idx(idx)
                if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),clip); opt.step()
                if step%ev==0:
                    va,vm=metrics_from_tokens(model,val_tok); hist.append({"update":step,"val_acc":va,"val_mse":vm,"val_pass":bool(va>=gate)})
            va,vm=metrics_from_tokens(model,val_tok); test={}
            for L in cfg["test_lengths"]:
                acc,mse=metrics_from_tokens(model,data[f"test_tokens_{L}"]); test[str(L)]={"acc":acc,"mse":mse}
            ck=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(model.state_dict(),ck); cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
            params=int(sum(p.numel() for p in model.parameters()))
            mem={}
            if spec["arch"]=="TF":
                cache_bytes={}; max_diff=0.0
                for L in cfg["test_lengths"]:
                    one=torch.tensor(data[f"test_tokens_{L}"][:1],dtype=torch.long)
                    with torch.no_grad():
                        full=model(one); cached,bytes_total=model.forward_cached_logits_and_bytes(one)
                    max_diff=max(max_diff,float(torch.max(torch.abs(full-cached)).item())); cache_bytes[str(L)]=int(bytes_total)
                mem={"kv_cache_bytes_by_length":cache_bytes,"kv_cache_L128_over_L8":float(cache_bytes[str(max(cfg["test_lengths"]))]/cache_bytes[str(min(cfg["test_lengths"]))]),"cached_vs_full_max_abs_diff":max_diff,"state_bytes":None}
            else:
                mem={"kv_cache_bytes_by_length":None,"kv_cache_L128_over_L8":None,"cached_vs_full_max_abs_diff":None,"state_bytes":int(spec["width"]*4)}
            rec={"run_id":rid,"version":VERSION,"model":name,"arch":spec["arch"],"spec":spec,"seed":seed,"vocab":vocab,"status":"ok","updates":upd,"params":params,"final_val_acc":va,"final_val_mse":vm,"final_val_pass":bool(va>=gate),"final_test":test,"memory":mem,"history":hist,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.pt","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
            (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
            print(f"[{len(records)}/{total}] {rid} val_acc={va:.3f} test_acc="+",".join(f"{L}:{test[str(L)]['acc']:.3f}" for L in cfg["test_lengths"])+f" cpu={cpu:.2f}s",flush=True)
    fields=["run_id","model","arch","seed","final_val_acc","final_val_mse","final_val_pass"]+[f"acc_L{L}" for L in cfg["test_lengths"]]+["params","cpu_seconds","checkpoint","checkpoint_sha256"]
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
        for r in records:
            row={k:r[k] for k in ["run_id","model","arch","seed","final_val_acc","final_val_mse","final_val_pass","params","cpu_seconds","checkpoint","checkpoint_sha256"]}
            for L in cfg["test_lengths"]: row[f"acc_L{L}"]=r["final_test"][str(L)]["acc"]
            wr.writerow(row)
    summary={}; model_verdicts={}
    for spec in cfg["models"]:
        name=spec["name"]; rs=[r for r in records if r["model"]==name]; learned=bool(all(r["final_val_acc"]>=gate for r in rs)); med={str(L):float(statistics.median([r["final_test"][str(L)]["acc"] for r in rs])) for L in cfg["test_lengths"]}; meets=bool(learned and all(med[k]>=float(v) for k,v in cfg["thresholds"].items()))
        summary[name]={"n":len(rs),"val_pass_count":int(sum(r["final_val_acc"]>=gate for r in rs)),"median_final_val_acc":float(statistics.median([r["final_val_acc"] for r in rs])),"median_test_accuracy":med,"params":int(rs[0]["params"]),"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs])),"learned":learned,"length_generalization_supported":meets,"memory_example":rs[0]["memory"]}
        model_verdicts[name]="SUPPORTED" if meets else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
    arc_supported=any(model_verdicts[n]=="SUPPORTED" for n in ("ARC_W14","ARC_W28")); tf_supported=model_verdicts["TRANSFORMER_LM_D16"]=="SUPPORTED"
    overall="H11_MARKOV_KV_COMPARISON_SUPPORTED" if (arc_supported and tf_supported) else "H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED"
    comparison={"arc_any_width_supported":bool(arc_supported),"transformer_supported":bool(tf_supported),"arc_state_bytes_by_width":{"ARC_W14":summary["ARC_W14"]["memory_example"]["state_bytes"],"ARC_W28":summary["ARC_W28"]["memory_example"]["state_bytes"]},"transformer_kv_cache_bytes_by_length":summary["TRANSFORMER_LM_D16"]["memory_example"]["kv_cache_bytes_by_length"],"transformer_kv_cache_L128_over_L8":summary["TRANSFORMER_LM_D16"]["memory_example"]["kv_cache_L128_over_L8"]}
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_kv_cache_comparison","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":9,"prior_learning_attempts":1541,"cumulative_learning_attempts":1550,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"summary":summary,"model_verdicts":model_verdicts,"overall_verdict":overall,"memory_comparison":comparison,"limits":"Tiny deterministic 4-token order-2 Markov toy; fixed-state ARC widths14/28 vs one minimal 2-layer relative-bias causal Transformer LM with real incremental KV cache; 3 fresh seeds, CPU only; measured tensor bytes specific to implementations, no wall-clock speedup/efficiency claim; no natural language/semantics/reasoning/scaled Transformer/GPU/FLOP matching or broad H11/R14/R15/final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

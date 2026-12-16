"""H11/R14/R15 vocabulary-4 prototype runner (3 fresh runs)."""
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
from src.h11_vocab_model import VocabRNN  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h11_first_token_v1"; CONFIG_PATH=ROOT/"configs"/"h11_first_token_v1.json"; MANIFEST_PATH=EXP_OUT/"h11f_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_first_token_v1")); VERSION="h11_first_token_v1"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/man["dataset"]["path"]
    if raw_hash(ds)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); xtr=torch.tensor(data["train_tokens"],dtype=torch.long); ytr=torch.tensor(data["train_target"],dtype=torch.float32)
    xva=torch.tensor(data["val_tokens"],dtype=torch.long); yva=data["val_target"]; cva=data["val_class"]
    upd,batch,lr,ev,gate=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),int(cfg["eval_interval"]),0.90
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]
    for seed in cfg["model_seeds"]:
        seed=int(seed); rid=f"H11F_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time(); torch.manual_seed(seed); net=VocabRNN(int(cfg["width"]),4); opt=torch.optim.Adam(net.parameters(),lr=lr); rng=np.random.default_rng(seed+900000); hist=[]
        def met(x,t,c):
            with torch.no_grad(): logits=net(torch.tensor(x,dtype=torch.long)).numpy().astype(np.float64)
            return float(np.mean(logits.argmax(1)==c)), float(np.mean((logits-t)**2))
        def mval():
            with torch.no_grad(): logits=net(xva).numpy().astype(np.float64)
            return float(np.mean(logits.argmax(1)==cva)), float(np.mean((logits-yva)**2))
        hist.append({"update":0,"val":mval()})
        for step in range(1,upd+1):
            idx=rng.integers(0,len(xtr),batch); xb=xtr[torch.from_numpy(idx)]; yb=ytr[torch.from_numpy(idx)]
            opt.zero_grad(); loss=((net(xb)-yb)**2).mean()
            if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),float(cfg["clip"])); opt.step()
            if step%ev==0:
                va,vm=mval(); hist.append({"update":step,"val_acc":va,"val_mse":vm,"val_pass":bool(va>=gate)})
        va,vm=mval(); test={str(L):{"acc":met(data[f"test_tokens_{L}"],data[f"test_target_{L}"],data[f"test_class_{L}"])[0],"mse":met(data[f"test_tokens_{L}"],data[f"test_target_{L}"],data[f"test_class_{L}"])[1]} for L in cfg["test_lengths"]}
        ck=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(net.state_dict(),ck); cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
        rec={"run_id":rid,"version":VERSION,"seed":seed,"status":"ok","width":int(cfg["width"]),"updates":upd,"params":int(net.W.numel()+net.E.numel()),"final_val_acc":va,"final_val_mse":vm,"final_val_pass":bool(va>=gate),"final_test":test,"history":hist,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.pt","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
        (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
        print(f"[{len(records)}/3] {rid} val_acc={va:.3f} test_acc="+",".join(f"{L}:{test[str(L)]['acc']:.3f}" for L in cfg["test_lengths"]),flush=True)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["run_id","seed","final_val_acc","final_val_mse","final_val_pass"]+[f"acc_L{L}" for L in cfg["test_lengths"]]+["cpu_seconds","checkpoint","checkpoint_sha256"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records:
            row={k:r[k] for k in ["run_id","seed","final_val_acc","final_val_mse","final_val_pass","cpu_seconds","checkpoint","checkpoint_sha256"]}
            for L in cfg["test_lengths"]: row[f"acc_L{L}"]=r["final_test"][str(L)]["acc"]
            w.writerow(row)
    learned=all(r["final_val_acc"]>=gate for r in records); med={str(L):float(statistics.median([r["final_test"][str(L)]["acc"] for r in records])) for L in cfg["test_lengths"]}
    if learned: verdict="H11_FIRST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED" if (med["32"]>=0.80 and med["64"]>=0.70 and med["128"]>=0.65) else "H11_FIRST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED"
    else: verdict="H11_FIRST_TOKEN_NOT_LEARNED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_first_token_prototype","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":3,"prior_learning_attempts":1382,"cumulative_learning_attempts":1385,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"per_seed_final_val_acc":[r["final_val_acc"] for r in records],"median_test_accuracy":med,"learned":learned,"verdict":verdict,"limits":"Vocabulary-4 first-token retention with random distractors only; tiny fixed-state token-I/O prototype with 4 fixed readouts; one data seed/3 model seeds; no language/semantics/KV-cache baseline/capacity bound or broad H11/R14/R15/final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

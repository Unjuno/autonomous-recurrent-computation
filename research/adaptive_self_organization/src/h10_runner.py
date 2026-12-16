"""H10/R11 JEPA-style common-structure proxy runner (6 fresh runs)."""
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
from src.h10_jepa_model import JepaNet  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h10_jepa_structure_v1"; CONFIG_PATH=ROOT/"configs"/"h10_jepa_v1.json"; MANIFEST_PATH=EXP_OUT/"h10_manifest.json"
ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_jepa_v1")); VERSION="h10_jepa_structure_v1"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def cka(a,b):
    a=a-a.mean(0,keepdims=True); b=b-b.mean(0,keepdims=True)
    ab=np.linalg.norm(a.T@b,'fro')**2; aa=np.linalg.norm(a.T@a,'fro')**2; bb=np.linalg.norm(b.T@b,'fro')**2
    return float(ab/max((aa*bb)**0.5,1e-300))
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); manifest=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in manifest["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/manifest["dataset"]["path"]
    if raw_hash(ds)!=manifest["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False))
    xtr=torch.tensor(data["raw_train"],dtype=torch.float32); ytr=torch.tensor(data["target_train"],dtype=torch.float32)
    xva=torch.tensor(data["raw_validation"],dtype=torch.float32); yva=np.asarray(data["target_validation"])
    xte=torch.tensor(data["raw_test"],dtype=torch.float32); yte=np.asarray(data["target_test"]); xteT=torch.flip(xte,dims=[1])
    invvar=1.0/np.asarray(data["target_train"]).var(axis=0,ddof=0)
    xte_np=np.asarray(data["raw_test"]); xteT_np=xte_np[:,[1,0]]
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True)
    upd,batch,lr,gate,ev,lam=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"]),float(cfg["lambda_jepa"])
    records=[]
    for arm in cfg["arms"]:
        for seed in cfg["model_seeds"]:
            seed=int(seed); rid=f"H10_{arm}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time()
            torch.manual_seed(seed); net=JepaNet(int(cfg["latent_dim"])); opt=torch.optim.Adam(net.parameters(),lr=lr)
            rng=np.random.default_rng(seed+900000); hist=[]
            def eval_np(xnp,ynp,inv):
                with torch.no_grad():
                    _,_,pa,pb=net(torch.tensor(xnp,dtype=torch.float32)); pa=pa.numpy().astype(np.float64); pb=pb.numpy().astype(np.float64)
                pred=np.column_stack([pa,pb]); nmse=np.mean((pred-ynp)**2,axis=0)*inv
                return [float(v) for v in nmse]
            def eval_tf(x):
                with torch.no_grad(): return net(x)[2].numpy(), net(x)[3].numpy()
            hist.append({"update":0,"val_nmse":eval_np(np.asarray(data["raw_validation"]),yva,invvar)})
            for step in range(1,upd+1):
                idx=rng.integers(0,len(xtr),batch)
                xb=xtr[torch.from_numpy(idx)]; yb=ytr[torch.from_numpy(idx)]; xbT=torch.flip(xb,dims=[1])
                opt.zero_grad(); zb,pzb,pa,pb=net(xb); zT,pzT,paT,pbT=net(xbT)
                loss=((pa-yb[:,0])**2).mean()+((pb-yb[:,1])**2).mean()+((paT-yb[:,0])**2).mean()+((pbT-yb[:,1])**2).mean()
                if arm=="JEPA_AUX":
                    loss=loss+lam*0.5*(((pzb-zT.detach())**2).mean()+((pzT-zb.detach())**2).mean())
                if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),float(cfg["clip"])); opt.step()
                if step%ev==0:
                    vm=eval_np(np.asarray(data["raw_validation"]),yva,invvar); hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
            final_val=eval_np(np.asarray(data["raw_validation"]),yva,invvar); final_test=eval_np(xte_np,yte,invvar)
            with torch.no_grad():
                z=net.encode(xte).numpy().astype(np.float64); zT=net.encode(xteT).numpy().astype(np.float64)
                pz=net.pred(net.encode(xte)).numpy().astype(np.float64); pzT=net.pred(net.encode(xteT)).numpy().astype(np.float64)
            ck=cka(z,zT); jpm=float(0.5*(np.mean((pz-zT)**2)+np.mean((pzT-z)**2)))
            ckpt=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(net.state_dict(),ckpt)
            cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
            n_params=int(sum(p.numel() for p in net.parameters()))
            rec={"run_id":rid,"version":VERSION,"arm":arm,"seed":seed,"status":"ok","updates":upd,"params":n_params,"final_val_nmse":final_val,"final_test_nmse":final_test,"final_val_pass":bool(np.all(np.array(final_val)<=gate)),"final_test_pass":bool(np.all(np.array(final_test)<=gate)),"final_val_mean":float(np.mean(final_val)),"final_test_mean":float(np.mean(final_test)),"latent_cka":ck,"jepa_prediction_mse":jpm,"history":hist,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.pt","checkpoint_sha256":raw_hash(ckpt),"generated_utc":datetime.now(timezone.utc).isoformat()}
            (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
            print(f"[{len(records)}/6] {rid} val_pass={rec['final_val_pass']} test_pass={rec['final_test_pass']} test_mean={rec['final_test_mean']:.3e} cka={ck:.3f} jpm={jpm:.3e}",flush=True)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["run_id","arm","seed","final_val_pass","final_test_pass","final_val_mean","final_test_mean","latent_cka","jepa_prediction_mse","params","cpu_seconds","checkpoint","checkpoint_sha256"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records: w.writerow({k:(f"{r[k]:.17g}" if isinstance(r[k],float) else r[k]) for k in fields})
    summ={}
    for arm in cfg["arms"]:
        rs=[r for r in records if r["arm"]==arm]
        summ[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_latent_cka":float(statistics.median([r["latent_cka"] for r in rs])),"median_jepa_prediction_mse":float(statistics.median([r["jepa_prediction_mse"] for r in rs])),"params":rs[0]["params"],"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    j,s=summ["JEPA_AUX"],summ["SUPERVISED"]
    support=bool(j["final_test_pass_count"]>=s["final_test_pass_count"] and j["median_final_test_mean"]<=s["median_final_test_mean"])
    verdict="H10_JEPA_AUX_SUPPORTED" if support else "H10_JEPA_AUX_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_jepa_proxy","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":6,"prior_learning_attempts":1367,"cumulative_learning_attempts":1373,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"arms":summ,"verdict":verdict,"limits":"Tiny synthetic two-task quadratic MLP proxy; 3 fresh seeds; no ARC baseline, no language, no shared-circuit/computation-rule proof; latent alignment/CKA is not computation-rule agreement; no broad H10/R11 or final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

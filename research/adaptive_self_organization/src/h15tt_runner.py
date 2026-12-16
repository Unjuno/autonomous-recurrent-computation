"""H15/R16 ARC vs GRU baseline pilot runner (9 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.h15_transformer_model import TransformerBaseline  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h15_transformer_tuned_v1"; CONFIG_PATH=ROOT/"configs"/"h15_transformer_tuned_v1.json"; MANIFEST_PATH=EXP_OUT/"h15tt_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_transformer_tuned_v1")); VERSION="h15_transformer_tuned_v1"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def embed(raw,width):
    x=np.zeros((len(raw),width),dtype=np.float64); x[:,0]=0.5*raw[:,0]; x[:,1]=0.5*raw[:,1]; return x
def initial_w(width,seed):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(width,width))); return q*np.where(np.diag(r)>=0,1.0,-1.0)
def adaptive_adam(w,c,opt,gw,gc,lr):
    norm=math.sqrt(float(np.dot(gw.ravel(),gw.ravel()))+float(np.dot(gc.ravel(),gc.ravel()))); sc=min(1.0,1.0/max(norm,1e-12)); t=opt["step"]+1; g_w,g_c=gw*sc,gc*sc
    m_w=0.9*opt["m_w"]+0.1*g_w; v_w=0.999*opt["v_w"]+0.001*g_w*g_w; nw=w-lr*(m_w/(1-0.9**t))/(np.sqrt(v_w/(1-0.999**t))+1e-8)
    m_c=0.9*opt["m_c"]+0.1*g_c; v_c=0.999*opt["v_c"]+0.001*g_c*g_c; nc=c-lr*(m_c/(1-0.9**t))/(np.sqrt(v_c/(1-0.999**t))+1e-8)
    opt.update(m_w=m_w,v_w=v_w,m_c=m_c,v_c=v_c,step=t); return nw,nc
def nmse(pred,target,inv,active):
    cols=list(range(pred.shape[1])) if pred.shape[1]==len(active) else list(active); r=pred[:,cols]-target; return np.mean(r*r,axis=0)*inv
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); man=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in man["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/man["dataset"]["path"]
    if raw_hash(ds)!=man["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); y={s:data[f"target_{s}"] for s in ("train","validation","test")}; raw={s:data[f"raw_{s}"] for s in ("train","validation","test")}; inv=1.0/y["train"].var(axis=0,ddof=0); horizon=int(cfg["horizon"]); active=tuple(int(v) for v in cfg["active_times"]); upd,batch,lr0,gate,ev=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"])
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]
    for spec in cfg["models"]:
        for seed in cfg["model_seeds"]:
            seed=int(seed); name=spec["name"]; rid=f"H15TT_{name}_s{seed}"
            rp=ARCHIVE/"records"/f"{rid}.json"; ck_exist=ARCHIVE/"checkpoints"/(f"{rid}.npz" if spec["kind"]=="ARC" else f"{rid}.pt")
            if rp.is_file() and ck_exist.is_file():
                rec_old=json.loads(rp.read_text(encoding="utf-8"))
                if rec_old.get("status")=="ok" and raw_hash(ck_exist)==rec_old.get("checkpoint_sha256"):
                    records.append(rec_old); print(f"skip existing {rid}",flush=True); continue
            wall0,cpu0=time.perf_counter(),time.process_time(); rng=np.random.default_rng(seed+900000); hist=[]
            if spec["kind"]=="ARC":
                width=int(spec["width"]); x={s:embed(raw[s],width) for s in ("train","validation","test")}; lr=lr0
                w=initial_w(width,seed); c=np.zeros((width,8),dtype=np.float64); opt={"m_w":np.zeros_like(w),"v_w":np.zeros_like(w),"m_c":np.zeros_like(c),"v_c":np.zeros_like(c),"step":0}
                def evs(s): return [float(v) for v in nmse(kernel_forward(x[s],w,c,horizon,"A2"),y[s],inv,active)]
                hist.append({"update":0,"val_nmse":evs("validation")})
                for step in range(1,upd+1):
                    idx=rng.integers(0,len(x["train"]),batch); loss,gw,gc=kernel_loss_grad(x["train"][idx],y["train"][idx],w,c,horizon,active,inv,"A2")
                    if not math.isfinite(float(loss)): raise FloatingPointError("non-finite ARC loss")
                    w,c=adaptive_adam(w,c,opt,gw,gc,lr)
                    if step%ev==0:
                        vm=evs("validation"); hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
                fv=evs("validation"); ft=evs("test"); ck=ARCHIVE/"checkpoints"/f"{rid}.npz"; np.savez_compressed(ck,w=w,c=c,update=np.array(upd,dtype=np.int64)); params=int(w.size+c.size); mac=horizon*width*width
            else:
                d_model=int(spec["d_model"]); nhead=int(spec["nhead"]); ff=int(spec["ff"]); lr=float(spec["lr"]); torch.manual_seed(seed); net=TransformerBaseline(d_model,nhead,ff,horizon); params=int(sum(p.numel() for p in net.parameters())); mac=int(horizon*(4*d_model*d_model+2*d_model*ff+5*d_model)+3*d_model)
                opt=torch.optim.Adam(net.parameters(),lr=lr); xtr=torch.tensor(raw["train"],dtype=torch.float32); ytr=torch.tensor(y["train"],dtype=torch.float32); inv_t=torch.tensor(inv,dtype=torch.float32)
                def pred(arr):
                    with torch.no_grad(): return net(torch.tensor(arr,dtype=torch.float32)).numpy().astype(np.float64)
                hist.append({"update":0,"val_nmse":[float(v) for v in nmse(pred(raw["validation"]),y["validation"],inv,active)]})
                for step in range(1,upd+1):
                    idx=rng.integers(0,len(xtr),batch); xb=xtr[torch.from_numpy(idx)]; yb=ytr[torch.from_numpy(idx)]; opt.zero_grad(); loss=(((net(xb)-yb)**2)*inv_t).mean()
                    if not torch.isfinite(loss): raise FloatingPointError("non-finite Transformer loss")
                    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),float(cfg["clip"])); opt.step()
                    if step%ev==0:
                        vm=[float(v) for v in nmse(pred(raw["validation"]),y["validation"],inv,active)]; hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
                fv=[float(v) for v in nmse(pred(raw["validation"]),y["validation"],inv,active)]; ft=[float(v) for v in nmse(pred(raw["test"]),y["test"],inv,active)]; ck=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(net.state_dict(),ck)
            cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
            rec={"run_id":rid,"version":VERSION,"model":name,"kind":spec["kind"],"spec":spec,"seed":seed,"status":"ok","updates":upd,"width":spec.get("width",2),"horizon":horizon,"gate":gate,"final_val_nmse":fv,"final_test_nmse":ft,"final_val_pass":bool(np.all(np.array(fv)<=gate)),"final_test_pass":bool(np.all(np.array(ft)<=gate)),"final_val_mean":float(np.mean(fv)),"final_test_mean":float(np.mean(ft)),"history":hist,"params":params,"analytic_mac_per_example":mac,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{ck.name}","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
            (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
            print(f"[{len(records)}/9] {rid} pass={rec['final_test_pass']} mean={rec['final_test_mean']:.3e} params={params} cpu={cpu:.2f}s",flush=True)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["run_id","model","seed","final_val_pass","final_test_pass","final_val_mean","final_test_mean","params","analytic_mac_per_example","cpu_seconds","wall_seconds","checkpoint","checkpoint_sha256"]; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records: w.writerow({k:(f"{r[k]:.17g}" if isinstance(r[k],float) else r[k]) for k in fields})
    names=[m["name"] for m in cfg["models"]]; summ={}
    for name in names:
        rs=[r for r in records if r["model"]==name]
        summ[name]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_final_val_mean":float(statistics.median([r["final_val_mean"] for r in rs])),"params":rs[0]["params"],"analytic_mac_per_example":rs[0]["analytic_mac_per_example"],"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    tfs=[m["name"] for m in cfg["models"] if m["kind"]=="TF"]; order={n:i for i,n in enumerate(tfs)}
    sel=sorted(tfs,key=lambda n:(-summ[n]["final_val_pass_count"],summ[n]["median_final_val_mean"],order[n]))[0]
    a,g=summ["ARC_N14"],summ[sel]; q=bool(a["final_test_pass_count"]>=g["final_test_pass_count"] and a["median_final_test_mean"]<=g["median_final_test_mean"]); pm=bool(q and a["params"]<=g["params"] and a["analytic_mac_per_example"]<=g["analytic_mac_per_example"])
    qv="H15_TF_TUNED_ARC_QUALITY_SUPPORTED" if q else "H15_TF_TUNED_ARC_QUALITY_NOT_SUPPORTED"; pv="H15_TF_TUNED_ARC_PARAM_EFFICIENCY_SUPPORTED" if pm else "H15_TF_TUNED_ARC_PARAM_EFFICIENCY_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_transformer_tuned_pilot","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":12,"prior_learning_attempts":1412,"cumulative_learning_attempts":1424,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"models":summ,"selected_tf_by_validation":sel,"h15_quality_verdict":qv,"h15_param_efficiency_verdict":pv,"limits":"One task, 3 fresh seeds, LR grid only on one small untuned Transformer layer; ARC_N14 only; no Looped TF/Mamba/RWKV/RNN/language/GPU/FLOP matching or broad H15/R16/R17/final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

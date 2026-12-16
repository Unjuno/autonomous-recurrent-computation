"""H15/R16/R17 extra-architecture baseline pilot runner (12 fresh runs)."""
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
from src.h15_extra_models import SelectiveSSMBaseline, GatedDecayRNNBaseline  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h15_extra_arch_v1"; CONFIG_PATH=ROOT/"configs"/"h15_extra_arch_v1.json"; MANIFEST_PATH=EXP_OUT/"h15x_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_extra_arch_v1")); VERSION="h15_extra_arch_v1"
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
    m_w=0.9*opt["m_w"]+0.1*g_w; v_w=0.999*opt["v_w"]+0.001*g_w*g_w; nw=w-lr*(m_w/(1.0-0.9**t))/(np.sqrt(v_w/(1.0-0.999**t))+1e-8)
    m_c=0.9*opt["m_c"]+0.1*g_c; v_c=0.999*opt["v_c"]+0.001*g_c*g_c; nc=c-lr*(m_c/(1.0-0.9**t))/(np.sqrt(v_c/(1.0-0.999**t))+1e-8)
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
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]; total=len(cfg["models"])*len(cfg["model_seeds"])
    for spec in cfg["models"]:
        for seed in cfg["model_seeds"]:
            seed=int(seed); name=spec["name"]; rid=f"H15X_{name}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time(); rng=np.random.default_rng(seed+900000); hist=[]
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
                fv=evs("validation"); ft=evs("test"); ck=ARCHIVE/"checkpoints"/f"{rid}.npz"; np.savez_compressed(ck,w=w,c=c,update=np.array(upd,dtype=np.int64)); params=int(w.size+c.size); mac=int(horizon*width*width)
            else:
                hid=int(spec["hidden"]); lr=float(spec["lr"]); torch.manual_seed(seed)
                net=SelectiveSSMBaseline(hid,horizon) if spec["kind"]=="SSM" else GatedDecayRNNBaseline(hid,horizon)
                params=int(sum(p.numel() for p in net.parameters())); mac=int(horizon*7*hid+3*hid)
                opt=torch.optim.Adam(net.parameters(),lr=lr); xtr=torch.tensor(raw["train"],dtype=torch.float32); ytr=torch.tensor(y["train"],dtype=torch.float32); inv_t=torch.tensor(inv,dtype=torch.float32)
                def pred(arr):
                    with torch.no_grad(): return net(torch.tensor(arr,dtype=torch.float32)).numpy().astype(np.float64)
                hist.append({"update":0,"val_nmse":[float(v) for v in nmse(pred(raw["validation"]),y["validation"],inv,active)]})
                for step in range(1,upd+1):
                    idx=rng.integers(0,len(xtr),batch); xb=xtr[torch.from_numpy(idx)]; yb=ytr[torch.from_numpy(idx)]; opt.zero_grad(); loss=(((net(xb)-yb)**2)*inv_t).mean()
                    if not torch.isfinite(loss): raise FloatingPointError("non-finite extra-model loss")
                    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),float(cfg["clip"])); opt.step()
                    if step%ev==0:
                        vm=[float(v) for v in nmse(pred(raw["validation"]),y["validation"],inv,active)]; hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
                fv=[float(v) for v in nmse(pred(raw["validation"]),y["validation"],inv,active)]; ft=[float(v) for v in nmse(pred(raw["test"]),y["test"],inv,active)]; ck=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(net.state_dict(),ck)
            cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
            rec={"run_id":rid,"version":VERSION,"model":name,"kind":spec["kind"],"spec":spec,"seed":seed,"status":"ok","updates":upd,"width":spec.get("width",2),"horizon":horizon,"gate":gate,"final_val_nmse":fv,"final_test_nmse":ft,"final_val_pass":bool(np.all(np.array(fv)<=gate)),"final_test_pass":bool(np.all(np.array(ft)<=gate)),"final_val_mean":float(np.mean(fv)),"final_test_mean":float(np.mean(ft)),"history":hist,"params":params,"analytic_mac_per_example":mac,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{ck.name}","checkpoint_sha256":raw_hash(ck),"generated_utc":datetime.now(timezone.utc).isoformat()}
            (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
            print(f"[{len(records)}/{total}] {rid} pass={rec['final_test_pass']} mean={rec['final_test_mean']:.3e} params={params} cpu={cpu:.2f}s",flush=True)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["run_id","model","seed","final_val_pass","final_test_pass","final_val_mean","final_test_mean","params","analytic_mac_per_example","cpu_seconds","wall_seconds","checkpoint","checkpoint_sha256"]; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records: w.writerow({k:(f"{r[k]:.17g}" if isinstance(r[k],float) else r[k]) for k in fields})
    names=[m["name"] for m in cfg["models"]]; summ={}
    for name in names:
        rs=[r for r in records if r["model"]==name]
        summ[name]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"params":rs[0]["params"],"analytic_mac_per_example":rs[0]["analytic_mac_per_example"],"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs])),"median_wall_seconds":float(statistics.median([r["wall_seconds"] for r in rs]))}
    def cmp(tag,bname):
        a,b=summ["ARC_N14"],summ[bname]; q=bool(a["final_test_pass_count"]>=b["final_test_pass_count"] and a["median_final_test_mean"]<=b["median_final_test_mean"]); pm=bool(q and a["params"]<=b["params"] and a["analytic_mac_per_example"]<=b["analytic_mac_per_example"])
        return (f"H15_{tag}_ARC_QUALITY_SUPPORTED" if q else f"H15_{tag}_ARC_QUALITY_NOT_SUPPORTED", f"H15_{tag}_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED" if pm else f"H15_{tag}_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", bool(q), bool(pm))
    qs,ps,ss_q,ss_pm=cmp("SSM","SELECTIVE_SSM_D16"); qw,pw,rw_q,rw_pm=cmp("RWKV","RWKV_STYLE_D16")
    overall_q="H15_EXTRA_ARCH_ARC_QUALITY_SUPPORTED" if (ss_q and rw_q) else "H15_EXTRA_ARCH_ARC_QUALITY_NOT_SUPPORTED"
    overall_pm="H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_SUPPORTED" if (ss_pm and rw_pm) else "H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_extra_architecture_pilot","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":12,"prior_learning_attempts":1478,"cumulative_learning_attempts":1490,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"models":summ,"verdicts":{"ssm_quality":qs,"ssm_param_mac_efficiency":ps,"rwkv_quality":qw,"rwkv_param_mac_efficiency":pw,"overall_quality":overall_q,"overall_param_mac_efficiency":overall_pm},"r17_cross_width_descriptive":{"ARC_N28_over_N14_median_test_mean":float(summ["ARC_N28"]["median_final_test_mean"]/summ["ARC_N14"]["median_final_test_mean"])},"limits":"One task, 3 fresh seeds, ARC widths14/28 vs two minimal untuned 16-unit recurrence baselines (selective diagonal SSM and RWKV-style gated-decay; not full Mamba/RWKV blocks); CPU timing NumPy-vs-PyTorch confounded; no Transformer/LSTM/GRU fresh comparison, language, GPU/FLOP matching or broad H15/R16/R17/final-target claim."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

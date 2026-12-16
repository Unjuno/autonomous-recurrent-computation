"""H10/R11 ARC JEPA EMA/VICReg proxy v2 runner (9 fresh runs)."""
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
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
EXP_OUT=ROOT/"experiments"/"h10_arc_jepa_v2"; CONFIG_PATH=ROOT/"configs"/"h10_arc_jepa_v2.json"; MANIFEST_PATH=EXP_OUT/"h10v2_manifest.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_arc_jepa_v2")); VERSION="h10_arc_jepa_v2"
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def targets_np(raw):
    u,v=raw[:,0],raw[:,1]; return np.column_stack([0.5*u*u,0.5*v*v,0.5*u*v])
def cka(a,b):
    a=a-a.mean(0,keepdims=True); b=b-b.mean(0,keepdims=True)
    return float(np.linalg.norm(a.T@b,"fro")**2/max((np.linalg.norm(a.T@a,"fro")**2*np.linalg.norm(b.T@b,"fro")**2)**0.5,1e-300))
def main():
    cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8")); manifest=json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel,info in manifest["text_files"].items():
        if text_hash(REPO/rel)!=info["sha256"]: raise SystemExit(f"text hash mismatch {rel}")
    ds=ARCHIVE/manifest["dataset"]["path"]
    if raw_hash(ds)!=manifest["dataset"]["sha256_raw"]: raise SystemExit("dataset hash mismatch")
    data=dict(np.load(ds,allow_pickle=False)); width=int(cfg["width"]); horizon=int(cfg["horizon"])
    xa_tr=data["raw_train"]; xa_va=data["raw_validation"]; xa_te=data["raw_test"]; xb_tr=xa_tr[:,[1,0]]; xb_va=xa_va[:,[1,0]]; xb_te=xa_te[:,[1,0]]
    ya_tr,yb_tr=targets_np(xa_tr),targets_np(xb_tr); ya_va,yb_va=targets_np(xa_va),targets_np(xb_va); ya_te,yb_te=targets_np(xa_te),targets_np(xb_te)
    invvar=1.0/np.vstack([ya_tr,yb_tr]).var(axis=0,ddof=0)
    upd,batch,lr,gate,ev=int(cfg["updates"]),int(cfg["batch"]),float(cfg["learning_rate"]),float(cfg["gate"]),int(cfg["eval_interval"]); lam=float(cfg["lambda_jepa"]); tau=float(cfg["ema_tau"]); mu_v=float(cfg["mu_var"]); mu_c=float(cfg["mu_cov"]); pred_h=int(cfg["pred_hidden"])
    (ARCHIVE/"checkpoints").mkdir(parents=True,exist_ok=True); (ARCHIVE/"records").mkdir(parents=True,exist_ok=True); records=[]; total=len(cfg["arms"])*len(cfg["model_seeds"])
    for arm in cfg["arms"]:
        for seed in cfg["model_seeds"]:
            seed=int(seed); rid=f"H10V2_{arm}_s{seed}"; wall0,cpu0=time.perf_counter(),time.process_time(); torch.manual_seed(seed); net=ArcJEPA2Net(width,pred_h,horizon,tau); opt=torch.optim.Adam(net.parameters(),lr=lr); rng=np.random.default_rng(seed+900000); hist=[]
            def metric(raw_np,tgt):
                with torch.no_grad(): out,_=net.forward_raw(torch.tensor(raw_np,dtype=torch.float32)); return [float(v) for v in np.mean((out.numpy().astype(np.float64)-tgt)**2,axis=0)*invvar]
            def eval_all(): return metric(xa_va,ya_va)+metric(xb_va,yb_va)
            hist.append({"update":0,"val_nmse":eval_all()})
            for step in range(1,upd+1):
                idx=rng.integers(0,len(xa_tr),batch); raw_a=torch.tensor(xa_tr[idx],dtype=torch.float32); raw_b=torch.tensor(xb_tr[idx],dtype=torch.float32); ya=torch.tensor(ya_tr[idx],dtype=torch.float32); yb=torch.tensor(yb_tr[idx],dtype=torch.float32)
                opt.zero_grad(); oa,sa=net.forward_raw(raw_a); ob,sb=net.forward_raw(raw_b); loss=(((oa-ya)**2)+((ob-yb)**2)).mean()
                if arm in ("JEPA_EMA","JEPA_EMA_VICREG"):
                    with torch.no_grad(): _,ta=net.forward_raw(raw_a,use_target=True); _,tb=net.forward_raw(raw_b,use_target=True)
                    jpm=0.0
                    for ha,hb,hta,htb in zip(sa,sb,ta,tb):
                        jpm=jpm+0.5*((net.pred(ha)-htb)**2).mean()+0.5*((net.pred(hb)-hta)**2).mean()
                    loss=loss+lam*jpm/len(sa)
                    if arm=="JEPA_EMA_VICREG":
                        z=torch.cat([torch.stack(sa).reshape(-1,width),torch.stack(sb).reshape(-1,width)],dim=0); z=z-z.mean(0,keepdim=True)
                        var=((z**2).mean(0)+1e-4).sqrt(); var_loss=torch.relu(1.0-var).mean()
                        cov=(z.T@z)/max(z.shape[0]-1,1); off=cov-torch.diag(torch.diag(cov)); cov_loss=(off**2).sum()/width
                        loss=loss+mu_v*var_loss+mu_c*cov_loss
                if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),float(cfg["clip"])); opt.step(); net.update_target()
                if step%ev==0:
                    vm=eval_all(); hist.append({"update":step,"val_nmse":vm,"val_pass":bool(np.all(np.array(vm)<=gate))})
            final_val=eval_all(); final_test=metric(xa_te,ya_te)+metric(xb_te,yb_te)
            with torch.no_grad():
                _,sa=net.forward_raw(torch.tensor(xa_te,dtype=torch.float32)); _,sb=net.forward_raw(torch.tensor(xb_te,dtype=torch.float32))
                hA=sa[-1].numpy().astype(np.float64); hB=sb[-1].numpy().astype(np.float64); jpm=0.0
                for ha,hb in zip(sa,sb): jpm+=0.5*float(((net.pred(ha)-hb)**2).mean())+0.5*float(((net.pred(hb)-ha)**2).mean())
                jpm/=len(sa)
            ck=cka(hA,hB); ckpt=ARCHIVE/"checkpoints"/f"{rid}.pt"; torch.save(net.state_dict(),ckpt); cpu,wall=time.process_time()-cpu0,time.perf_counter()-wall0
            params_W=int(net.W.numel()); params_pred=int(sum(p.numel() for p in net.pred.parameters()))
            rec={"run_id":rid,"version":VERSION,"arm":arm,"seed":seed,"status":"ok","updates":upd,"params_W":params_W,"params_pred":params_pred,"params_total":params_W+params_pred,"ema_tau":tau,"lambda_jepa":lam,"mu_var":mu_v,"mu_cov":mu_c,"final_val_nmse":final_val,"final_test_nmse":final_test,"final_val_pass":bool(np.all(np.array(final_val)<=gate)),"final_test_pass":bool(np.all(np.array(final_test)<=gate)),"final_val_mean":float(np.mean(final_val)),"final_test_mean":float(np.mean(final_test)),"latent_cka":ck,"jepa_prediction_mse":jpm,"history":hist,"cpu_seconds":cpu,"wall_seconds":wall,"checkpoint":f"checkpoints/{rid}.pt","checkpoint_sha256":raw_hash(ckpt),"generated_utc":datetime.now(timezone.utc).isoformat()}
            (ARCHIVE/"records"/f"{rid}.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); records.append(rec)
            print(f"[{len(records)}/{total}] {rid} val_pass={rec['final_val_pass']} test_pass={rec['final_test_pass']} test_mean={rec['final_test_mean']:.3e} cka={ck:.3f} jpm={jpm:.3e} cpu={cpu:.2f}s",flush=True)
    with (EXP_OUT/"runs.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["run_id","arm","seed","final_val_pass","final_test_pass","final_val_mean","final_test_mean","latent_cka","jepa_prediction_mse","params_W","params_pred","cpu_seconds","checkpoint","checkpoint_sha256"]; wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
        for r in records: wr.writerow({k:(f"{r[k]:.17g}" if isinstance(r[k],float) else r[k]) for k in fields})
    summ={}
    for arm in cfg["arms"]:
        rs=[r for r in records if r["arm"]==arm]
        summ[arm]={"n":len(rs),"final_val_pass_count":int(sum(r["final_val_pass"] for r in rs)),"final_test_pass_count":int(sum(r["final_test_pass"] for r in rs)),"median_final_test_mean":float(statistics.median([r["final_test_mean"] for r in rs])),"median_latent_cka":float(statistics.median([r["latent_cka"] for r in rs])),"median_jepa_prediction_mse":float(statistics.median([r["jepa_prediction_mse"] for r in rs])),"params_W":rs[0]["params_W"],"params_pred":rs[0]["params_pred"],"median_cpu_seconds":float(statistics.median([r["cpu_seconds"] for r in rs]))}
    def vs(arm,tag):
        a,b=summ[arm],summ["SUPERVISED"]; ok=bool(a["final_test_pass_count"]>=b["final_test_pass_count"] and a["median_final_test_mean"]<=b["median_final_test_mean"]); return ok,(f"H10_ARC_JEPA_{tag}_SUPPORTED" if ok else f"H10_ARC_JEPA_{tag}_NOT_SUPPORTED")
    ok_ema,ver_ema=vs("JEPA_EMA","EMA"); ok_vic,ver_vic=vs("JEPA_EMA_VICREG","EMA_VICREG"); primary=ver_vic; any_ok=ok_ema or ok_vic
    analysis={"study":"ARC-AOS","version":VERSION,"kind":"new_preregistered_arc_jepa_proxy","generated_utc":datetime.now(timezone.utc).isoformat(),"config":cfg,"new_learning_attempts":9,"prior_learning_attempts":1490,"cumulative_learning_attempts":1499,"global_learning_run_cap":2000,"counts":{"runs":len(records),"status_ok":sum(1 for r in records if r["status"]=="ok")},"arms":summ,"verdicts":{"jepa_ema":ver_ema,"jepa_ema_vicreg":ver_vic,"primary":primary,"any_variant_supported":bool(any_ok)},"limits":"Tiny fixed-phi ARC-style recurrent proxy on two quadratic views with EMA target and optional VICReg regularization, 3 fresh seeds; no kernel spline, language, KV cache, circuit sharing or broad H10/R11/final-target claim; latent alignment/CKA is not computation-rule proof."}
    (EXP_OUT/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n",encoding="utf-8"); print(json.dumps(analysis,indent=2),flush=True); return 0
if __name__=="__main__": raise SystemExit(main())

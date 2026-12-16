"""Pre-run freeze for h11_language_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; EXP_OUT=ROOT/"experiments"/"h11_language_v1"; CONFIG=ROOT/"configs"/"h11_language_v1.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_language_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()

def make_assoc(rng, n, k, n_keys, n_values):
    L=2*k+1; tok=np.zeros((n,L),dtype=np.int64); cls=np.zeros(n,dtype=np.int64)
    for i in range(n):
        keys=rng.choice(n_keys,size=k,replace=False); vals=rng.integers(0,n_values,size=k); q=int(rng.integers(0,k))
        row=np.empty(L,dtype=np.int64); row[0:2*k:2]=keys; row[1:2*k:2]=n_keys+vals; row[2*k]=keys[q]
        tok[i]=row; cls[i]=vals[q]
    tgt=np.eye(n_values,dtype=np.float64)[cls]
    return tok,tgt,cls

def is_dyck(seq):
    bal=0
    for v in seq:
        bal += 1 if int(v)==1 else -1
        if bal<0: return False
    return bal==0

def make_dyck(rng, n, L):
    half=L//2; tok=np.zeros((n,L),dtype=np.int64); cls=np.zeros(n,dtype=np.int64)
    n_bal=n//2; n_unb=n-n_bal
    for i in range(n_bal):
        a=np.array([1]*half+[0]*half,dtype=np.int64); rng.shuffle(a)
        pref=np.zeros(L,dtype=np.int64); pref[1:]=np.cumsum(np.where(a==1,1,-1))[:-1]
        m=int(np.argmin(pref)); tok[i]=np.roll(a,-m); cls[i]=0
    for j in range(n_unb):
        i=n_bal+j
        while True:
            a=np.array([1]*half+[0]*half,dtype=np.int64); rng.shuffle(a)
            if not is_dyck(a): break
        tok[i]=a; cls[i]=1
    perm=rng.permutation(n); tok=tok[perm]; cls=cls[perm]
    tgt=np.eye(2,dtype=np.float64)[cls]
    return tok,tgt,cls

def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True); dp=ARCHIVE/"data"/"h11lang_dataset.npz"
    if dp.exists(): raise SystemExit("dataset exists; refusing overwrite")
    rng=np.random.default_rng(int(cfg["data_seed"])); payload={"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    for task in cfg["tasks"]:
        name=task["name"]
        if name=="ASSOC_RECALL":
            for split,rows in [("train",int(cfg["train_rows"])),("val",int(cfg["val_rows"]))]:
                t,y,c=make_assoc(rng,rows,int(task["train_k"]),int(task["n_keys"]),int(task["n_values"])); payload[f"{name}_{split}_tokens"]=t; payload[f"{name}_{split}_target"]=y; payload[f"{name}_{split}_class"]=c
            for L in task["test_lengths"]:
                k=(int(L)-1)//2; t,y,c=make_assoc(rng,int(cfg["test_rows"]),k,int(task["n_keys"]),int(task["n_values"])); payload[f"{name}_test_tokens_{L}"]=t; payload[f"{name}_test_target_{L}"]=y; payload[f"{name}_test_class_{L}"]=c
        elif name=="DYCK1":
            L0=int(task["train_length"])
            for split,rows in [("train",int(cfg["train_rows"])),("val",int(cfg["val_rows"]))]:
                t,y,c=make_dyck(rng,rows,L0); payload[f"{name}_{split}_tokens"]=t; payload[f"{name}_{split}_target"]=y; payload[f"{name}_{split}_class"]=c
            for L in task["test_lengths"]:
                t,y,c=make_dyck(rng,int(cfg["test_rows"]),int(L)); payload[f"{name}_test_tokens_{L}"]=t; payload[f"{name}_test_target_{L}"]=y; payload[f"{name}_test_class_{L}"]=c
        else: raise ValueError(name)
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H11_LANGUAGE_PROTOTYPE_V1.md","research/adaptive_self_organization/configs/h11_language_v1.json","research/adaptive_self_organization/src/h11lang_freeze.py","research/adaptive_self_organization/src/h11_language_model.py","research/adaptive_self_organization/src/h11lang_runner.py","research/adaptive_self_organization/src/h11lang_archive_manifest.py","research/adaptive_self_organization/src/h11lang_verify.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h11_language_v1","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H11/R14/R15 tiny language/token-I/O prototype before training","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h11lang_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"])},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h11lang_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h11lang_manifest.json")},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

"""Pre-run freeze for h11_assoc_kv_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; EXP_OUT=ROOT/"experiments"/"h11_assoc_kv_v1"; CONFIG=ROOT/"configs"/"h11_assoc_kv_v1.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_assoc_kv_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def make(rng,n,k,n_keys=16,n_values=4,qmark=20):
    L=2*k+2; tok=np.zeros((n,L),dtype=np.int64); tgt=np.zeros(n,dtype=np.int64)
    for i in range(n):
        keys=rng.choice(n_keys,size=k,replace=False); vals=rng.integers(0,n_values,size=k); qi=int(rng.integers(0,k))
        row=np.empty(L,dtype=np.int64); row[0:2*k:2]=keys; row[1:2*k:2]=n_keys+vals; row[2*k]=qmark; row[2*k+1]=keys[qi]; tok[i]=row; tgt[i]=vals[qi]
    return tok,tgt
def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True); dp=ARCHIVE/"data"/"h11a_dataset.npz"
    if dp.exists(): raise SystemExit("dataset exists; refusing overwrite")
    rng=np.random.default_rng(int(cfg["data_seed"])); nk=int(cfg["n_keys"]); nv=int(cfg["n_values"]); qm=int(cfg["query_marker"]); payload={"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    t,c=make(rng,int(cfg["train_rows"]),int(cfg["train_k"]),nk,nv,qm); payload["train_tokens"]=t; payload["train_target"]=c
    t,c=make(rng,int(cfg["val_rows"]),int(cfg["train_k"]),nk,nv,qm); payload["val_tokens"]=t; payload["val_target"]=c
    for k in cfg["test_k"]:
        t,c=make(rng,int(cfg["test_rows"]),int(k),nk,nv,qm); payload[f"test_tokens_{k}"]=t; payload[f"test_target_{k}"]=c
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H11_ASSOC_KV_V1.md","research/adaptive_self_organization/configs/h11_assoc_kv_v1.json","research/adaptive_self_organization/src/h11a_freeze.py","research/adaptive_self_organization/src/h11_markov_model.py","research/adaptive_self_organization/src/h11_kv_transformer_model.py","research/adaptive_self_organization/src/h11_assoc_model.py","research/adaptive_self_organization/src/h11a_runner.py","research/adaptive_self_organization/src/h11a_archive_manifest.py","research/adaptive_self_organization/src/h11a_verify.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h11_assoc_kv_v1","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H11/R14/R15 in-context associative KV recall vs KV-cache Transformer before training","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h11a_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"])},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h11a_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h11a_manifest.json")},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

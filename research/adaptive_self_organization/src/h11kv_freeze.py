"""Pre-run freeze for h11_kv_comparison_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; EXP_OUT=ROOT/"experiments"/"h11_kv_comparison_v1"; CONFIG=ROOT/"configs"/"h11_kv_comparison_v1.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_kv_comparison_v1"))
TABLE=np.array([[2,0,3,1],[3,2,0,1],[1,3,2,0],[0,1,3,2]],dtype=np.int64)
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def make(rng,n,L):
    seq=np.empty((n,L),dtype=np.int64); seq[:,0]=rng.integers(0,4,size=n); seq[:,1]=rng.integers(0,4,size=n)
    for i in range(2,L): seq[:,i]=TABLE[seq[:,i-2],seq[:,i-1]]
    return seq
def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True); dp=ARCHIVE/"data"/"h11kv_dataset.npz"
    if dp.exists(): raise SystemExit("dataset exists; refusing overwrite")
    rng=np.random.default_rng(int(cfg["data_seed"])); payload={"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    payload["train_tokens"]=make(rng,int(cfg["train_rows"]),int(cfg["train_length"])); payload["val_tokens"]=make(rng,int(cfg["val_rows"]),int(cfg["train_length"]))
    for L in cfg["test_lengths"]: payload[f"test_tokens_{L}"]=make(rng,int(cfg["test_rows"]),int(L))
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H11_KV_COMPARISON_V1.md","research/adaptive_self_organization/configs/h11_kv_comparison_v1.json","research/adaptive_self_organization/src/h11kv_freeze.py","research/adaptive_self_organization/src/h11_kv_transformer_model.py","research/adaptive_self_organization/src/h11_markov_model.py","research/adaptive_self_organization/src/h11kv_runner.py","research/adaptive_self_organization/src/h11kv_archive_manifest.py","research/adaptive_self_organization/src/h11kv_verify.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h11_kv_comparison_v1","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H11/R14/R15 fixed-state ARC vs causal Transformer KV-cache comparison before training","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h11kv_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"])},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h11kv_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h11kv_manifest.json")},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

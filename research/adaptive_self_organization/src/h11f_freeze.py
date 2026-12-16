"""Pre-run freeze for h11_first_token_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; EXP_OUT=ROOT/"experiments"/"h11_first_token_v1"; CONFIG=ROOT/"configs"/"h11_first_token_v1.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_first_token_v1"))
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True); dp=ARCHIVE/"data"/"h11f_dataset.npz"
    if dp.exists(): raise SystemExit("dataset exists; refusing overwrite")
    rng=np.random.default_rng(int(cfg["data_seed"]))
    def make(n,L):
        tok=rng.integers(0,4,size=(n,L),dtype=np.int64); tgt=np.eye(4,dtype=np.float64)[tok[:,0]]; cls=tok[:,0].astype(np.int64); return tok,tgt,cls
    payload={"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    a,b,c=make(int(cfg["train_rows"]),8); payload.update(train_tokens=a,train_target=b,train_class=c)
    a,b,c=make(int(cfg["val_rows"]),8); payload.update(val_tokens=a,val_target=b,val_class=c)
    for L in cfg["test_lengths"]:
        a,b,c=make(int(cfg["test_rows"]),L); payload.update({f"test_tokens_{L}":a,f"test_target_{L}":b,f"test_class_{L}":c})
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H11_FIRST_TOKEN_V1.md","research/adaptive_self_organization/configs/h11_first_token_v1.json","research/adaptive_self_organization/src/h11f_freeze.py","research/adaptive_self_organization/src/h11_vocab_model.py","research/adaptive_self_organization/src/h11f_runner.py","research/adaptive_self_organization/src/h11f_archive_manifest.py","research/adaptive_self_organization/src/h11f_verify.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h11_first_token_v1","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H11/R14/R15 first-token retention prototype before training","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h11f_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"])},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h11f_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h11f_manifest.json")},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

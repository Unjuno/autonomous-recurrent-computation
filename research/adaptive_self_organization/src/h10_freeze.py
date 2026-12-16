"""Pre-run freeze for h10_jepa_structure_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h10_jepa_structure_v1"; CONFIG = ROOT / "configs" / "h10_jepa_v1.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_jepa_v1"))
def raw_hash(p): 
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True)
    dp=ARCHIVE/"data"/"h10_dataset.npz"
    if dp.exists(): raise SystemExit("dataset exists; refusing overwrite")
    rng=np.random.default_rng(int(cfg["data_seed"])); raw=rng.uniform(-1.0,1.0,(3584,2))
    def tgt(r):
        u,v=r[:,0],r[:,1]; return np.column_stack([0.5*(u*u+v*v),0.5*(u*u-v*v)])
    payload={"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    for split,sl in (("train",slice(0,2048)),("validation",slice(2048,2560)),("test",slice(2560,3584))):
        payload[f"raw_{split}"]=raw[sl]; payload[f"target_{split}"]=tgt(raw[sl])
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H10_JEPA_STRUCTURE_V1.md","research/adaptive_self_organization/configs/h10_jepa_v1.json","research/adaptive_self_organization/src/h10_freeze.py","research/adaptive_self_organization/src/h10_jepa_model.py","research/adaptive_self_organization/src/h10_runner.py","research/adaptive_self_organization/src/h10_archive_manifest.py","research/adaptive_self_organization/src/h10_verify.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h10_jepa_structure_v1","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H10/R11 minimal JEPA-style proxy before training","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h10_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"]),"rows":{"train":2048,"validation":512,"test":1024}},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h10_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"dataset":str(dp),"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h10_manifest.json"),"text_files":len(entries)},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

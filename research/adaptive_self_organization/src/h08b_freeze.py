"""Pre-run freeze for h08_autonomous_basis_v2 (fresh dataset + manifest)."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; EXP_OUT=ROOT/"experiments"/"h08_autonomous_basis_v2"; CONFIG=ROOT/"configs"/"h08_autonomous_basis_v2.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_autonomous_basis_v2"))
M1=np.array([[1.0,0.0,0.5],[0.0,1.0,0.5],[0.5,-0.5,1.0]],dtype=np.float64)
M2=np.array([[1.0,0.5,0.0],[0.5,1.0,0.5],[0.0,-0.5,1.0]],dtype=np.float64)
M3=np.array([[0.5,1.0,0.0],[0.0,0.5,1.0],[1.0,0.0,0.5]],dtype=np.float64)
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def p_basis(raw):
    u,v=raw[:,0],raw[:,1]; return np.column_stack([0.5*u*u,0.5*v*v,0.5*u*v])
def q_basis(raw):
    u,v=raw[:,0],raw[:,1]; return np.column_stack([0.5*u**3,0.5*v**3,0.5*u*v*v])
def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True); dp=ARCHIVE/"data"/"h08b_dataset.npz"
    if dp.exists(): raise SystemExit("dataset already exists; refusing overwrite frozen dataset")
    rng=np.random.default_rng(int(cfg["data_seed"]))
    payload={"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    raw={"train":rng.uniform(-1.0,1.0,(2048,2)),"validation":rng.uniform(-1.0,1.0,(512,2)),"test":rng.uniform(-1.0,1.0,(2048,2))}
    for split in ("train","validation","test"): payload[f"raw_{split}"]=raw[split]
    for split in ("train","validation","test"):
        pb=p_basis(raw[split]); qb=q_basis(raw[split])
        payload[f"P_task1_{split}"]=pb@M1; payload[f"P_task2_{split}"]=pb@M2; payload[f"P_task3_{split}"]=pb@M3
        payload[f"Q_task1_{split}"]=qb@M1; payload[f"Q_task2_{split}"]=qb@M2
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H08_AUTONOMOUS_BASIS_V2.md","research/adaptive_self_organization/configs/h08_autonomous_basis_v2.json","research/adaptive_self_organization/src/h08b_freeze.py","research/adaptive_self_organization/src/h08b_runner.py","research/adaptive_self_organization/src/h08b_archive_manifest.py","research/adaptive_self_organization/src/h08b_verify.py","research/adaptive_self_organization/src/model_kernel_v1.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h08_autonomous_basis_v2","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H08/R07 multi-task autonomous-basis transfer probe plan, config, scripts and fresh dataset before training","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h08b_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"]),"rows":{"train":2048,"validation":512,"test":2048}},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h08b_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h08b_manifest.json")},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

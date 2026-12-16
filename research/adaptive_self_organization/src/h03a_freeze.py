"""Pre-run freeze for h03_anomaly_plasticity_v1: fresh dataset + manifest."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; EXP_OUT=ROOT/"experiments"/"h03_anomaly_plasticity_v1"; CONFIG=ROOT/"configs"/"h03_anomaly_plasticity_v1.json"; ARCHIVE=Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_anomaly_plasticity_v1"))
FAMILIES=("polynomial","nonpolynomial")
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def text_hash(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def family_targets(raw, family):
    u,v=raw[:,0],raw[:,1]
    if family=="polynomial":
        out=[0.5*u*u,0.5*u*v,0.5*u*u*u]
    elif family=="nonpolynomial":
        out=[0.5*np.sin(np.pi*u),0.5*np.abs(v),0.5*u/(1.0+v*v)]
    else: raise ValueError(family)
    return np.column_stack(out)
def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); (ARCHIVE/"data").mkdir(parents=True,exist_ok=True); dp=ARCHIVE/"data"/"h03a_dataset.npz"
    if dp.exists(): raise SystemExit("dataset already exists; refusing overwrite frozen dataset")
    rng=np.random.default_rng(int(cfg["data_seed"]))
    raw_tr=rng.uniform(-1.0,1.0,(2048,2)); raw_va=rng.uniform(-1.0,1.0,(512,2)); raw_te=rng.uniform(-1.0,1.0,(2048,2)); raw_pr=rng.uniform(-1.0,1.0,(512,2))
    payload={"raw_train":raw_tr,"raw_validation":raw_va,"raw_test":raw_te,"raw_probe":raw_pr,"seed":np.array(int(cfg["data_seed"]),dtype=np.int64)}
    for fam in FAMILIES:
        payload[f"{fam}_train"]=family_targets(raw_tr,fam); payload[f"{fam}_validation"]=family_targets(raw_va,fam); payload[f"{fam}_test"]=family_targets(raw_te,fam); payload[f"{fam}_probe"]=family_targets(raw_pr,fam)
    np.savez_compressed(dp,**payload)
    files=["research/adaptive_self_organization/preregistration/H03_ANOMALY_PLASTICITY_V1.md","research/adaptive_self_organization/configs/h03_anomaly_plasticity_v1.json","research/adaptive_self_organization/src/h03a_freeze.py","research/adaptive_self_organization/src/h03a_runner.py","research/adaptive_self_organization/src/h03a_archive_manifest.py","research/adaptive_self_organization/src/h03a_verify.py","research/adaptive_self_organization/src/model_kernel_v1.py","arc/core.py"]
    entries={rel:{"sha256":text_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in files}
    manifest={"study":"ARC-AOS","version":"h03_anomaly_plasticity_v1","stage":"explore","frozen_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Freeze H03/R09 anomaly-triggered activation plasticity plan, config, scripts and fresh dataset before new learning","prior_learning_attempts":int(cfg["prior_learning_attempts"]),"new_learning_attempts_at_freeze":0,"maximum_new_learning_attempts":int(cfg["new_learning_attempts"]),"global_learning_run_cap":int(cfg["global_learning_run_cap"]),"hash_convention":"text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes","text_files":entries,"dataset":{"path":"data/h03a_dataset.npz","sha256_raw":raw_hash(dp),"bytes":dp.stat().st_size,"data_seed":int(cfg["data_seed"]),"rows":{"train":2048,"validation":512,"test":2048,"probe":512}},"environment":{"python":platform.python_version(),"numpy":np.__version__}}
    EXP_OUT.mkdir(parents=True,exist_ok=True); (EXP_OUT/"h03a_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"dataset_sha256":manifest["dataset"]["sha256_raw"],"manifest":str(EXP_OUT/"h03a_manifest.json")},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

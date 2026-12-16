"""Pre-run freeze manifest for r12_circuit_reuse_v1 (zero learning)."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; OUT=ROOT/"experiments"/"r12_circuit_reuse_v1"
FILES=["research/adaptive_self_organization/preregistration/R12_CIRCUIT_REUSE_V1.md","research/adaptive_self_organization/configs/r12_circuit_reuse_v1.json","research/adaptive_self_organization/src/r12c_circuit_reuse.py","research/adaptive_self_organization/src/r12c_freeze.py","research/adaptive_self_organization/src/r12c_verify.py","arc/core.py"]
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True); mp=OUT/"r12c_manifest.json"
    if mp.exists(): raise SystemExit("manifest exists; refusing overwrite")
    h08=json.loads((ROOT/"experiments"/"h08_h09_basis_composite_v1"/"h08_manifest.json").read_text(encoding="utf-8"))
    entries=[{"path":rel,"sha256":raw_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in FILES]
    manifest={"study":"ARC-AOS","version":"r12_circuit_reuse_v1","kind":"zero_new_learning_prerun_manifest","frozen_utc":datetime.now(timezone.utc).isoformat(),"new_learning_attempts":0,"prior_learning_attempts":1568,"global_learning_run_cap":2000,"hash_convention":"raw bytes SHA256 for listed repo files","files":entries,"source_study":"h08_h09_basis_composite_v1","source_dataset_sha256":h08["dataset"]["sha256_raw"],"source_archive":"~/ARC_Library/ARC_AOS_h08_h09_v1"}
    mp.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"files":len(entries),"manifest":str(mp)},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

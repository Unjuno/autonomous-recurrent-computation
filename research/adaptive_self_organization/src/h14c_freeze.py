"""Pre-run freeze manifest for h14_circuit_interventions_v2 (zero learning)."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; OUT=ROOT/"experiments"/"h14_circuit_interventions_v2"
FILES=["research/adaptive_self_organization/preregistration/H14_CIRCUIT_INTERVENTION_V2.md","research/adaptive_self_organization/configs/h14_circuit_interventions_v2.json","research/adaptive_self_organization/src/h14c_circuit_interventions.py","research/adaptive_self_organization/src/h14c_freeze.py","research/adaptive_self_organization/src/h14c_verify.py","arc/core.py"]
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True); mp=OUT/"h14c_manifest.json"
    if mp.exists(): raise SystemExit("manifest exists; refusing overwrite")
    h04_manifest=json.loads((ROOT/"experiments"/"h04_h06_aggregation_cost_v1"/"h04_manifest.json").read_text(encoding="utf-8"))
    entries=[{"path":rel,"sha256":raw_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in FILES]
    manifest={"study":"ARC-AOS","version":"h14_circuit_interventions_v2","kind":"zero_new_learning_prerun_manifest","frozen_utc":datetime.now(timezone.utc).isoformat(),"new_learning_attempts":0,"prior_learning_attempts":1490,"global_learning_run_cap":2000,"hash_convention":"raw bytes SHA256 for all listed repo files","files":entries,"source_study":"h04_h06_aggregation_cost_v1","source_dataset_sha256":h04_manifest["dataset"]["sha256_raw"],"source_archive":"~/ARC_Library/ARC_AOS_h04_h06_v1"}
    mp.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"files":len(entries),"manifest":str(mp)},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

"""Pre-run freeze manifest for r11_rule_agreement_v1 (zero learning)."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; REPO=ROOT.parent.parent; OUT=ROOT/"experiments"/"r11_rule_agreement_v1"
FILES=["research/adaptive_self_organization/preregistration/R11_RULE_AGREEMENT_V1.md","research/adaptive_self_organization/configs/r11_rule_agreement_v1.json","research/adaptive_self_organization/src/r11r_rule_agreement.py","research/adaptive_self_organization/src/r11r_freeze.py","research/adaptive_self_organization/src/r11r_verify.py","arc/core.py"]
def raw_hash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda:f.read(1<<20),b""): h.update(ch)
    return h.hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True); mp=OUT/"r11r_manifest.json"
    if mp.exists(): raise SystemExit("manifest exists; refusing overwrite")
    entries=[{"path":rel,"sha256":raw_hash(REPO/rel),"bytes":(REPO/rel).stat().st_size} for rel in FILES]
    manifest={"study":"ARC-AOS","version":"r11_rule_agreement_v1","kind":"zero_new_learning_prerun_manifest","frozen_utc":datetime.now(timezone.utc).isoformat(),"new_learning_attempts":0,"prior_learning_attempts":1625,"global_learning_run_cap":2000,"hash_convention":"raw bytes SHA256 for listed repo files","files":entries,"source_studies":["h10_arc_jepa_v1","h10_arc_jepa_v2"]}
    mp.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"files":len(entries),"manifest":str(mp)},indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())

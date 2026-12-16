"""Generate the frozen hash manifest for h05_circuit_specialization_v1 (zero learning)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h05_circuit_specialization_v1"

FILES = [
    ("research/adaptive_self_organization/preregistration/H05_CIRCUIT_SPECIALIZATION_V1.md", "text"),
    ("research/adaptive_self_organization/src/h05_circuit_specialization.py", "text"),
    ("research/adaptive_self_organization/src/h05_circuit_specialization_verify.py", "text"),
    ("research/adaptive_self_organization/src/h05_manifest.py", "text"),
    ("research/adaptive_self_organization/experiments/h05_circuit_specialization_v1/result.json", "text"),
    ("research/adaptive_self_organization/experiments/h05_circuit_specialization_v1/models.csv", "text"),
    ("research/adaptive_self_organization/experiments/h05_circuit_specialization_v1/impacts.csv", "text"),
    ("arc/core.py", "text"),
]


def hash_file(path: Path, kind: str) -> str:
    data = path.read_bytes()
    if kind == "text":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    entries = []
    for rel, kind in FILES:
        path = REPO / rel
        data = path.read_bytes()
        entries.append({"path": rel, "kind": kind, "bytes": len(data),
                        "sha256": hash_file(path, kind)})
    manifest = {
        "study": "ARC-AOS",
        "version": "h05_circuit_specialization_v1",
        "kind": "zero_new_learning_frozen_manifest",
        "new_learning_attempts": 0,
        "files": entries,
    }
    (OUT / "h05_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(entries), "manifest": str(OUT / "h05_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

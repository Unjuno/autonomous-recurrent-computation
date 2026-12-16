"""Generate frozen hash manifest for h14_path_optimization_v1."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h14_path_optimization_v1"
FILES = [
    ("research/adaptive_self_organization/preregistration/H14_PATH_OPTIMIZATION_V1.md", "text"),
    ("research/adaptive_self_organization/src/h14_path_optimization.py", "text"),
    ("research/adaptive_self_organization/src/h14_path_optimization_verify.py", "text"),
    ("research/adaptive_self_organization/src/h14_manifest.py", "text"),
    ("research/adaptive_self_organization/experiments/h14_path_optimization_v1/result.json", "text"),
    ("research/adaptive_self_organization/experiments/h14_path_optimization_v1/models.csv", "text"),
    ("arc/core.py", "text"),
]


def main() -> int:
    entries = []
    for rel, kind in FILES:
        data = (REPO / rel).read_bytes()
        if kind == "text":
            data = data.replace(b"\r\n", b"\n")
        entries.append({"path": rel, "kind": kind, "bytes": (REPO / rel).stat().st_size,
                        "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"study": "ARC-AOS", "version": "h14_path_optimization_v1",
                "kind": "zero_new_learning_frozen_manifest", "new_learning_attempts": 0, "files": entries}
    (OUT / "h14_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(entries), "manifest": str(OUT / "h14_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

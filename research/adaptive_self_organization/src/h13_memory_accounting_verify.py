"""Independent verifier for h13_memory_accounting_v1 (zero learning)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT = ROOT / "experiments" / "h13_memory_accounting_v1"


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    result = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "h13_manifest.json").read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    check("version_and_zero_learning",
          result.get("version") == "h13_memory_accounting_v1"
          and result.get("new_learning_attempts") == 0
          and result.get("source_claims", {}).get("formula_kv") == "M_KV = 2 * L * S * D_KV * b"
          and result.get("source_claims", {}).get("formula_arc") == "M_ARC = N * b",
          f"version={result.get('version')} attempts={result.get('new_learning_attempts')}")

    p = result["parameters"]
    L, S, D, N, b = p["L"], p["S"], p["D_KV"], p["N"], p["b_bytes"]
    kv = 2 * L * S * D * b
    arc = N * b
    main = result["main"]
    check("main_formula_recomputed",
          kv == main["kv_bytes"] == 4_294_967_296
          and arc == main["arc_bytes"] == 8192
          and kv / (1024 ** 3) == main["kv_gib"] == 4.0
          and arc / 1024 == main["arc_kib"] == 8.0
          and kv / arc == main["kv_to_arc_ratio"] == 524288.0
          and main["match"] is True,
          f"kv={kv} bytes={kv / 1024 ** 3:.1f} GiB; arc={arc} bytes={arc / 1024:.1f} KiB; "
          f"ratio={kv / arc:.0f}")

    check("documented_constants_and_assumptions",
          (L, S, D, N, b) == (32, 32768, 1024, 4096, 2)
          and result["assumptions"]["batch_size"] == 1
          and result["assumptions"]["arc_holds_single_state_vector"] is True
          and result["source_claims"]["equal_quality_assumed"] is False,
          f"L={L} S={S} D_KV={D} N={N} b={b} batch=1 equal_quality_assumed=False")

    with (OUT / "scaling.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ok_rows = len(rows) == 4
    kv_linear = True
    arc_constant = True
    for i, row in enumerate(rows):
        s = int(row["context_tokens"])
        kv_row = 2 * L * s * D * b
        arc_row = N * b
        if (int(row["kv_bytes"]) != kv_row or int(row["arc_bytes"]) != arc_row
                or float(row["kv_gib"]) != kv_row / 1024 ** 3
                or float(row["arc_kib"]) != arc_row / 1024
                or float(row["kv_to_arc_ratio"]) != kv_row / arc_row):
            ok_rows = False
        if i > 0:
            s_prev = int(rows[i - 1]["context_tokens"])
            kv_prev = int(rows[i - 1]["kv_bytes"])
            if kv_row * s_prev != kv_prev * s:
                kv_linear = False
            if arc_row != int(rows[i - 1]["arc_bytes"]):
                arc_constant = False
    check("scaling_csv_recomputed",
          ok_rows and kv_linear and arc_constant
          and result["scaling"]["kv_linear_in_S"] is True
          and result["scaling"]["arc_constant_in_S"] is True,
          f"rows={len(rows)} kv_linear={kv_linear} arc_constant={arc_constant} "
          f"S={[int(r['context_tokens']) for r in rows]}")

    manifest_ok = True
    bad = []
    for item in manifest["files"]:
        path = REPO / item["path"]
        digest = text_hash(path) if item["kind"] == "text" else raw_hash(path)
        if digest != item["sha256"]:
            manifest_ok = False
            bad.append(item["path"])
    check("manifest_hashes", manifest_ok, f"files={len(manifest['files'])} bad={bad}")

    check("verdict_matches_checks",
          result.get("pass") is True
          and result.get("verdict") == "H13_MEMORY_ACCOUNTING_EXACT; CONDITIONAL_OS_VS_O1_VERIFIED"
          and all(c["pass"] for c in checks),
          result.get("verdict", ""))
    # The verdict check above includes itself via all(c["pass"]) before append,
    # so recompute the final verdict after appending all prior checks.
    all_prior = all(c["pass"] for c in checks)
    check("all_checks_final", all_prior, f"pass={all_prior}")

    report = {
        "study": "ARC-AOS",
        "version": "h13_memory_accounting_v1",
        "kind": "zero_new_learning_independent_verification",
        "pass": all(c["pass"] for c in checks),
        "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks),
        "checks": checks,
        "new_learning_attempts": 0,
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

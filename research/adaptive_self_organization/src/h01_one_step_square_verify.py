"""Independent verifier for h01_one_step_square_v1.

Recomputes the fixed-activation impossibility algebra, the fixed grid witness,
the adaptive construction from stored coefficients, the full-grid residuals and
the published file hashes. Zero learning; no training data are involved.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.core import activation  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

OUT = ROOT / "experiments" / "h01_one_step_square_v1"
WIDTH = 14
READ = (12, 13)
SQRT2 = float(np.sqrt(2.0))


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fixed_readout(u: np.ndarray, a: float, b: float) -> np.ndarray:
    h12, _ = activation(a * u / 2.0)
    h13, _ = activation(b * u / 2.0)
    return (h12 - h13) / SQRT2


def adaptive_readout(u: np.ndarray, c12: np.ndarray, a: float, b: float) -> np.ndarray:
    w = np.zeros((WIDTH, WIDTH), dtype=np.float64)
    w[READ[0], 0] = a
    w[READ[1], 0] = b
    c = np.zeros((WIDTH, 8), dtype=np.float64)
    c[READ[0]] = c12
    x = np.zeros((len(u), WIDTH), dtype=np.float64)
    x[:, 0] = u / 2.0
    return kernel_forward(x, w, c, 1, "A2")[:, 0]


def main() -> int:
    result = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "h01_manifest.json").read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    check("version_and_zero_learning",
          result.get("version") == "h01_one_step_square_v1"
          and result.get("new_learning_attempts") == 0,
          f"version={result.get('version')} attempts={result.get('new_learning_attempts')}")

    # 1. Exact local impossibility algebra.
    # On the central branch, y(u) = L*u + Q*u^2 with
    # L=(a-b)/(2*sqrt2), Q=(a^2-b^2)/(8*sqrt2).  Equality with u^2 on an
    # open interval forces L=0 and Q=1; L=0 gives a=b hence Q=0.
    grid_a = np.linspace(-4.0, 4.0, 401)
    A, B = np.meshgrid(grid_a, grid_a, indexing="ij")
    L = (A - B) / (2.0 * SQRT2)
    Q = (A * A - B * B) / (8.0 * SQRT2)
    # Any exact solution must have L == 0 and Q == 1 simultaneously.
    exact = (np.abs(L) < 1e-15) & (np.abs(Q - 1.0) < 1e-15)
    contradiction = bool(not exact.any())
    # Numerically confirm the central formula itself on a small interval.
    u_small = np.linspace(-1e-3, 1e-3, 101)
    a0, b0 = 0.7, -0.3
    formula = (a0 - b0) * u_small / (2.0 * SQRT2) \
        + (a0 * a0 - b0 * b0) * u_small ** 2 / (8.0 * SQRT2)
    formula_diff = float(np.max(np.abs(formula - fixed_readout(u_small, a0, b0))))
    check("fixed_local_impossibility",
          contradiction and formula_diff < 1e-15,
          f"no (a,b) with L=0,Q=1; central formula max diff={formula_diff:.3e}")

    # 2. Fixed grid witness: stored point and an independent coarse grid.
    fixed = result["fixed"]
    u = np.linspace(-0.5, 0.5, 1001)
    target = u * u
    stored_err = float(np.max(np.abs(fixed_readout(u, fixed["best_a"], fixed["best_b"]) - target)))
    coarse = np.linspace(-4.0, 4.0, 101)
    best = (float("inf"), 0.0, 0.0)
    for a in coarse:
        y12, _ = activation(a * u / 2.0)
        for b in coarse:
            y13, _ = activation(b * u / 2.0)
            err = float(np.max(np.abs((y12 - y13) / SQRT2 - target)))
            if err < best[0]:
                best = (err, float(a), float(b))
    check("fixed_witness_reproduced",
          abs(stored_err - fixed["best_max_abs_error"]) < 1e-15 and best[0] >= stored_err - 1e-12,
          f"stored={stored_err:.6f} recomputed={fixed['best_max_abs_error']:.6f} coarse_best={best[0]:.6f}")

    # 3. Adaptive construction reproduced from stored coefficients.
    adaptive = result["adaptive"]
    c12 = np.asarray(adaptive["c12"], dtype=np.float64)
    a, b = float(adaptive["a"]), float(adaptive["b"])
    u_fine = np.linspace(-0.5, 0.5, 2001)
    y_fine = adaptive_readout(u_fine, c12, a, b)
    err_fine = float(np.max(np.abs(y_fine - u_fine ** 2)))
    preact = float(np.max(np.abs(u_fine / 2.0)))
    taylor = np.polyfit(u_fine, y_fine, 3)
    taylor_asc = [float(v) for v in taylor[::-1]]
    jet_ok = (abs(taylor_asc[0]) < 1e-12 and abs(taylor_asc[1]) < 1e-12
              and abs(taylor_asc[2] - 1.0) < 1e-9 and abs(taylor_asc[3]) < 1e-9)
    check("adaptive_exact_reconstruction",
          err_fine <= 1e-12 and preact <= 0.5 and np.all(np.isfinite(c12)) and jet_ok,
          f"max err={err_fine:.3e} preact={preact:.3f} taylor={['%.2e' % v for v in taylor_asc]}")

    # 4. CSV integrity and agreement.
    with (OUT / "grid.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    csv_ok = len(rows) == 1001
    csv_err = 0.0
    for row in rows:
        csv_err = max(csv_err, abs(float(row["adaptive_error"])))
    check("grid_csv_agreement",
          csv_ok and abs(csv_err - adaptive["max_abs_error"]) < 1e-15,
          f"rows={len(rows)} csv_max_adaptive_error={csv_err:.3e}")

    # 5. Frozen file hashes.
    manifest_ok = True
    bad = []
    for item in manifest["files"]:
        path = REPO / item["path"]
        digest = text_hash(path) if item["kind"] == "text" else raw_hash(path)
        if digest != item["sha256"]:
            manifest_ok = False
            bad.append(item["path"])
    check("manifest_hashes", manifest_ok, f"files={len(manifest['files'])} bad={bad}")

    # 6. Verdict consistency.
    check("verdict_matches_checks",
          result["verdict"].startswith("FIXED_ONE_STEP_PURE_SQUARE_IMPOSSIBLE")
          and result["verdict"].endswith("ADAPTIVE_ONE_STEP_SQUARE_EXACT_FP64")
          and all(c["pass"] for c in checks),
          result["verdict"])

    report = {
        "study": "ARC-AOS",
        "version": "h01_one_step_square_v1",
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

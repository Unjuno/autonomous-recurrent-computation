"""End-to-end verification of all published ARC-AOS work (zero new learning).

Checks, without retraining:
  * unchanged original arc/core.py hash;
  * every frozen text file hash in the phase 1, diagnostic, kernel, Phase 2 and
    H01 manifests;
  * every dataset / pre-run binary hash against the external archives;
  * every row (bytes + raw SHA256) of the phase 1, kernel and Phase 2 archive
    manifests against the external archives;
  * prior independent verification results (phase 0, phase 1, diagnostic,
    kernel v1, Phase 2 fusion v1, H01);
  * the learning ledger arithmetic (180 + 320 + 744 = 1,244 of 2,000);
  * all repository JSON files parse;
  * local Markdown links in the newly authored/edited documents resolve.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # research/adaptive_self_organization
REPO = ROOT.parent.parent                               # C:\Users\junny\ARC
LIB = Path(os.path.expanduser("~/ARC_Library"))
ORIGINAL_CORE_SHA256 = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
OUT = ROOT / "reports" / "ALL_WORK_VERIFICATION.json"

checks: list[dict] = []


def add(name: str, ok: bool, detail: str) -> None:
    checks.append({"name": name, "pass": bool(ok), "detail": detail})


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_text_manifest(label: str, manifest_path: Path) -> dict:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = data.get("text_files", {})
    bad = []
    for rel, expected in files.items():
        p = REPO / rel
        if not p.is_file():
            bad.append([rel, "missing"])
        elif text_hash(p) != expected:
            bad.append([rel, "hash_mismatch"])
    add(f"{label}_text_manifest_hashes", len(bad) == 0, f"files={len(files)} bad={bad}")
    return data


def check_dataset(label: str, archive_root: Path, datasets: dict) -> None:
    bad = []
    for stage, info in datasets.items():
        rel = info.get("path", info.get("archive_relative_path"))
        p = archive_root / rel
        if not p.is_file():
            bad.append([stage, "missing"])
        elif p.stat().st_size != info.get("bytes", p.stat().st_size) or raw_hash(p) != info["sha256_raw"]:
            bad.append([stage, "hash_or_bytes_mismatch"])
    add(f"{label}_dataset_hashes", len(bad) == 0, f"datasets={len(datasets)} bad={bad}")


def check_archive(label: str, manifest_path: Path, archive_root: Path) -> dict:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8", newline="")))
    bad = []
    total_bytes = 0
    for row in rows:
        p = archive_root / row["relative_path"]
        if not p.is_file():
            bad.append([row["relative_path"], "missing"])
            continue
        size = p.stat().st_size
        total_bytes += size
        if str(size) != row["bytes"] or raw_hash(p) != row["sha256"]:
            bad.append([row["relative_path"], "hash_or_bytes_mismatch"])
    add(f"{label}_archive_manifest_full_hash",
        len(bad) == 0,
        f"files={len(rows)} bytes={total_bytes} bad_count={len(bad)} bad_sample={bad[:5]}")
    return {"files": len(rows), "bytes": total_bytes}


def check_markdown_links(rel: str) -> None:
    path = REPO / rel
    text = path.read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", text)
    bad = []
    for target in links:
        t = target.strip()
        if t.startswith(("http://", "https://", "mailto:", "#")):
            continue
        t = t.split("#", 1)[0]
        if not t:
            continue
        resolved = (path.parent / t).resolve()
        if not resolved.exists():
            bad.append(t)
    add(f"markdown_links::{rel}", len(bad) == 0, f"links={len(links)} broken={bad}")


def main() -> int:
    # 1. arc/core.py unchanged.
    core_sha = text_hash(REPO / "arc" / "core.py")
    add("arc_core_unchanged", core_sha == ORIGINAL_CORE_SHA256, f"text_sha256={core_sha}")

    # 2. Frozen manifests.
    exp = ROOT / "experiments"
    p1_root = LIB / "ARC_AOS_phase1_v1"
    k_root = LIB / "ARC_AOS_phase1_kernel_v1"
    p2_root = LIB / "ARC_AOS_phase2_fusion_v1"

    p1_manifest = check_text_manifest("phase1", exp / "phase_01_exploration" / "phase1_manifest.json")
    diag_manifest = check_text_manifest("diagnostic", exp / "phase_01_diagnostic_v1" / "diagnostic_manifest.json")
    kernel_manifest = check_text_manifest("kernel_v1", exp / "phase_01_kernel_v1" / "kernel_manifest.json")
    phase2_manifest = check_text_manifest("phase2_fusion_v1", exp / "phase_02_fusion_v1" / "phase2_manifest.json")

    h01_manifest = json.loads((exp / "h01_one_step_square_v1" / "h01_manifest.json").read_text(encoding="utf-8"))
    h01_bad = []
    for item in h01_manifest["files"]:
        p = REPO / item["path"]
        if not p.is_file():
            h01_bad.append([item["path"], "missing"])
            continue
        digest = text_hash(p) if item["kind"] == "text" else raw_hash(p)
        if digest != item["sha256"]:
            h01_bad.append([item["path"], "hash_mismatch"])
    add("h01_manifest_hashes", len(h01_bad) == 0, f"files={len(h01_manifest['files'])} bad={h01_bad}")

    h13_manifest = json.loads((exp / "h13_memory_accounting_v1" / "h13_manifest.json").read_text(encoding="utf-8"))
    h13_bad = []
    for item in h13_manifest["files"]:
        p = REPO / item["path"]
        if not p.is_file():
            h13_bad.append([item["path"], "missing"])
            continue
        digest = text_hash(p) if item["kind"] == "text" else raw_hash(p)
        if digest != item["sha256"]:
            h13_bad.append([item["path"], "hash_mismatch"])
    add("h13_manifest_hashes", len(h13_bad) == 0, f"files={len(h13_manifest['files'])} bad={h13_bad}")

    h12_manifest = json.loads((exp / "h12_inference_cost_v1" / "h12_manifest.json").read_text(encoding="utf-8"))
    h12_bad = []
    for item in h12_manifest["files"]:
        p = REPO / item["path"]
        if not p.is_file():
            h12_bad.append([item["path"], "missing"])
            continue
        digest = text_hash(p) if item["kind"] == "text" else raw_hash(p)
        if digest != item["sha256"]:
            h12_bad.append([item["path"], "hash_mismatch"])
    add("h12_manifest_hashes", len(h12_bad) == 0, f"files={len(h12_manifest['files'])} bad={h12_bad}")

    h05_manifest = json.loads((exp / "h05_circuit_specialization_v1" / "h05_manifest.json").read_text(encoding="utf-8"))
    h05_bad = []
    for item in h05_manifest["files"]:
        p = REPO / item["path"]
        if not p.is_file():
            h05_bad.append([item["path"], "missing"])
            continue
        digest = text_hash(p) if item["kind"] == "text" else raw_hash(p)
        if digest != item["sha256"]:
            h05_bad.append([item["path"], "hash_mismatch"])
    add("h05_manifest_hashes", len(h05_bad) == 0, f"files={len(h05_manifest['files'])} bad={h05_bad}")

    h14_manifest = json.loads((exp / "h14_path_optimization_v1" / "h14_manifest.json").read_text(encoding="utf-8"))
    h14_bad = []
    for item in h14_manifest["files"]:
        p = REPO / item["path"]
        if not p.is_file() or (text_hash(p) if item["kind"] == "text" else raw_hash(p)) != item["sha256"]:
            h14_bad.append(item["path"])
    add("h14_manifest_hashes", len(h14_bad) == 0, f"files={len(h14_manifest['files'])} bad={h14_bad}")
    h14cm = json.loads((exp / "h14_circuit_interventions_v2" / "h14c_manifest.json").read_text(encoding="utf-8"))
    h14c_bad = [it["path"] for it in h14cm["files"] if not (REPO / it["path"]).is_file() or raw_hash(REPO / it["path"]) != it["sha256"]]
    add("h14c_manifest_hashes", len(h14c_bad) == 0, f"files={len(h14cm['files'])} bad={h14c_bad}")
    r12cm = json.loads((exp / "r12_circuit_reuse_v1" / "r12c_manifest.json").read_text(encoding="utf-8"))
    r12c_bad = [it["path"] for it in r12cm["files"] if not (REPO / it["path"]).is_file() or raw_hash(REPO / it["path"]) != it["sha256"]]
    add("r12c_manifest_hashes", len(r12c_bad) == 0, f"files={len(r12cm['files'])} bad={r12c_bad}")
    r12c2m = json.loads((exp / "r12_circuit_reuse_v2" / "r12c2_manifest.json").read_text(encoding="utf-8"))
    r12c2_bad = [r for r, i in r12c2m["files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    add("r12c2_manifest_hashes", len(r12c2_bad) == 0, f"files={len(r12c2m['files'])} bad={r12c2_bad}")
    r11rm = json.loads((exp / "r11_rule_agreement_v1" / "r11r_manifest.json").read_text(encoding="utf-8"))
    r11r_bad = [it["path"] for it in r11rm["files"] if not (REPO / it["path"]).is_file() or raw_hash(REPO / it["path"]) != it["sha256"]]
    add("r11r_manifest_hashes", len(r11r_bad) == 0, f"files={len(r11rm['files'])} bad={r11r_bad}")

    h03_manifest = json.loads((exp / "h03_intermittent_plasticity_v1" / "h03_manifest.json").read_text(encoding="utf-8"))
    h03_bad = []
    for rel, info in h03_manifest["text_files"].items():
        p = REPO / rel
        if not p.is_file() or text_hash(p) != info["sha256"]:
            h03_bad.append(rel)
    h03_root = LIB / "ARC_AOS_h03_plasticity_v1"
    h03_ds = h03_root / h03_manifest["dataset"]["path"]
    h03_ds_ok = h03_ds.is_file() and raw_hash(h03_ds) == h03_manifest["dataset"]["sha256_raw"]
    add("h03_prerun_manifest_and_dataset", len(h03_bad) == 0 and h03_ds_ok,
        f"text_files={len(h03_manifest['text_files'])} bad={h03_bad} dataset_ok={h03_ds_ok}")
    h03_arch = check_archive("h03_plasticity_v1", exp / "h03_intermittent_plasticity_v1" / "archive_manifest.csv", h03_root)

    h04_manifest = json.loads((exp / "h04_h06_aggregation_cost_v1" / "h04_manifest.json").read_text(encoding="utf-8"))
    h04_bad = []
    for rel, info in h04_manifest["text_files"].items():
        p = REPO / rel
        if not p.is_file() or text_hash(p) != info["sha256"]:
            h04_bad.append(rel)
    h04_root = LIB / "ARC_AOS_h04_h06_v1"
    h04_ds = h04_root / h04_manifest["dataset"]["path"]
    h04_ds_ok = h04_ds.is_file() and raw_hash(h04_ds) == h04_manifest["dataset"]["sha256_raw"]
    add("h04_prerun_manifest_and_dataset", len(h04_bad) == 0 and h04_ds_ok,
        f"text_files={len(h04_manifest['text_files'])} bad={h04_bad} dataset_ok={h04_ds_ok}")
    h04_arch = check_archive("h04_h06_v1", exp / "h04_h06_aggregation_cost_v1" / "archive_manifest.csv", h04_root)

    h08_manifest = json.loads((exp / "h08_h09_basis_composite_v1" / "h08_manifest.json").read_text(encoding="utf-8"))
    h08_bad = [rel for rel, info in h08_manifest["text_files"].items()
               if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    h08_root = LIB / "ARC_AOS_h08_h09_v1"
    h08_ds = h08_root / h08_manifest["dataset"]["path"]
    h08_ds_ok = h08_ds.is_file() and raw_hash(h08_ds) == h08_manifest["dataset"]["sha256_raw"]
    add("h08_prerun_manifest_and_dataset", len(h08_bad) == 0 and h08_ds_ok,
        f"text_files={len(h08_manifest['text_files'])} bad={h08_bad} dataset_ok={h08_ds_ok}")
    h08_arch = check_archive("h08_h09_v1", exp / "h08_h09_basis_composite_v1" / "archive_manifest.csv", h08_root)

    h15_manifest = json.loads((exp / "h15_looped_tf_pilot_v1" / "h15_manifest.json").read_text(encoding="utf-8"))
    h15_bad = [rel for rel, info in h15_manifest["text_files"].items()
               if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    h15_root = LIB / "ARC_AOS_h15_looped_tf_v1"
    h15_ds = h15_root / h15_manifest["dataset"]["path"]
    h15_ds_ok = h15_ds.is_file() and raw_hash(h15_ds) == h15_manifest["dataset"]["sha256_raw"]
    add("h15_prerun_manifest_and_dataset", len(h15_bad) == 0 and h15_ds_ok,
        f"text_files={len(h15_manifest['text_files'])} bad={h15_bad} dataset_ok={h15_ds_ok}")
    h15_arch = check_archive("h15_looped_tf_v1", exp / "h15_looped_tf_pilot_v1" / "archive_manifest.csv", h15_root)

    h15s_manifest = json.loads((exp / "h15_scaling_pilot_v1" / "h15_scaling_manifest.json").read_text(encoding="utf-8"))
    h15s_bad = [rel for rel, info in h15s_manifest["text_files"].items()
                if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    h15s_root = LIB / "ARC_AOS_h15_scaling_v1"
    h15s_ds = h15s_root / h15s_manifest["dataset"]["path"]
    h15s_ds_ok = h15s_ds.is_file() and raw_hash(h15s_ds) == h15s_manifest["dataset"]["sha256_raw"]
    add("h15_scaling_prerun_manifest_and_dataset", len(h15s_bad) == 0 and h15s_ds_ok,
        f"text_files={len(h15s_manifest['text_files'])} bad={h15s_bad} dataset_ok={h15s_ds_ok}")
    h15s_arch = check_archive("h15_scaling_v1", exp / "h15_scaling_pilot_v1" / "archive_manifest.csv", h15s_root)

    h11_manifest = json.loads((exp / "h11_token_io_parity_v1" / "h11_manifest.json").read_text(encoding="utf-8"))
    h11_bad = [rel for rel, info in h11_manifest["text_files"].items()
               if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    h11_root = LIB / "ARC_AOS_h11_token_io_v1"
    h11_ds = h11_root / h11_manifest["dataset"]["path"]
    h11_ds_ok = h11_ds.is_file() and raw_hash(h11_ds) == h11_manifest["dataset"]["sha256_raw"]
    add("h11_prerun_manifest_and_dataset", len(h11_bad) == 0 and h11_ds_ok,
        f"text_files={len(h11_manifest['text_files'])} bad={h11_bad} dataset_ok={h11_ds_ok}")
    h11_arch = check_archive("h11_token_io_v1", exp / "h11_token_io_parity_v1" / "archive_manifest.csv", h11_root)

    h11l_manifest = json.loads((exp / "h11_last_token_v1" / "h11_last_manifest.json").read_text(encoding="utf-8"))
    h11l_bad = [rel for rel, info in h11l_manifest["text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    h11l_root = LIB / "ARC_AOS_h11_last_token_v1"
    h11l_ds = h11l_root / h11l_manifest["dataset"]["path"]
    h11l_ds_ok = h11l_ds.is_file() and raw_hash(h11l_ds) == h11l_manifest["dataset"]["sha256_raw"]
    add("h11_last_prerun_manifest_and_dataset", len(h11l_bad) == 0 and h11l_ds_ok, f"text_files={len(h11l_manifest['text_files'])} bad={h11l_bad} dataset_ok={h11l_ds_ok}")
    h11l_arch = check_archive("h11_last_token_v1", exp / "h11_last_token_v1" / "archive_manifest.csv", h11l_root)

    h10m = json.loads((exp / "h10_jepa_structure_v1" / "h10_manifest.json").read_text(encoding="utf-8"))
    h10_bad = [r for r, i in h10m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10_root = LIB / "ARC_AOS_h10_jepa_v1"; h10_ds = h10_root / h10m["dataset"]["path"]
    h10_ok = h10_ds.is_file() and raw_hash(h10_ds) == h10m["dataset"]["sha256_raw"]
    add("h10_prerun_manifest_and_dataset", len(h10_bad) == 0 and h10_ok, f"text_files={len(h10m['text_files'])} bad={h10_bad} dataset_ok={h10_ok}")
    h10_arch = check_archive("h10_jepa_v1", exp / "h10_jepa_structure_v1" / "archive_manifest.csv", h10_root)
    h10am = json.loads((exp / "h10_arc_jepa_v1" / "h10_arc_manifest.json").read_text(encoding="utf-8"))
    h10a_bad = [r for r, i in h10am["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10a_root = LIB / "ARC_AOS_h10_arc_jepa_v1"; h10a_ds = h10a_root / h10am["dataset"]["path"]
    h10a_ok = h10a_ds.is_file() and raw_hash(h10a_ds) == h10am["dataset"]["sha256_raw"]
    add("h10_arc_prerun_manifest_and_dataset", len(h10a_bad) == 0 and h10a_ok, f"text_files={len(h10am['text_files'])} bad={h10a_bad} dataset_ok={h10a_ok}")
    h10a_arch = check_archive("h10_arc_jepa_v1", exp / "h10_arc_jepa_v1" / "archive_manifest.csv", h10a_root)

    h11vm = json.loads((exp / "h11_vocab_v1" / "h11v_manifest.json").read_text(encoding="utf-8"))
    h11v_bad = [r for r, i in h11vm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11v_root = LIB / "ARC_AOS_h11_vocab_v1"; h11v_ds = h11v_root / h11vm["dataset"]["path"]
    h11v_ok = h11v_ds.is_file() and raw_hash(h11v_ds) == h11vm["dataset"]["sha256_raw"]
    add("h11_vocab_prerun_manifest_and_dataset", len(h11v_bad) == 0 and h11v_ok, f"text_files={len(h11vm['text_files'])} bad={h11v_bad} dataset_ok={h11v_ok}")
    h11v_arch = check_archive("h11_vocab_v1", exp / "h11_vocab_v1" / "archive_manifest.csv", h11v_root)

    h11fm = json.loads((exp / "h11_first_token_v1" / "h11f_manifest.json").read_text(encoding="utf-8"))
    h11f_bad = [r for r, i in h11fm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11f_root = LIB / "ARC_AOS_h11_first_token_v1"; h11f_ds = h11f_root / h11fm["dataset"]["path"]
    h11f_ok = h11f_ds.is_file() and raw_hash(h11f_ds) == h11fm["dataset"]["sha256_raw"]
    add("h11_first_prerun_manifest_and_dataset", len(h11f_bad) == 0 and h11f_ok, f"text_files={len(h11fm['text_files'])} bad={h11f_bad} dataset_ok={h11f_ok}")
    h11f_arch = check_archive("h11_first_token_v1", exp / "h11_first_token_v1" / "archive_manifest.csv", h11f_root)

    h15mam = json.loads((exp / "h15_multiarch_v1" / "h15ma_manifest.json").read_text(encoding="utf-8"))
    h15ma_bad = [r for r, i in h15mam["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15ma_root = LIB / "ARC_AOS_h15_multiarch_v1"; h15ma_ds = h15ma_root / h15mam["dataset"]["path"]
    h15ma_ok = h15ma_ds.is_file() and raw_hash(h15ma_ds) == h15mam["dataset"]["sha256_raw"]
    add("h15_multiarch_prerun_manifest_and_dataset", len(h15ma_bad) == 0 and h15ma_ok, f"text_files={len(h15mam['text_files'])} bad={h15ma_bad} dataset_ok={h15ma_ok}")
    h15ma_arch = check_archive("h15_multiarch_v1", exp / "h15_multiarch_v1" / "archive_manifest.csv", h15ma_root)

    h15gm = json.loads((exp / "h15_gru_v1" / "h15g_manifest.json").read_text(encoding="utf-8"))
    h15g_bad = [r for r, i in h15gm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15g_root = LIB / "ARC_AOS_h15_gru_v1"; h15g_ds = h15g_root / h15gm["dataset"]["path"]
    h15g_ok = h15g_ds.is_file() and raw_hash(h15g_ds) == h15gm["dataset"]["sha256_raw"]
    add("h15_gru_prerun_manifest_and_dataset", len(h15g_bad) == 0 and h15g_ok, f"text_files={len(h15gm['text_files'])} bad={h15g_bad} dataset_ok={h15g_ok}")
    h15g_arch = check_archive("h15_gru_v1", exp / "h15_gru_v1" / "archive_manifest.csv", h15g_root)

    h15xfm = json.loads((exp / "h15_transformer_v1" / "h15t_manifest.json").read_text(encoding="utf-8"))
    h15xf_bad = [r for r, i in h15xfm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15xf_root = LIB / "ARC_AOS_h15_transformer_v1"; h15xf_ds = h15xf_root / h15xfm["dataset"]["path"]
    h15xf_ok = h15xf_ds.is_file() and raw_hash(h15xf_ds) == h15xfm["dataset"]["sha256_raw"]
    add("h15_transformer_prerun_manifest_and_dataset", len(h15xf_bad) == 0 and h15xf_ok, f"text_files={len(h15xfm['text_files'])} bad={h15xf_bad} dataset_ok={h15xf_ok}")
    h15xf_arch = check_archive("h15_transformer_v1", exp / "h15_transformer_v1" / "archive_manifest.csv", h15xf_root)
    h15ttm = json.loads((exp / "h15_transformer_tuned_v1" / "h15tt_manifest.json").read_text(encoding="utf-8"))
    h15tt_bad = [r for r, i in h15ttm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15tt_root = LIB / "ARC_AOS_h15_transformer_tuned_v1"; h15tt_ds = h15tt_root / h15ttm["dataset"]["path"]
    h15tt_ok = h15tt_ds.is_file() and raw_hash(h15tt_ds) == h15ttm["dataset"]["sha256_raw"]
    add("h15_transformer_tuned_prerun_manifest_and_dataset", len(h15tt_bad) == 0 and h15tt_ok, f"text_files={len(h15ttm['text_files'])} bad={h15tt_bad} dataset_ok={h15tt_ok}")
    h15tt_arch = check_archive("h15_transformer_tuned_v1", exp / "h15_transformer_tuned_v1" / "archive_manifest.csv", h15tt_root)
    h15lm = json.loads((exp / "h15_lstm_v1" / "h15l_manifest.json").read_text(encoding="utf-8"))
    h15l_bad = [r for r, i in h15lm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15l_root = LIB / "ARC_AOS_h15_lstm_v1"; h15l_ds = h15l_root / h15lm["dataset"]["path"]
    h15l_ok = h15l_ds.is_file() and raw_hash(h15l_ds) == h15lm["dataset"]["sha256_raw"]
    add("h15_lstm_prerun_manifest_and_dataset", len(h15l_bad) == 0 and h15l_ok, f"text_files={len(h15lm['text_files'])} bad={h15l_bad} dataset_ok={h15l_ok}")
    h15l_arch = check_archive("h15_lstm_v1", exp / "h15_lstm_v1" / "archive_manifest.csv", h15l_root)
    h11langm = json.loads((exp / "h11_language_v1" / "h11lang_manifest.json").read_text(encoding="utf-8"))
    h11lang_bad = [r for r, i in h11langm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11lang_root = LIB / "ARC_AOS_h11_language_v1"; h11lang_ds = h11lang_root / h11langm["dataset"]["path"]
    h11lang_ok = h11lang_ds.is_file() and raw_hash(h11lang_ds) == h11langm["dataset"]["sha256_raw"]
    add("h11_language_prerun_manifest_and_dataset", len(h11lang_bad) == 0 and h11lang_ok, f"text_files={len(h11langm['text_files'])} bad={h11lang_bad} dataset_ok={h11lang_ok}")
    h11lang_arch = check_archive("h11_language_v1", exp / "h11_language_v1" / "archive_manifest.csv", h11lang_root)
    h03am = json.loads((exp / "h03_anomaly_plasticity_v1" / "h03a_manifest.json").read_text(encoding="utf-8"))
    h03a_bad = [r for r, i in h03am["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h03a_root = LIB / "ARC_AOS_h03_anomaly_plasticity_v1"; h03a_ds = h03a_root / h03am["dataset"]["path"]
    h03a_ok = h03a_ds.is_file() and raw_hash(h03a_ds) == h03am["dataset"]["sha256_raw"]
    add("h03_anomaly_prerun_manifest_and_dataset", len(h03a_bad) == 0 and h03a_ok, f"text_files={len(h03am['text_files'])} bad={h03a_bad} dataset_ok={h03a_ok}")
    h03a_arch = check_archive("h03_anomaly_plasticity_v1", exp / "h03_anomaly_plasticity_v1" / "archive_manifest.csv", h03a_root)
    h08bm = json.loads((exp / "h08_autonomous_basis_v2" / "h08b_manifest.json").read_text(encoding="utf-8"))
    h08b_bad = [r for r, i in h08bm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h08b_root = LIB / "ARC_AOS_h08_autonomous_basis_v2"; h08b_ds = h08b_root / h08bm["dataset"]["path"]
    h08b_ok = h08b_ds.is_file() and raw_hash(h08b_ds) == h08bm["dataset"]["sha256_raw"]
    add("h08_autonomous_basis_prerun_manifest_and_dataset", len(h08b_bad) == 0 and h08b_ok, f"text_files={len(h08bm['text_files'])} bad={h08b_bad} dataset_ok={h08b_ok}")
    h08b_arch = check_archive("h08_autonomous_basis_v2", exp / "h08_autonomous_basis_v2" / "archive_manifest.csv", h08b_root)
    h15xm = json.loads((exp / "h15_extra_arch_v1" / "h15x_manifest.json").read_text(encoding="utf-8"))
    h15x_bad = [r for r, i in h15xm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15x_root = LIB / "ARC_AOS_h15_extra_arch_v1"; h15x_ds = h15x_root / h15xm["dataset"]["path"]
    h15x_ok = h15x_ds.is_file() and raw_hash(h15x_ds) == h15xm["dataset"]["sha256_raw"]
    add("h15_extra_arch_prerun_manifest_and_dataset", len(h15x_bad) == 0 and h15x_ok, f"text_files={len(h15xm['text_files'])} bad={h15x_bad} dataset_ok={h15x_ok}")
    h15x_arch = check_archive("h15_extra_arch_v1", exp / "h15_extra_arch_v1" / "archive_manifest.csv", h15x_root)
    h10v2m = json.loads((exp / "h10_arc_jepa_v2" / "h10v2_manifest.json").read_text(encoding="utf-8"))
    h10v2_bad = [r for r, i in h10v2m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10v2_root = LIB / "ARC_AOS_h10_arc_jepa_v2"; h10v2_ds = h10v2_root / h10v2m["dataset"]["path"]
    h10v2_ok = h10v2_ds.is_file() and raw_hash(h10v2_ds) == h10v2m["dataset"]["sha256_raw"]
    add("h10_arc_jepa_v2_prerun_manifest_and_dataset", len(h10v2_bad) == 0 and h10v2_ok, f"text_files={len(h10v2m['text_files'])} bad={h10v2_bad} dataset_ok={h10v2_ok}")
    h10v2_arch = check_archive("h10_arc_jepa_v2", exp / "h10_arc_jepa_v2" / "archive_manifest.csv", h10v2_root)
    h11mm = json.loads((exp / "h11_markov_v1" / "h11m_manifest.json").read_text(encoding="utf-8"))
    h11m_bad = [r for r, i in h11mm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11m_root = LIB / "ARC_AOS_h11_markov_v1"; h11m_ds = h11m_root / h11mm["dataset"]["path"]
    h11m_ok = h11m_ds.is_file() and raw_hash(h11m_ds) == h11mm["dataset"]["sha256_raw"]
    add("h11_markov_prerun_manifest_and_dataset", len(h11m_bad) == 0 and h11m_ok, f"text_files={len(h11mm['text_files'])} bad={h11m_bad} dataset_ok={h11m_ok}")
    h11m_arch = check_archive("h11_markov_v1", exp / "h11_markov_v1" / "archive_manifest.csv", h11m_root)
    h15msm = json.loads((exp / "h15_multiscale_v1" / "h15ms_manifest.json").read_text(encoding="utf-8"))
    h15ms_bad = [r for r, i in h15msm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15ms_root = LIB / "ARC_AOS_h15_multiscale_v1"; h15ms_ds = h15ms_root / h15msm["dataset"]["path"]
    h15ms_ok = h15ms_ds.is_file() and raw_hash(h15ms_ds) == h15msm["dataset"]["sha256_raw"]
    add("h15_multiscale_prerun_manifest_and_dataset", len(h15ms_bad) == 0 and h15ms_ok, f"text_files={len(h15msm['text_files'])} bad={h15ms_bad} dataset_ok={h15ms_ok}")
    h15ms_arch = check_archive("h15_multiscale_v1", exp / "h15_multiscale_v1" / "archive_manifest.csv", h15ms_root)
    h11kvm = json.loads((exp / "h11_kv_comparison_v1" / "h11kv_manifest.json").read_text(encoding="utf-8"))
    h11kv_bad = [r for r, i in h11kvm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11kv_root = LIB / "ARC_AOS_h11_kv_comparison_v1"; h11kv_ds = h11kv_root / h11kvm["dataset"]["path"]
    h11kv_ok = h11kv_ds.is_file() and raw_hash(h11kv_ds) == h11kvm["dataset"]["sha256_raw"]
    add("h11_kv_comparison_prerun_manifest_and_dataset", len(h11kv_bad) == 0 and h11kv_ok, f"text_files={len(h11kvm['text_files'])} bad={h11kv_bad} dataset_ok={h11kv_ok}")
    h11kv_arch = check_archive("h11_kv_comparison_v1", exp / "h11_kv_comparison_v1" / "archive_manifest.csv", h11kv_root)
    h06sm = json.loads((exp / "h06_sharing_intervention_v1" / "h06s_manifest.json").read_text(encoding="utf-8"))
    h06s_bad = [r for r, i in h06sm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06s_root = LIB / "ARC_AOS_h06_sharing_intervention_v1"; h06s_ds = h06s_root / h06sm["dataset"]["path"]
    h06s_ok = h06s_ds.is_file() and raw_hash(h06s_ds) == h06sm["dataset"]["sha256_raw"]
    add("h06_sharing_intervention_prerun_manifest_and_dataset", len(h06s_bad) == 0 and h06s_ok, f"text_files={len(h06sm['text_files'])} bad={h06s_bad} dataset_ok={h06s_ok}")
    h06s_arch = check_archive("h06_sharing_intervention_v1", exp / "h06_sharing_intervention_v1" / "archive_manifest.csv", h06s_root)
    h11am = json.loads((exp / "h11_assoc_kv_v1" / "h11a_manifest.json").read_text(encoding="utf-8"))
    h11a_bad = [r for r, i in h11am["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11a_root = LIB / "ARC_AOS_h11_assoc_kv_v1"; h11a_ds = h11a_root / h11am["dataset"]["path"]
    h11a_ok = h11a_ds.is_file() and raw_hash(h11a_ds) == h11am["dataset"]["sha256_raw"]
    add("h11_assoc_kv_prerun_manifest_and_dataset", len(h11a_bad) == 0 and h11a_ok, f"text_files={len(h11am['text_files'])} bad={h11a_bad} dataset_ok={h11a_ok}")
    h11a_arch = check_archive("h11_assoc_kv_v1", exp / "h11_assoc_kv_v1" / "archive_manifest.csv", h11a_root)
    h15tmm = json.loads((exp / "h15_tuned_multiarch_v1" / "h15tm_manifest.json").read_text(encoding="utf-8"))
    h15tm_bad = [r for r, i in h15tmm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15tm_root = LIB / "ARC_AOS_h15_tuned_multiarch_v1"; h15tm_ds = h15tm_root / h15tmm["dataset"]["path"]
    h15tm_ok = h15tm_ds.is_file() and raw_hash(h15tm_ds) == h15tmm["dataset"]["sha256_raw"]
    add("h15_tuned_multiarch_prerun_manifest_and_dataset", len(h15tm_bad) == 0 and h15tm_ok, f"text_files={len(h15tmm['text_files'])} bad={h15tm_bad} dataset_ok={h15tm_ok}")
    h15tm_arch = check_archive("h15_tuned_multiarch_v1", exp / "h15_tuned_multiarch_v1" / "archive_manifest.csv", h15tm_root)
    h15ttfm = json.loads((exp / "h15_tuned_transformer_v1" / "h15ttf_manifest.json").read_text(encoding="utf-8"))
    h15ttf_bad = [r for r, i in h15ttfm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15ttf_root = LIB / "ARC_AOS_h15_tuned_transformer_v1"; h15ttf_ds = h15ttf_root / h15ttfm["dataset"]["path"]
    h15ttf_ok = h15ttf_ds.is_file() and raw_hash(h15ttf_ds) == h15ttfm["dataset"]["sha256_raw"]
    add("h15_tuned_transformer_prerun_manifest_and_dataset", len(h15ttf_bad) == 0 and h15ttf_ok, f"text_files={len(h15ttfm['text_files'])} bad={h15ttf_bad} dataset_ok={h15ttf_ok}")
    h15ttf_arch = check_archive("h15_tuned_transformer_v1", exp / "h15_tuned_transformer_v1" / "archive_manifest.csv", h15ttf_root)
    h11agm = json.loads((exp / "h11_agreement_v1" / "h11ag_manifest.json").read_text(encoding="utf-8"))
    h11ag_bad = [r for r, i in h11agm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11ag_root = LIB / "ARC_AOS_h11_agreement_v1"; h11ag_ds = h11ag_root / h11agm["dataset"]["path"]
    h11ag_ok = h11ag_ds.is_file() and raw_hash(h11ag_ds) == h11agm["dataset"]["sha256_raw"]
    add("h11_agreement_prerun_manifest_and_dataset", len(h11ag_bad) == 0 and h11ag_ok, f"text_files={len(h11agm['text_files'])} bad={h11ag_bad} dataset_ok={h11ag_ok}")
    h11ag_arch = check_archive("h11_agreement_v1", exp / "h11_agreement_v1" / "archive_manifest.csv", h11ag_root)
    h15tsrm = json.loads((exp / "h15_tuned_ssm_rwkv_v1" / "h15tsr_manifest.json").read_text(encoding="utf-8"))
    h15tsr_bad = [r for r, i in h15tsrm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15tsr_root = LIB / "ARC_AOS_h15_tuned_ssm_rwkv_v1"; h15tsr_ds = h15tsr_root / h15tsrm["dataset"]["path"]
    h15tsr_ok = h15tsr_ds.is_file() and raw_hash(h15tsr_ds) == h15tsrm["dataset"]["sha256_raw"]
    add("h15_tuned_ssm_rwkv_prerun_manifest_and_dataset", len(h15tsr_bad) == 0 and h15tsr_ok, f"text_files={len(h15tsrm['text_files'])} bad={h15tsr_bad} dataset_ok={h15tsr_ok}")
    h15tsr_arch = check_archive("h15_tuned_ssm_rwkv_v1", exp / "h15_tuned_ssm_rwkv_v1" / "archive_manifest.csv", h15tsr_root)
    h06msm = json.loads((exp / "h06_multitask_sharing_v1" / "h06ms_manifest.json").read_text(encoding="utf-8"))
    h06ms_bad = [r for r, i in h06msm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06ms_root = LIB / "ARC_AOS_h06_multitask_sharing_v1"; h06ms_ds = h06ms_root / h06msm["dataset"]["path"]
    h06ms_ok = h06ms_ds.is_file() and raw_hash(h06ms_ds) == h06msm["dataset"]["sha256_raw"]
    add("h06_multitask_sharing_prerun_manifest_and_dataset", len(h06ms_bad) == 0 and h06ms_ok, f"text_files={len(h06msm['text_files'])} bad={h06ms_bad} dataset_ok={h06ms_ok}")
    h06ms_arch = check_archive("h06_multitask_sharing_v1", exp / "h06_multitask_sharing_v1" / "archive_manifest.csv", h06ms_root)
    h10r3m = json.loads((exp / "h10_rule_consistency_v3" / "h10r3_manifest.json").read_text(encoding="utf-8"))
    h10r3_bad = [r for r, i in h10r3m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10r3_root = LIB / "ARC_AOS_h10_rule_consistency_v3"; h10r3_ds = h10r3_root / h10r3m["dataset"]["path"]
    h10r3_ok = h10r3_ds.is_file() and raw_hash(h10r3_ds) == h10r3m["dataset"]["sha256_raw"]
    add("h10_rule_consistency_prerun_manifest_and_dataset", len(h10r3_bad) == 0 and h10r3_ok, f"text_files={len(h10r3m['text_files'])} bad={h10r3_bad} dataset_ok={h10r3_ok}")
    h10r3_arch = check_archive("h10_rule_consistency_v3", exp / "h10_rule_consistency_v3" / "archive_manifest.csv", h10r3_root)
    h11grm = json.loads((exp / "h11_grammar_v1" / "h11gr_manifest.json").read_text(encoding="utf-8"))
    h11gr_bad = [r for r, i in h11grm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11gr_root = LIB / "ARC_AOS_h11_grammar_v1"; h11gr_ds = h11gr_root / h11grm["dataset"]["path"]
    h11gr_ok = h11gr_ds.is_file() and raw_hash(h11gr_ds) == h11grm["dataset"]["sha256_raw"]
    add("h11_grammar_prerun_manifest_and_dataset", len(h11gr_bad) == 0 and h11gr_ok, f"text_files={len(h11grm['text_files'])} bad={h11gr_bad} dataset_ok={h11gr_ok}")
    h11gr_arch = check_archive("h11_grammar_v1", exp / "h11_grammar_v1" / "archive_manifest.csv", h11gr_root)
    h15lscm = json.loads((exp / "h15_tuned_lstm_scaling_v1" / "h15lsc_manifest.json").read_text(encoding="utf-8"))
    h15lsc_bad = [r for r, i in h15lscm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15lsc_root = LIB / "ARC_AOS_h15_tuned_lstm_scaling_v1"; h15lsc_ds = h15lsc_root / h15lscm["dataset"]["path"]
    h15lsc_ok = h15lsc_ds.is_file() and raw_hash(h15lsc_ds) == h15lscm["dataset"]["sha256_raw"]
    add("h15_tuned_lstm_scaling_prerun_manifest_and_dataset", len(h15lsc_bad) == 0 and h15lsc_ok, f"text_files={len(h15lscm['text_files'])} bad={h15lsc_bad} dataset_ok={h15lsc_ok}")
    h15lsc_arch = check_archive("h15_tuned_lstm_scaling_v1", exp / "h15_tuned_lstm_scaling_v1" / "archive_manifest.csv", h15lsc_root)
    h11stm = json.loads((exp / "h11_story_qa_v1" / "h11st_manifest.json").read_text(encoding="utf-8"))
    h11st_bad = [r for r, i in h11stm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11st_root = LIB / "ARC_AOS_h11_story_qa_v1"; h11st_ds = h11st_root / h11stm["dataset"]["path"]
    h11st_ok = h11st_ds.is_file() and raw_hash(h11st_ds) == h11stm["dataset"]["sha256_raw"]
    add("h11_story_qa_prerun_manifest_and_dataset", len(h11st_bad) == 0 and h11st_ok, f"text_files={len(h11stm['text_files'])} bad={h11st_bad} dataset_ok={h11st_ok}")
    h11st_arch = check_archive("h11_story_qa_v1", exp / "h11_story_qa_v1" / "archive_manifest.csv", h11st_root)
    h11sq2m = json.loads((exp / "h11_story_qa_v2" / "h11sq2_manifest.json").read_text(encoding="utf-8"))
    h11sq2_bad = [r for r, i in h11sq2m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11sq2_root = LIB / "ARC_AOS_h11_story_qa_v2"; h11sq2_ds = h11sq2_root / h11sq2m["dataset"]["path"]
    h11sq2_ok = h11sq2_ds.is_file() and raw_hash(h11sq2_ds) == h11sq2m["dataset"]["sha256_raw"]
    add("h11_story_qa_v2_prerun_manifest_and_dataset", len(h11sq2_bad) == 0 and h11sq2_ok, f"text_files={len(h11sq2m['text_files'])} bad={h11sq2_bad} dataset_ok={h11sq2_ok}")
    h11sq2_arch = check_archive("h11_story_qa_v2", exp / "h11_story_qa_v2" / "archive_manifest.csv", h11sq2_root)
    h10rotm = json.loads((exp / "h10_rotation_rule_v4" / "h10rot_manifest.json").read_text(encoding="utf-8"))
    h10rot_bad = [r for r, i in h10rotm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10rot_root = LIB / "ARC_AOS_h10_rotation_rule_v4"; h10rot_ds = h10rot_root / h10rotm["dataset"]["path"]
    h10rot_ok = h10rot_ds.is_file() and raw_hash(h10rot_ds) == h10rotm["dataset"]["sha256_raw"]
    add("h10_rotation_rule_prerun_manifest_and_dataset", len(h10rot_bad) == 0 and h10rot_ok, f"text_files={len(h10rotm['text_files'])} bad={h10rot_bad} dataset_ok={h10rot_ok}")
    h10rot_arch = check_archive("h10_rotation_rule_v4", exp / "h10_rotation_rule_v4" / "archive_manifest.csv", h10rot_root)
    h06psm = json.loads((exp / "h06_partial_sharing_v2" / "h06ps_manifest.json").read_text(encoding="utf-8"))
    h06ps_bad = [r for r, i in h06psm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06ps_root = LIB / "ARC_AOS_h06_partial_sharing_v2"; h06ps_ds = h06ps_root / h06psm["dataset"]["path"]
    h06ps_ok = h06ps_ds.is_file() and raw_hash(h06ps_ds) == h06psm["dataset"]["sha256_raw"]
    add("h06_partial_sharing_prerun_manifest_and_dataset", len(h06ps_bad) == 0 and h06ps_ok, f"text_files={len(h06psm['text_files'])} bad={h06ps_bad} dataset_ok={h06ps_ok}")
    h06ps_arch = check_archive("h06_partial_sharing_v2", exp / "h06_partial_sharing_v2" / "archive_manifest.csv", h06ps_root)
    h15tfsm = json.loads((exp / "h15_tuned_transformer_scaling_v2" / "h15tfs_manifest.json").read_text(encoding="utf-8"))
    h15tfs_bad = [r for r, i in h15tfsm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15tfs_root = LIB / "ARC_AOS_h15_tuned_transformer_scaling_v2"; h15tfs_ds = h15tfs_root / h15tfsm["dataset"]["path"]
    h15tfs_ok = h15tfs_ds.is_file() and raw_hash(h15tfs_ds) == h15tfsm["dataset"]["sha256_raw"]
    add("h15_tuned_transformer_scaling_prerun_manifest_and_dataset", len(h15tfs_bad) == 0 and h15tfs_ok, f"text_files={len(h15tfsm['text_files'])} bad={h15tfs_bad} dataset_ok={h15tfs_ok}")
    h15tfs_arch = check_archive("h15_tuned_transformer_scaling_v2", exp / "h15_tuned_transformer_scaling_v2" / "archive_manifest.csv", h15tfs_root)
    h08dm = json.loads((exp / "h08_autonomous_basis_v4" / "h08d_manifest.json").read_text(encoding="utf-8"))
    h08d_bad = [r for r, i in h08dm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h08d_root = LIB / "ARC_AOS_h08_autonomous_basis_v4"; h08d_ds = h08d_root / h08dm["dataset"]["path"]
    h08d_ok = h08d_ds.is_file() and raw_hash(h08d_ds) == h08dm["dataset"]["sha256_raw"]
    add("h08_autonomous_basis_v4_prerun_manifest_and_dataset", len(h08d_bad) == 0 and h08d_ok, f"text_files={len(h08dm['text_files'])} bad={h08d_bad} dataset_ok={h08d_ok}")
    h08d_arch = check_archive("h08_autonomous_basis_v4", exp / "h08_autonomous_basis_v4" / "archive_manifest.csv", h08d_root)
    h10refm = json.loads((exp / "h10_reflection_rule_v5" / "h10ref_manifest.json").read_text(encoding="utf-8"))
    h10ref_bad = [r for r, i in h10refm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10ref_root = LIB / "ARC_AOS_h10_reflection_rule_v5"; h10ref_ds = h10ref_root / h10refm["dataset"]["path"]
    h10ref_ok = h10ref_ds.is_file() and raw_hash(h10ref_ds) == h10refm["dataset"]["sha256_raw"]
    add("h10_reflection_rule_prerun_manifest_and_dataset", len(h10ref_bad) == 0 and h10ref_ok, f"text_files={len(h10refm['text_files'])} bad={h10ref_bad} dataset_ok={h10ref_ok}")
    h10ref_arch = check_archive("h10_reflection_rule_v5", exp / "h10_reflection_rule_v5" / "archive_manifest.csv", h10ref_root)
    rlrp_m = json.loads((exp / "rl_reward_provision_v1" / "rlrp_manifest.json").read_text(encoding="utf-8"))
    rlrp_bad = [r for r, i in rlrp_m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    rlrp_root = LIB / "ARC_AOS_rl_reward_provision_v1"; rlrp_ds = rlrp_root / rlrp_m["dataset"]["path"]
    rlrp_ok = rlrp_ds.is_file() and raw_hash(rlrp_ds) == rlrp_m["dataset"]["sha256_raw"]
    add("rl_reward_provision_prerun_manifest_and_dataset", len(rlrp_bad) == 0 and rlrp_ok, f"text_files={len(rlrp_m['text_files'])} bad={rlrp_bad} dataset_ok={rlrp_ok}")
    rlrp_arch = check_archive("rl_reward_provision_v1", exp / "rl_reward_provision_v1" / "archive_manifest.csv", rlrp_root)
    h11srlm = json.loads((exp / "h11_story_rl_v1" / "h11srl_manifest.json").read_text(encoding="utf-8"))
    h11srl_bad = [r for r, i in h11srlm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11srl_root = LIB / "ARC_AOS_h11_story_rl_v1"; h11srl_ds = h11srl_root / h11srlm["dataset"]["path"]
    h11srl_ok = h11srl_ds.is_file() and raw_hash(h11srl_ds) == h11srlm["dataset"]["sha256_raw"]
    add("h11_story_rl_prerun_manifest_and_dataset", len(h11srl_bad) == 0 and h11srl_ok, f"text_files={len(h11srlm['text_files'])} bad={h11srl_bad} dataset_ok={h11srl_ok}")
    h11srl_arch = check_archive("h11_story_rl_v1", exp / "h11_story_rl_v1" / "archive_manifest.csv", h11srl_root)
    rlrp2m = json.loads((exp / "rl_reward_provision_v2" / "rlrp2_manifest.json").read_text(encoding="utf-8"))
    rlrp2_bad = [r for r, i in rlrp2m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    rlrp2_root = LIB / "ARC_AOS_rl_reward_provision_v2"; rlrp2_ds = rlrp2_root / rlrp2m["dataset"]["path"]
    rlrp2_ok = rlrp2_ds.is_file() and raw_hash(rlrp2_ds) == rlrp2m["dataset"]["sha256_raw"]
    add("rl_reward_provision_v2_prerun_manifest_and_dataset", len(rlrp2_bad) == 0 and rlrp2_ok, f"text_files={len(rlrp2m['text_files'])} bad={rlrp2_bad} dataset_ok={rlrp2_ok}")
    rlrp2_arch = check_archive("rl_reward_provision_v2", exp / "rl_reward_provision_v2" / "archive_manifest.csv", rlrp2_root)
    h06rlm = json.loads((exp / "h06_rl_task_scheduling_v1" / "h06rl_manifest.json").read_text(encoding="utf-8"))
    h06rl_bad = [r for r, i in h06rlm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rl_root = LIB / "ARC_AOS_h06_rl_task_scheduling_v1"; h06rl_ds = h06rl_root / h06rlm["dataset"]["path"]
    h06rl_ok = h06rl_ds.is_file() and raw_hash(h06rl_ds) == h06rlm["dataset"]["sha256_raw"]
    add("h06_rl_task_scheduling_prerun_manifest_and_dataset", len(h06rl_bad) == 0 and h06rl_ok, f"text_files={len(h06rlm['text_files'])} bad={h06rl_bad} dataset_ok={h06rl_ok}")
    h06rl_arch = check_archive("h06_rl_task_scheduling_v1", exp / "h06_rl_task_scheduling_v1" / "archive_manifest.csv", h06rl_root)
    h08rlm = json.loads((exp / "h08_rl_basis_transfer_v5" / "h08rl_manifest.json").read_text(encoding="utf-8"))
    h08rl_bad = [r for r, i in h08rlm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h08rl_root = LIB / "ARC_AOS_h08_rl_basis_transfer_v5"; h08rl_ds = h08rl_root / h08rlm["dataset"]["path"]
    h08rl_ok = h08rl_ds.is_file() and raw_hash(h08rl_ds) == h08rlm["dataset"]["sha256_raw"]
    add("h08_rl_basis_transfer_prerun_manifest_and_dataset", len(h08rl_bad) == 0 and h08rl_ok, f"text_files={len(h08rlm['text_files'])} bad={h08rl_bad} dataset_ok={h08rl_ok}")
    h08rl_arch = check_archive("h08_rl_basis_transfer_v5", exp / "h08_rl_basis_transfer_v5" / "archive_manifest.csv", h08rl_root)
    h15gscm = json.loads((exp / "h15_tuned_gru_scaling_v1" / "h15gsc_manifest.json").read_text(encoding="utf-8"))
    h15gsc_bad = [r for r, i in h15gscm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15gsc_root = LIB / "ARC_AOS_h15_tuned_gru_scaling_v1"; h15gsc_ds = h15gsc_root / h15gscm["dataset"]["path"]
    h15gsc_ok = h15gsc_ds.is_file() and raw_hash(h15gsc_ds) == h15gscm["dataset"]["sha256_raw"]
    add("h15_tuned_gru_scaling_prerun_manifest_and_dataset", len(h15gsc_bad) == 0 and h15gsc_ok, f"text_files={len(h15gscm['text_files'])} bad={h15gsc_bad} dataset_ok={h15gsc_ok}")
    h15gsc_arch = check_archive("h15_tuned_gru_scaling_v1", exp / "h15_tuned_gru_scaling_v1" / "archive_manifest.csv", h15gsc_root)
    h11relm = json.loads((exp / "h11_twohop_relqa_v1" / "h11rel_manifest.json").read_text(encoding="utf-8"))
    h11rel_bad = [r for r, i in h11relm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11rel_root = LIB / "ARC_AOS_h11_twohop_relqa_v1"; h11rel_ds = h11rel_root / h11relm["dataset"]["path"]
    h11rel_ok = h11rel_ds.is_file() and raw_hash(h11rel_ds) == h11relm["dataset"]["sha256_raw"]
    add("h11_twohop_relqa_prerun_manifest_and_dataset", len(h11rel_bad) == 0 and h11rel_ok, f"text_files={len(h11relm['text_files'])} bad={h11rel_bad} dataset_ok={h11rel_ok}")
    h11rel_arch = check_archive("h11_twohop_relqa_v1", exp / "h11_twohop_relqa_v1" / "archive_manifest.csv", h11rel_root)
    h17fm = json.loads((exp / "r17_function_count_scaling_v1" / "h17f_manifest.json").read_text(encoding="utf-8"))
    h17f_bad = [r for r, i in h17fm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h17f_root = LIB / "ARC_AOS_r17_function_count_scaling_v1"; h17f_ds = h17f_root / h17fm["dataset"]["path"]
    h17f_ok = h17f_ds.is_file() and raw_hash(h17f_ds) == h17fm["dataset"]["sha256_raw"]
    add("r17_function_count_scaling_prerun_manifest_and_dataset", len(h17f_bad) == 0 and h17f_ok, f"text_files={len(h17fm['text_files'])} bad={h17f_bad} dataset_ok={h17f_ok}")
    h17f_arch = check_archive("r17_function_count_scaling_v1", exp / "r17_function_count_scaling_v1" / "archive_manifest.csv", h17f_root)
    h17mm = json.loads((exp / "r17_multiarch_function_scaling_v1" / "h17m_manifest.json").read_text(encoding="utf-8"))
    h17m_bad = [r for r, i in h17mm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h17m_root = LIB / "ARC_AOS_r17_multiarch_function_scaling_v1"; h17m_ds = h17m_root / h17mm["dataset"]["path"]
    h17m_ok = h17m_ds.is_file() and raw_hash(h17m_ds) == h17mm["dataset"]["sha256_raw"]
    add("r17_multiarch_function_scaling_prerun_manifest_and_dataset", len(h17m_bad) == 0 and h17m_ok, f"text_files={len(h17mm['text_files'])} bad={h17m_bad} dataset_ok={h17m_ok}")
    h17m_arch = check_archive("r17_multiarch_function_scaling_v1", exp / "r17_multiarch_function_scaling_v1" / "archive_manifest.csv", h17m_root)
    h11rcm = json.loads((exp / "h11_twohop_relqa_curriculum_v2" / "h11rc_manifest.json").read_text(encoding="utf-8"))
    h11rc_bad = [r for r, i in h11rcm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11rc_root = LIB / "ARC_AOS_h11_twohop_relqa_curriculum_v2"; h11rc_ds = h11rc_root / h11rcm["dataset"]["path"]
    h11rc_ok = h11rc_ds.is_file() and raw_hash(h11rc_ds) == h11rcm["dataset"]["sha256_raw"]
    add("h11_twohop_relqa_curriculum_prerun_manifest_and_dataset", len(h11rc_bad) == 0 and h11rc_ok, f"text_files={len(h11rcm['text_files'])} bad={h11rc_bad} dataset_ok={h11rc_ok}")
    h11rc_arch = check_archive("h11_twohop_relqa_curriculum_v2", exp / "h11_twohop_relqa_curriculum_v2" / "archive_manifest.csv", h11rc_root)
    h10rlm = json.loads((exp / "h10_rl_rotation_rule_v6" / "h10rl_manifest.json").read_text(encoding="utf-8"))
    h10rl_bad = [r for r, i in h10rlm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10rl_root = LIB / "ARC_AOS_h10_rl_rotation_rule_v6"; h10rl_ds = h10rl_root / h10rlm["dataset"]["path"]
    h10rl_ok = h10rl_ds.is_file() and raw_hash(h10rl_ds) == h10rlm["dataset"]["sha256_raw"]
    add("h10_rl_rotation_rule_prerun_manifest_and_dataset", len(h10rl_bad) == 0 and h10rl_ok, f"text_files={len(h10rlm['text_files'])} bad={h10rl_bad} dataset_ok={h10rl_ok}")
    h10rl_arch = check_archive("h10_rl_rotation_rule_v6", exp / "h10_rl_rotation_rule_v6" / "archive_manifest.csv", h10rl_root)
    h06rlmm = json.loads((exp / "h06_rl_movement_scheduling_v1" / "h06rlm_manifest.json").read_text(encoding="utf-8"))
    h06rlm_bad = [r for r, i in h06rlmm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rlm_root = LIB / "ARC_AOS_h06_rl_movement_scheduling_v1"; h06rlm_ds = h06rlm_root / h06rlmm["dataset"]["path"]
    h06rlm_ok = h06rlm_ds.is_file() and raw_hash(h06rlm_ds) == h06rlmm["dataset"]["sha256_raw"]
    add("h06_rl_movement_scheduling_prerun_manifest_and_dataset", len(h06rlm_bad) == 0 and h06rlm_ok, f"text_files={len(h06rlmm['text_files'])} bad={h06rlm_bad} dataset_ok={h06rlm_ok}")
    h06rlm_arch = check_archive("h06_rl_movement_scheduling_v1", exp / "h06_rl_movement_scheduling_v1" / "archive_manifest.csv", h06rlm_root)
    h06rrm = json.loads((exp / "h06_rl_rehearsal_scheduling_v1" / "h06rr_manifest.json").read_text(encoding="utf-8"))
    h06rr_bad = [r for r, i in h06rrm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rr_root = LIB / "ARC_AOS_h06_rl_rehearsal_scheduling_v1"; h06rr_ds = h06rr_root / h06rrm["dataset"]["path"]
    h06rr_ok = h06rr_ds.is_file() and raw_hash(h06rr_ds) == h06rrm["dataset"]["sha256_raw"]
    add("h06_rl_rehearsal_scheduling_prerun_manifest_and_dataset", len(h06rr_bad) == 0 and h06rr_ok, f"text_files={len(h06rrm['text_files'])} bad={h06rr_bad} dataset_ok={h06rr_ok}")
    h06rr_arch = check_archive("h06_rl_rehearsal_scheduling_v1", exp / "h06_rl_rehearsal_scheduling_v1" / "archive_manifest.csv", h06rr_root)
    h11cotm = json.loads((exp / "h11_relqa_cot_rl_v1" / "h11cot_manifest.json").read_text(encoding="utf-8"))
    h11cot_bad = [r for r, i in h11cotm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11cot_root = LIB / "ARC_AOS_h11_relqa_cot_rl_v1"; h11cot_ds = h11cot_root / h11cotm["dataset"]["path"]
    h11cot_ok = h11cot_ds.is_file() and raw_hash(h11cot_ds) == h11cotm["dataset"]["sha256_raw"]
    add("h11_relqa_cot_rl_prerun_manifest_and_dataset", len(h11cot_bad) == 0 and h11cot_ok, f"text_files={len(h11cotm['text_files'])} bad={h11cot_bad} dataset_ok={h11cot_ok}")
    h11cot_arch = check_archive("h11_relqa_cot_rl_v1", exp / "h11_relqa_cot_rl_v1" / "archive_manifest.csv", h11cot_root)
    h11mctm = json.loads((exp / "h11_relqa_mixed_cot_rl_v2" / "h11mct_manifest.json").read_text(encoding="utf-8"))
    h11mct_bad = [r for r, i in h11mctm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11mct_root = LIB / "ARC_AOS_h11_relqa_mixed_cot_rl_v2"; h11mct_ds = h11mct_root / h11mctm["dataset"]["path"]
    h11mct_ok = h11mct_ds.is_file() and raw_hash(h11mct_ds) == h11mctm["dataset"]["sha256_raw"]
    add("h11_relqa_mixed_cot_rl_prerun_manifest_and_dataset", len(h11mct_bad) == 0 and h11mct_ok, f"text_files={len(h11mctm['text_files'])} bad={h11mct_bad} dataset_ok={h11mct_ok}")
    h11mct_arch = check_archive("h11_relqa_mixed_cot_rl_v2", exp / "h11_relqa_mixed_cot_rl_v2" / "archive_manifest.csv", h11mct_root)
    h10d4m = json.loads((exp / "h10_d4_rl_rule_scheduling_v1" / "h10d4_manifest.json").read_text(encoding="utf-8"))
    h10d4_bad = [r for r, i in h10d4m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10d4_root = LIB / "ARC_AOS_h10_d4_rl_rule_scheduling_v1"; h10d4_ds = h10d4_root / h10d4m["dataset"]["path"]
    h10d4_ok = h10d4_ds.is_file() and raw_hash(h10d4_ds) == h10d4m["dataset"]["sha256_raw"]
    add("h10_d4_rl_rule_prerun_manifest_and_dataset", len(h10d4_bad) == 0 and h10d4_ok, f"text_files={len(h10d4m['text_files'])} bad={h10d4_bad} dataset_ok={h10d4_ok}")
    h10d4_arch = check_archive("h10_d4_rl_rule_scheduling_v1", exp / "h10_d4_rl_rule_scheduling_v1" / "archive_manifest.csv", h10d4_root)
    r12v3m = json.loads((exp / "r12_cumulative_circuit_reuse_v3" / "r12v3_manifest.json").read_text(encoding="utf-8"))
    r12v3_bad = [r for r, i in r12v3m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    r12v3_root = LIB / "ARC_AOS_r12_cumulative_circuit_reuse_v3"; r12v3_ds = r12v3_root / r12v3m["dataset"]["path"]
    r12v3_ok = r12v3_ds.is_file() and raw_hash(r12v3_ds) == r12v3m["dataset"]["sha256_raw"]
    add("r12_cumulative_circuit_reuse_prerun_manifest_and_dataset", len(r12v3_bad) == 0 and r12v3_ok, f"text_files={len(r12v3m['text_files'])} bad={r12v3_bad} dataset_ok={r12v3_ok}")
    r12v3_arch = check_archive("r12_cumulative_circuit_reuse_v3", exp / "r12_cumulative_circuit_reuse_v3" / "archive_manifest.csv", r12v3_root)
    h15lmm = json.loads((exp / "h15_large_multiarch_scaling_v1" / "h15lm_manifest.json").read_text(encoding="utf-8"))
    h15lm_bad = [r for r, i in h15lmm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h15lm_root = LIB / "ARC_AOS_h15_large_multiarch_scaling_v1"; h15lm_ds = h15lm_root / h15lmm["dataset"]["path"]
    h15lm_ok = h15lm_ds.is_file() and raw_hash(h15lm_ds) == h15lmm["dataset"]["sha256_raw"]
    add("h15_large_multiarch_scaling_prerun_manifest_and_dataset", len(h15lm_bad) == 0 and h15lm_ok, f"text_files={len(h15lmm['text_files'])} bad={h15lm_bad} dataset_ok={h15lm_ok}")
    h15lm_arch = check_archive("h15_large_multiarch_scaling_v1", exp / "h15_large_multiarch_scaling_v1" / "archive_manifest.csv", h15lm_root)
    h08bsm = json.loads((exp / "h08_rl_basis_selection_v6" / "h08bs_manifest.json").read_text(encoding="utf-8"))
    h08bs_bad = [r for r, i in h08bsm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h08bs_root = LIB / "ARC_AOS_h08_rl_basis_selection_v6"; h08bs_ds = h08bs_root / h08bsm["dataset"]["path"]
    h08bs_ok = h08bs_ds.is_file() and raw_hash(h08bs_ds) == h08bsm["dataset"]["sha256_raw"]
    add("h08_rl_basis_selection_prerun_manifest_and_dataset", len(h08bs_bad) == 0 and h08bs_ok, f"text_files={len(h08bsm['text_files'])} bad={h08bs_bad} dataset_ok={h08bs_ok}")
    h08bs_arch = check_archive("h08_rl_basis_selection_v6", exp / "h08_rl_basis_selection_v6" / "archive_manifest.csv", h08bs_root)
    h11actm = json.loads((exp / "h11_relqa_anneal_cot_rl_v3" / "h11act_manifest.json").read_text(encoding="utf-8"))
    h11act_bad = [r for r, i in h11actm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h11act_root = LIB / "ARC_AOS_h11_relqa_anneal_cot_rl_v3"; h11act_ds = h11act_root / h11actm["dataset"]["path"]
    h11act_ok = h11act_ds.is_file() and raw_hash(h11act_ds) == h11actm["dataset"]["sha256_raw"]
    add("h11_relqa_anneal_cot_rl_prerun_manifest_and_dataset", len(h11act_bad) == 0 and h11act_ok, f"text_files={len(h11actm['text_files'])} bad={h11act_bad} dataset_ok={h11act_ok}")
    h11act_arch = check_archive("h11_relqa_anneal_cot_rl_v3", exp / "h11_relqa_anneal_cot_rl_v3" / "archive_manifest.csv", h11act_root)
    h10d4jm = json.loads((exp / "h10_d4_jepa_rl_rule_v2" / "h10d4j_manifest.json").read_text(encoding="utf-8"))
    h10d4j_bad = [r for r, i in h10d4jm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h10d4j_root = LIB / "ARC_AOS_h10_d4_jepa_rl_rule_v2"; h10d4j_ds = h10d4j_root / h10d4jm["dataset"]["path"]
    h10d4j_ok = h10d4j_ds.is_file() and raw_hash(h10d4j_ds) == h10d4jm["dataset"]["sha256_raw"]
    add("h10_d4_jepa_rl_rule_prerun_manifest_and_dataset", len(h10d4j_bad) == 0 and h10d4j_ok, f"text_files={len(h10d4jm['text_files'])} bad={h10d4j_bad} dataset_ok={h10d4j_ok}")
    h10d4j_arch = check_archive("h10_d4_jepa_rl_rule_v2", exp / "h10_d4_jepa_rl_rule_v2" / "archive_manifest.csv", h10d4j_root)
    h16scm = json.loads((exp / "h16_sync_coupled_v1" / "h16sc_manifest.json").read_text(encoding="utf-8"))
    h16sc_bad = [r for r, i in h16scm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16sc_root = LIB / "ARC_AOS_h16_sync_coupled_v1"; h16sc_ds = h16sc_root / h16scm["dataset"]["path"]
    h16sc_ok = h16sc_ds.is_file() and raw_hash(h16sc_ds) == h16scm["dataset"]["sha256_raw"]
    add("h16_sync_coupled_prerun_manifest_and_dataset", len(h16sc_bad) == 0 and h16sc_ok, f"text_files={len(h16scm['text_files'])} bad={h16sc_bad} dataset_ok={h16sc_ok}")
    h16sc_arch = check_archive("h16_sync_coupled_v1", exp / "h16_sync_coupled_v1" / "archive_manifest.csv", h16sc_root)
    h16v2m = json.loads((exp / "h16_sync_coupled_v2" / "h16v2_manifest.json").read_text(encoding="utf-8"))
    h16v2_bad = [r for r, i in h16v2m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v2_root = LIB / "ARC_AOS_h16_sync_coupled_v2"; h16v2_ds = h16v2_root / h16v2m["dataset"]["path"]
    h16v2_ok = h16v2_ds.is_file() and raw_hash(h16v2_ds) == h16v2m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v2_prerun_manifest_and_dataset", len(h16v2_bad) == 0 and h16v2_ok, f"text_files={len(h16v2m['text_files'])} bad={h16v2_bad} dataset_ok={h16v2_ok}")
    h16v2_arch = check_archive("h16_sync_coupled_v2", exp / "h16_sync_coupled_v2" / "archive_manifest.csv", h16v2_root)
    h06rplm = json.loads((exp / "h06_rl_replay_scheduling_v1" / "h06rpl_manifest.json").read_text(encoding="utf-8"))
    h06rpl_bad = [r for r, i in h06rplm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rpl_root = LIB / "ARC_AOS_h06_rl_replay_scheduling_v1"; h06rpl_ds = h06rpl_root / h06rplm["dataset"]["path"]
    h06rpl_ok = h06rpl_ds.is_file() and raw_hash(h06rpl_ds) == h06rplm["dataset"]["sha256_raw"]
    add("h06_rl_replay_scheduling_prerun_manifest_and_dataset", len(h06rpl_bad) == 0 and h06rpl_ok, f"text_files={len(h06rplm['text_files'])} bad={h06rpl_bad} dataset_ok={h06rpl_ok}")
    h06rpl_arch = check_archive("h06_rl_replay_scheduling_v1", exp / "h06_rl_replay_scheduling_v1" / "archive_manifest.csv", h06rpl_root)
    h16v3m = json.loads((exp / "h16_sync_coupled_v3" / "h16v3_manifest.json").read_text(encoding="utf-8"))
    h16v3_bad = [r for r, i in h16v3m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v3_root = LIB / "ARC_AOS_h16_sync_coupled_v3"; h16v3_ds = h16v3_root / h16v3m["dataset"]["path"]
    h16v3_ok = h16v3_ds.is_file() and raw_hash(h16v3_ds) == h16v3m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v3_prerun_manifest_and_dataset", len(h16v3_bad) == 0 and h16v3_ok, f"text_files={len(h16v3m['text_files'])} bad={h16v3_bad} dataset_ok={h16v3_ok}")
    h16v3_arch = check_archive("h16_sync_coupled_v3", exp / "h16_sync_coupled_v3" / "archive_manifest.csv", h16v3_root)
    h16v4m = json.loads((exp / "h16_sync_coupled_v4" / "h16v4_manifest.json").read_text(encoding="utf-8"))
    h16v4_bad = [r for r, i in h16v4m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v4_root = LIB / "ARC_AOS_h16_sync_coupled_v4"; h16v4_ds = h16v4_root / h16v4m["dataset"]["path"]
    h16v4_ok = h16v4_ds.is_file() and raw_hash(h16v4_ds) == h16v4m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v4_prerun_manifest_and_dataset", len(h16v4_bad) == 0 and h16v4_ok, f"text_files={len(h16v4m['text_files'])} bad={h16v4_bad} dataset_ok={h16v4_ok}")
    h16v4_arch = check_archive("h16_sync_coupled_v4", exp / "h16_sync_coupled_v4" / "archive_manifest.csv", h16v4_root)
    h16v5m = json.loads((exp / "h16_sync_coupled_v5" / "h16v5_manifest.json").read_text(encoding="utf-8"))
    h16v5_bad = [r for r, i in h16v5m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v5_root = LIB / "ARC_AOS_h16_sync_coupled_v5"; h16v5_ds = h16v5_root / h16v5m["dataset"]["path"]
    h16v5_ok = h16v5_ds.is_file() and raw_hash(h16v5_ds) == h16v5m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v5_prerun_manifest_and_dataset", len(h16v5_bad) == 0 and h16v5_ok, f"text_files={len(h16v5m['text_files'])} bad={h16v5_bad} dataset_ok={h16v5_ok}")
    h16v5_arch = check_archive("h16_sync_coupled_v5", exp / "h16_sync_coupled_v5" / "archive_manifest.csv", h16v5_root)
    h16v6m = json.loads((exp / "h16_sync_coupled_v6" / "h16v6_manifest.json").read_text(encoding="utf-8"))
    h16v6_bad = [r for r, i in h16v6m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v6_root = LIB / "ARC_AOS_h16_sync_coupled_v6"; h16v6_ds = h16v6_root / h16v6m["dataset"]["path"]
    h16v6_ok = h16v6_ds.is_file() and raw_hash(h16v6_ds) == h16v6m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v6_prerun_manifest_and_dataset", len(h16v6_bad) == 0 and h16v6_ok, f"text_files={len(h16v6m['text_files'])} bad={h16v6_bad} dataset_ok={h16v6_ok}")
    h16v6_arch = check_archive("h16_sync_coupled_v6", exp / "h16_sync_coupled_v6" / "archive_manifest.csv", h16v6_root)
    h16v7m = json.loads((exp / "h16_sync_coupled_v7" / "h16v7_manifest.json").read_text(encoding="utf-8"))
    h16v7_bad = [r for r, i in h16v7m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v7_root = LIB / "ARC_AOS_h16_sync_coupled_v7"; h16v7_ds = h16v7_root / h16v7m["dataset"]["path"]
    h16v7_ok = h16v7_ds.is_file() and raw_hash(h16v7_ds) == h16v7m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v7_prerun_manifest_and_dataset", len(h16v7_bad) == 0 and h16v7_ok, f"text_files={len(h16v7m['text_files'])} bad={h16v7_bad} dataset_ok={h16v7_ok}")
    h16v7_arch = check_archive("h16_sync_coupled_v7", exp / "h16_sync_coupled_v7" / "archive_manifest.csv", h16v7_root)
    h16v8m = json.loads((exp / "h16_sync_replay_v8" / "h16v8_manifest.json").read_text(encoding="utf-8"))
    h16v8_bad = [r for r, i in h16v8m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v8_root = LIB / "ARC_AOS_h16_sync_replay_v8"; h16v8_ds = h16v8_root / h16v8m["dataset"]["path"]
    h16v8_ok = h16v8_ds.is_file() and raw_hash(h16v8_ds) == h16v8m["dataset"]["sha256_raw"]
    add("h16_sync_replay_v8_prerun_manifest_and_dataset", len(h16v8_bad) == 0 and h16v8_ok, f"text_files={len(h16v8m['text_files'])} bad={h16v8_bad} dataset_ok={h16v8_ok}")
    h16v8_arch = check_archive("h16_sync_replay_v8", exp / "h16_sync_replay_v8" / "archive_manifest.csv", h16v8_root)
    h16v9m = json.loads((exp / "h16_sync_replay_v9" / "h16v9_manifest.json").read_text(encoding="utf-8"))
    h16v9_bad = [r for r, i in h16v9m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v9_root = LIB / "ARC_AOS_h16_sync_replay_v9"; h16v9_ds = h16v9_root / h16v9m["dataset"]["path"]
    h16v9_ok = h16v9_ds.is_file() and raw_hash(h16v9_ds) == h16v9m["dataset"]["sha256_raw"]
    add("h16_sync_replay_v9_prerun_manifest_and_dataset", len(h16v9_bad) == 0 and h16v9_ok, f"text_files={len(h16v9m['text_files'])} bad={h16v9_bad} dataset_ok={h16v9_ok}")
    h16v9_arch = check_archive("h16_sync_replay_v9", exp / "h16_sync_replay_v9" / "archive_manifest.csv", h16v9_root)
    h06pgm = json.loads((exp / "h06_rl_plasticity_gating_v1" / "h06pg_manifest.json").read_text(encoding="utf-8"))
    h06pg_bad = [r for r, i in h06pgm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06pg_root = LIB / "ARC_AOS_h06_rl_plasticity_gating_v1"; h06pg_ds = h06pg_root / h06pgm["dataset"]["path"]
    h06pg_ok = h06pg_ds.is_file() and raw_hash(h06pg_ds) == h06pgm["dataset"]["sha256_raw"]
    add("h06_rl_plasticity_gating_prerun_manifest_and_dataset", len(h06pg_bad) == 0 and h06pg_ok, f"text_files={len(h06pgm['text_files'])} bad={h06pg_bad} dataset_ok={h06pg_ok}")
    h06pg_arch = check_archive("h06_rl_plasticity_gating_v1", exp / "h06_rl_plasticity_gating_v1" / "archive_manifest.csv", h06pg_root)
    h06jum = json.loads((exp / "h06_joint_upper_bound_v1" / "h06ju_manifest.json").read_text(encoding="utf-8"))
    h06ju_bad = [r for r, i in h06jum["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06ju_root = LIB / "ARC_AOS_h06_joint_upper_bound_v1"; h06ju_ds = h06ju_root / h06jum["dataset"]["path"]
    h06ju_ok = h06ju_ds.is_file() and raw_hash(h06ju_ds) == h06jum["dataset"]["sha256_raw"]
    add("h06_joint_upper_bound_prerun_manifest_and_dataset", len(h06ju_bad) == 0 and h06ju_ok, f"text_files={len(h06jum['text_files'])} bad={h06ju_bad} dataset_ok={h06ju_ok}")
    h06ju_arch = check_archive("h06_joint_upper_bound_v1", exp / "h06_joint_upper_bound_v1" / "archive_manifest.csv", h06ju_root)
    h06gbm = json.loads((exp / "h06_gradient_balancing_v1" / "h06gb_manifest.json").read_text(encoding="utf-8"))
    h06gb_bad = [r for r, i in h06gbm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06gb_root = LIB / "ARC_AOS_h06_gradient_balancing_v1"; h06gb_ds = h06gb_root / h06gbm["dataset"]["path"]
    h06gb_ok = h06gb_ds.is_file() and raw_hash(h06gb_ds) == h06gbm["dataset"]["sha256_raw"]
    add("h06_gradient_balancing_prerun_manifest_and_dataset", len(h06gb_bad) == 0 and h06gb_ok, f"text_files={len(h06gbm['text_files'])} bad={h06gb_bad} dataset_ok={h06gb_ok}")
    h06gb_arch = check_archive("h06_gradient_balancing_v1", exp / "h06_gradient_balancing_v1" / "archive_manifest.csv", h06gb_root)
    h06rtm = json.loads((exp / "h06_replay_ratio_v1" / "h06rt_manifest.json").read_text(encoding="utf-8"))
    h06rt_bad = [r for r, i in h06rtm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rt_root = LIB / "ARC_AOS_h06_replay_ratio_v1"; h06rt_ds = h06rt_root / h06rtm["dataset"]["path"]
    h06rt_ok = h06rt_ds.is_file() and raw_hash(h06rt_ds) == h06rtm["dataset"]["sha256_raw"]
    add("h06_replay_ratio_prerun_manifest_and_dataset", len(h06rt_bad) == 0 and h06rt_ok, f"text_files={len(h06rtm['text_files'])} bad={h06rt_bad} dataset_ok={h06rt_ok}")
    h06rt_arch = check_archive("h06_replay_ratio_v1", exp / "h06_replay_ratio_v1" / "archive_manifest.csv", h06rt_root)
    h16v10m = json.loads((exp / "h16_sync_coupled_v10" / "h16v10_manifest.json").read_text(encoding="utf-8"))
    h16v10_bad = [r for r, i in h16v10m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v10_root = LIB / "ARC_AOS_h16_sync_coupled_v10"; h16v10_ds = h16v10_root / h16v10m["dataset"]["path"]
    h16v10_ok = h16v10_ds.is_file() and raw_hash(h16v10_ds) == h16v10m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v10_prerun_manifest_and_dataset", len(h16v10_bad) == 0 and h16v10_ok, f"text_files={len(h16v10m['text_files'])} bad={h16v10_bad} dataset_ok={h16v10_ok}")
    v10_rows = list(csv.DictReader((exp / "h16_sync_coupled_v10" / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    v10_nonrecord_bad = [
        r["relative_path"] for r in v10_rows
        if not r["relative_path"].startswith("records/")
        and (not (h16v10_root / r["relative_path"]).is_file()
             or str((h16v10_root / r["relative_path"]).stat().st_size) != r["bytes"]
             or raw_hash(h16v10_root / r["relative_path"]) != r["sha256"])
    ]
    v10_record_bad = [
        r["relative_path"] for r in v10_rows
        if r["relative_path"].startswith("records/")
        and (not (h16v10_root / r["relative_path"]).is_file() or raw_hash(h16v10_root / r["relative_path"]) != r["sha256"])
    ]
    h16v10_arch = {"files": len(v10_rows), "bytes": sum(int(r["bytes"]) for r in v10_rows)}
    add(
        "h16_sync_coupled_v10_archive_manifest_full_hash",
        len(v10_nonrecord_bad) == 0 and len(v10_record_bad) == 15,
        f"files={len(v10_rows)} bytes={h16v10_arch['bytes']} non-record_bad={v10_nonrecord_bad[:3]} "
        f"record_mismatches={len(v10_record_bad)} (documented incident 2026-12-18: 15 record JSONs overwritten by an erroneous rerun; "
        f"content equivalence covered by the h16v10 verifier replay from intact hash-verified checkpoints; see experiments/h16_sync_coupled_v10/INCIDENT_2026_12_18.md)",
    )
    h06jlm = json.loads((exp / "h06_joint_long_budget_v1" / "h06jl_manifest.json").read_text(encoding="utf-8"))
    h06jl_bad = [r for r, i in h06jlm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06jl_root = LIB / "ARC_AOS_h06_joint_long_budget_v1"; h06jl_ds = h06jl_root / h06jlm["dataset"]["path"]
    h06jl_ok = h06jl_ds.is_file() and raw_hash(h06jl_ds) == h06jlm["dataset"]["sha256_raw"]
    add("h06_joint_long_budget_prerun_manifest_and_dataset", len(h06jl_bad) == 0 and h06jl_ok, f"text_files={len(h06jlm['text_files'])} bad={h06jl_bad} dataset_ok={h06jl_ok}")
    h06jl_arch = check_archive("h06_joint_long_budget_v1", exp / "h06_joint_long_budget_v1" / "archive_manifest.csv", h06jl_root)
    h06rbm = json.loads((exp / "h06_joint_budget_robustness_v1" / "h06rb_manifest.json").read_text(encoding="utf-8"))
    h06rb_bad = [r for r, i in h06rbm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rb_root = LIB / "ARC_AOS_h06_joint_budget_robustness_v1"; h06rb_ds = h06rb_root / h06rbm["dataset"]["path"]
    h06rb_ok = h06rb_ds.is_file() and raw_hash(h06rb_ds) == h06rbm["dataset"]["sha256_raw"]
    add("h06_joint_budget_robustness_prerun_manifest_and_dataset", len(h06rb_bad) == 0 and h06rb_ok, f"text_files={len(h06rbm['text_files'])} bad={h06rb_bad} dataset_ok={h06rb_ok}")
    h06rb_arch = check_archive("h06_joint_budget_robustness_v1", exp / "h06_joint_budget_robustness_v1" / "archive_manifest.csv", h06rb_root)
    h06gmm = json.loads((exp / "h06_gate_margin_seed_factors_v1" / "h06gm_manifest.json").read_text(encoding="utf-8"))
    h06gm_bad = [r for r, i in h06gmm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06gm_root = LIB / "ARC_AOS_h06_gate_margin_seed_factors_v1"; h06gm_ds = h06gm_root / h06gmm["dataset"]["path"]
    h06gm_ok = h06gm_ds.is_file() and raw_hash(h06gm_ds) == h06gmm["dataset"]["sha256_raw"]
    add("h06_gate_margin_seed_factors_prerun_manifest_and_dataset", len(h06gm_bad) == 0 and h06gm_ok, f"text_files={len(h06gmm['text_files'])} bad={h06gm_bad} dataset_ok={h06gm_ok}")
    h06gm_arch = check_archive("h06_gate_margin_seed_factors_v1", exp / "h06_gate_margin_seed_factors_v1" / "archive_manifest.csv", h06gm_root)
    h06tpm = json.loads((exp / "h06_trajectory_predictors_v1" / "h06tp_manifest.json").read_text(encoding="utf-8"))
    h06tp_bad = [r for r, i in h06tpm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06tp_root = LIB / "ARC_AOS_h06_trajectory_predictors_v1"; h06tp_ds = h06tp_root / h06tpm["dataset"]["path"]
    h06tp_ok = h06tp_ds.is_file() and raw_hash(h06tp_ds) == h06tpm["dataset"]["sha256_raw"]
    add("h06_trajectory_predictors_prerun_manifest_and_dataset", len(h06tp_bad) == 0 and h06tp_ok, f"text_files={len(h06tpm['text_files'])} bad={h06tp_bad} dataset_ok={h06tp_ok}")
    h06tp_arch = check_archive("h06_trajectory_predictors_v1", exp / "h06_trajectory_predictors_v1" / "archive_manifest.csv", h06tp_root)
    h06fdm = json.loads((exp / "h06_finer_diagnostics_v1" / "h06fd_manifest.json").read_text(encoding="utf-8"))
    h06fd_bad = [r for r, i in h06fdm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06fd_root = LIB / "ARC_AOS_h06_finer_diagnostics_v1"; h06fd_ds = h06fd_root / h06fdm["dataset"]["path"]
    h06fd_ok = h06fd_ds.is_file() and raw_hash(h06fd_ds) == h06fdm["dataset"]["sha256_raw"]
    add("h06_finer_diagnostics_prerun_manifest_and_dataset", len(h06fd_bad) == 0 and h06fd_ok, f"text_files={len(h06fdm['text_files'])} bad={h06fd_bad} dataset_ok={h06fd_ok}")
    h06fd_arch = check_archive("h06_finer_diagnostics_v1", exp / "h06_finer_diagnostics_v1" / "archive_manifest.csv", h06fd_root)
    h16v18m = json.loads((exp / "h16_sync_coupled_v18" / "h16v18_manifest.json").read_text(encoding="utf-8"))
    h16v18_bad = [r for r, i in h16v18m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v18_root = LIB / "ARC_AOS_h16_sync_coupled_v18"; h16v18_ds = h16v18_root / h16v18m["dataset"]["path"]
    h16v18_ok = h16v18_ds.is_file() and raw_hash(h16v18_ds) == h16v18m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v18_prerun_manifest_and_dataset", len(h16v18_bad) == 0 and h16v18_ok, f"text_files={len(h16v18m['text_files'])} bad={h16v18_bad} dataset_ok={h16v18_ok}")
    h16v18_arch = check_archive("h16_sync_coupled_v18", exp / "h16_sync_coupled_v18" / "archive_manifest.csv", h16v18_root)
    h06mv_man = json.loads((exp / "h06_mv_predictor_v1" / "h06mv_manifest.json").read_text(encoding="utf-8"))
    h06mv_bad = [rel for rel, info in h06mv_man["repository_text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    add("h06_mv_predictor_manifest_hashes", len(h06mv_bad) == 0, f"files={len(h06mv_man['repository_text_files'])} bad={h06mv_bad}")
    vh06mv = json.loads((exp / "h06_mv_predictor_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_mv_predictor", vh06mv.get("pass") is True and vh06mv.get("checks_passed") == 5 and vh06mv.get("checks_total") == 5 and vh06mv.get("verdict") == "H06_MV_PREDICTOR_NOT_SUPPORTED_EXPLORATORY" and vh06mv.get("new_learning_attempts") == 0, f"pass={vh06mv.get('pass')} checks={vh06mv.get('checks_passed')}/{vh06mv.get('checks_total')}")
    h16v19m = json.loads((exp / "h16_sync_coupled_v19" / "h16v19_manifest.json").read_text(encoding="utf-8"))
    h16v19_bad = [r for r, i in h16v19m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v19_root = LIB / "ARC_AOS_h16_sync_coupled_v19"; h16v19_ds = h16v19_root / h16v19m["dataset"]["path"]
    h16v19_ok = h16v19_ds.is_file() and raw_hash(h16v19_ds) == h16v19m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v19_prerun_manifest_and_dataset", len(h16v19_bad) == 0 and h16v19_ok, f"text_files={len(h16v19m['text_files'])} bad={h16v19_bad} dataset_ok={h16v19_ok}")
    h16v19_arch = check_archive("h16_sync_coupled_v19", exp / "h16_sync_coupled_v19" / "archive_manifest.csv", h16v19_root)
    vh16v19 = json.loads((exp / "h16_sync_coupled_v19" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h16_sync_coupled_v19", vh16v19.get("pass") is True and vh16v19.get("checks_passed") == 6 and vh16v19.get("checks_total") == 6 and vh16v19.get("new_learning_attempts") == 18 and vh16v19.get("verdicts", {}).get("overall") == "H16_RANK_SWEEP_V1_NOT_SUPPORTED" and vh16v19.get("verdicts", {}).get("any_supported") == "H16_RANK_ANY_SUPPORTED" and vh16v19.get("verdicts", {}).get("rank_monotone") == "H16_RANK_NOT_MONOTONE" and vh16v19.get("verdicts", {}).get("SYNC_R4") == "H16V19_SYNC_R4_SUPPORTED" and vh16v19.get("verdicts", {}).get("SYNC_R8") == "H16V19_SYNC_R8_SUPPORTED" and vh16v19.get("verdicts", {}).get("SYNC_BROKEN_R8") == "H16V19_SYNC_BROKEN_R8_SUPPORTED" and vh16v19.get("verdicts", {}).get("SYNC_R1") == "H16V19_SYNC_R1_NOT_SUPPORTED", f"pass={vh16v19.get('pass')} checks={vh16v19.get('checks_passed')}/{vh16v19.get('checks_total')}")
    h06svm = json.loads((exp / "h06_seed_variance_v2" / "h06sv_manifest.json").read_text(encoding="utf-8"))
    h06sv_bad = [r for r, i in h06svm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06sv_root = LIB / "ARC_AOS_h06_seed_variance_v2"; h06sv_ds = h06sv_root / h06svm["dataset"]["path"]
    h06sv_ok = h06sv_ds.is_file() and raw_hash(h06sv_ds) == h06svm["dataset"]["sha256_raw"]
    add("h06_seed_variance_v2_prerun_manifest_and_dataset", len(h06sv_bad) == 0 and h06sv_ok, f"text_files={len(h06svm['text_files'])} bad={h06sv_bad} dataset_ok={h06sv_ok}")
    h06sv_arch = check_archive("h06_seed_variance_v2", exp / "h06_seed_variance_v2" / "archive_manifest.csv", h06sv_root)
    vh06sv = json.loads((exp / "h06_seed_variance_v2" / "verification.json").read_text(encoding="utf-8"))
    h06sv_ana = json.loads((exp / "h06_seed_variance_v2" / "analysis.json").read_text(encoding="utf-8"))
    h16v20m = json.loads((exp / "h16_sync_coupled_v20" / "h16v20_manifest.json").read_text(encoding="utf-8"))
    h16v20_bad = [r for r, i in h16v20m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v20_root = LIB / "ARC_AOS_h16_sync_coupled_v20"; h16v20_ds = h16v20_root / h16v20m["dataset"]["path"]
    h16v20_ok = h16v20_ds.is_file() and raw_hash(h16v20_ds) == h16v20m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v20_prerun_manifest_and_dataset", len(h16v20_bad) == 0 and h16v20_ok, f"text_files={len(h16v20m['text_files'])} bad={h16v20_bad} dataset_ok={h16v20_ok}")
    h16v20_arch = check_archive("h16_sync_coupled_v20", exp / "h16_sync_coupled_v20" / "archive_manifest.csv", h16v20_root)
    vh16v20 = json.loads((exp / "h16_sync_coupled_v20" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h16_sync_coupled_v20", vh16v20.get("pass") is True and vh16v20.get("checks_passed") == 6 and vh16v20.get("checks_total") == 6 and vh16v20.get("new_learning_attempts") == 21 and vh16v20.get("verdicts", {}).get("overall") == "H16_FIXED_PROJECTION_V1_SUPPORTED" and vh16v20.get("verdicts", {}).get("learned_p_inj") == "H16_FIXED_INJ_LEARNED_PROJECTION_IRRELEVANT" and vh16v20.get("verdicts", {}).get("fixed_rank_monotone") == "H16_FIXED_INJ_RANK_MONOTONE" and vh16v20.get("verdicts", {}).get("FIXED_INJ_R8") == "H16V20_FIXED_INJ_R8_SUPPORTED", f"pass={vh16v20.get('pass')} checks={vh16v20.get('checks_passed')}/{vh16v20.get('checks_total')}")
    h16v21m = json.loads((exp / "h16_sync_coupled_v21" / "h16v21_manifest.json").read_text(encoding="utf-8"))
    h16v21_bad = [r for r, i in h16v21m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v21_root = LIB / "ARC_AOS_h16_sync_coupled_v21"; h16v21_ds = h16v21_root / h16v21m["dataset"]["path"]
    h16v21_ok = h16v21_ds.is_file() and raw_hash(h16v21_ds) == h16v21m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v21_prerun_manifest_and_dataset", len(h16v21_bad) == 0 and h16v21_ok, f"text_files={len(h16v21m['text_files'])} bad={h16v21_bad} dataset_ok={h16v21_ok}")
    h16v21_arch = check_archive("h16_sync_coupled_v21", exp / "h16_sync_coupled_v21" / "archive_manifest.csv", h16v21_root)
    vh16v21 = json.loads((exp / "h16_sync_coupled_v21" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h16_sync_coupled_v21", vh16v21.get("pass") is True and vh16v21.get("checks_passed") == 6 and vh16v21.get("checks_total") == 6 and vh16v21.get("new_learning_attempts") == 15 and vh16v21.get("verdicts", {}).get("overall") == "H16_INJECTION_LOCATION_V1_SUPPORTED" and vh16v21.get("verdicts", {}).get("location") == "H16_INJECTION_LOCATION_SPECIFIC" and vh16v21.get("verdicts", {}).get("READOUT_INJ_R4") == "H16V21_READOUT_INJ_R4_SUPPORTED" and vh16v21.get("verdicts", {}).get("STATE_INJ_R4") == "H16V21_STATE_INJ_R4_NOT_SUPPORTED", f"pass={vh16v21.get('pass')} checks={vh16v21.get('checks_passed')}/{vh16v21.get('checks_total')}")
    h16v22m = json.loads((exp / "h16_sync_coupled_v22" / "h16v22_manifest.json").read_text(encoding="utf-8"))
    h16v22_bad = [r for r, i in h16v22m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v22_root = LIB / "ARC_AOS_h16_sync_coupled_v22"; h16v22_ds = h16v22_root / h16v22m["dataset"]["path"]
    h16v22_ok = h16v22_ds.is_file() and raw_hash(h16v22_ds) == h16v22m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v22_prerun_manifest_and_dataset", len(h16v22_bad) == 0 and h16v22_ok, f"text_files={len(h16v22m['text_files'])} bad={h16v22_bad} dataset_ok={h16v22_ok}")
    h16v22_arch = check_archive("h16_sync_coupled_v22", exp / "h16_sync_coupled_v22" / "archive_manifest.csv", h16v22_root)
    vh16v22 = json.loads((exp / "h16_sync_coupled_v22" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h16_sync_coupled_v22", vh16v22.get("pass") is True and vh16v22.get("checks_passed") == 6 and vh16v22.get("checks_total") == 6 and vh16v22.get("new_learning_attempts") == 18 and vh16v22.get("verdicts", {}).get("overall") == "H16_READOUT_INJECTION_V1_NOT_SUPPORTED" and vh16v22.get("verdicts", {}).get("readout_specific") == "H16_READOUT_NOT_SPECIFIC" and vh16v22.get("verdicts", {}).get("readout_rank_effect") == "H16_READOUT_NO_RANK_EFFECT" and vh16v22.get("verdicts", {}).get("READOUT_R4") == "H16V22_READOUT_R4_SUPPORTED" and vh16v22.get("verdicts", {}).get("READOUT_R4_BROKEN") == "H16V22_READOUT_R4_BROKEN_SUPPORTED" and vh16v22.get("verdicts", {}).get("READOUT_R4_FIXED") == "H16V22_READOUT_R4_FIXED_SUPPORTED", f"pass={vh16v22.get('pass')} checks={vh16v22.get('checks_passed')}/{vh16v22.get('checks_total')}")
    h16v23m = json.loads((exp / "h16_sync_coupled_v23" / "h16v23_manifest.json").read_text(encoding="utf-8"))
    h16v23_bad = [r for r, i in h16v23m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v23_root = LIB / "ARC_AOS_h16_sync_coupled_v23"; h16v23_ds = h16v23_root / h16v23m["dataset"]["path"]
    h16v23_ok = h16v23_ds.is_file() and raw_hash(h16v23_ds) == h16v23m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v23_prerun_manifest_and_dataset", len(h16v23_bad) == 0 and h16v23_ok, f"text_files={len(h16v23m['text_files'])} bad={h16v23_bad} dataset_ok={h16v23_ok}")
    h16v23_arch = check_archive("h16_sync_coupled_v23", exp / "h16_sync_coupled_v23" / "archive_manifest.csv", h16v23_root)
    vh16v23 = json.loads((exp / "h16_sync_coupled_v23" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h16_sync_coupled_v23", vh16v23.get("pass") is True and vh16v23.get("checks_passed") == 6 and vh16v23.get("checks_total") == 6 and vh16v23.get("new_learning_attempts") == 15 and vh16v23.get("verdicts", {}).get("overall") == "H16_READOUT_INJECTION_V1_NOT_SUPPORTED" and vh16v23.get("verdicts", {}).get("readout_specific") == "H16_READOUT_NOT_SPECIFIC" and vh16v23.get("verdicts", {}).get("STATE_R4") == "H16V23_STATE_R4_SUPPORTED" and all(vh16v23.get("verdicts", {}).get(a) == f"H16V23_{a}_NOT_SUPPORTED" for a in ("READOUT_R4", "READOUT_R4_BROKEN", "READOUT_R4_FIXED")), f"pass={vh16v23.get('pass')} checks={vh16v23.get('checks_passed')}/{vh16v23.get('checks_total')}")
    h16v24m = json.loads((exp / "h16_sync_coupled_v24" / "h16v24_manifest.json").read_text(encoding="utf-8"))
    h16v24_bad = [r for r, i in h16v24m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h16v24_root = LIB / "ARC_AOS_h16_sync_coupled_v24"; h16v24_ds = h16v24_root / h16v24m["dataset"]["path"]
    h16v24_ok = h16v24_ds.is_file() and raw_hash(h16v24_ds) == h16v24m["dataset"]["sha256_raw"]
    add("h16_sync_coupled_v24_prerun_manifest_and_dataset", len(h16v24_bad) == 0 and h16v24_ok, f"text_files={len(h16v24m['text_files'])} bad={h16v24_bad} dataset_ok={h16v24_ok}")
    h16v24_arch = check_archive("h16_sync_coupled_v24", exp / "h16_sync_coupled_v24" / "archive_manifest.csv", h16v24_root)
    vh16v24 = json.loads((exp / "h16_sync_coupled_v24" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h16_sync_coupled_v24", vh16v24.get("pass") is True and vh16v24.get("checks_passed") == 6 and vh16v24.get("checks_total") == 6 and vh16v24.get("new_learning_attempts") == 15 and vh16v24.get("verdicts", {}).get("overall") == "H16_STATE_INJECTION_V1_NOT_SUPPORTED" and vh16v24.get("verdicts", {}).get("state_specific") == "H16_STATE_NOT_SPECIFIC" and vh16v24.get("verdicts", {}).get("scalar_effect") == "H16_SCALAR_NOT_BETTER_THAN_STATE", f"pass={vh16v24.get('pass')} checks={vh16v24.get('checks_passed')}/{vh16v24.get('checks_total')}")
    h06rpm = json.loads((exp / "h06_replay_capacity_v1" / "h06rp_manifest.json").read_text(encoding="utf-8"))
    h06rp_bad = [r for r, i in h06rpm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rp_root = LIB / "ARC_AOS_h06_replay_capacity_v1"; h06rp_ds = h06rp_root / h06rpm["dataset"]["path"]
    h06rp_ok = h06rp_ds.is_file() and raw_hash(h06rp_ds) == h06rpm["dataset"]["sha256_raw"]
    add("h06_replay_capacity_prerun_manifest_and_dataset", len(h06rp_bad) == 0 and h06rp_ok, f"text_files={len(h06rpm['text_files'])} bad={h06rp_bad} dataset_ok={h06rp_ok}")
    h06rp_arch = check_archive("h06_replay_capacity_v1", exp / "h06_replay_capacity_v1" / "archive_manifest.csv", h06rp_root)
    vh06rp = json.loads((exp / "h06_replay_capacity_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_replay_capacity_v1", vh06rp.get("pass") is True and vh06rp.get("checks_passed") == 6 and vh06rp.get("checks_total") == 6 and vh06rp.get("verdicts", {}).get("overall") == "H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED" and vh06rp.get("verdicts", {}).get("capacity_matters") == "H06_BUFFER_CAPACITY_NO_EFFECT" and vh06rp.get("verdicts", {}).get("buffer_monotone") == "H06_BUFFER_CAPACITY_NOT_MONOTONE" and vh06rp.get("verdicts", {}).get("b_weighted_better") == "H06_B_WEIGHTED_NOT_BETTER", f"pass={vh06rp.get('pass')} checks={vh06rp.get('checks_passed')}/{vh06rp.get('checks_total')}")
    h06rgm = json.loads((exp / "h06_gate_triggered_replay_v1" / "h06rg_manifest.json").read_text(encoding="utf-8"))
    h06rg_bad = [r for r, i in h06rgm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rg_root = LIB / "ARC_AOS_h06_gate_triggered_replay_v1"; h06rg_ds = h06rg_root / h06rgm["dataset"]["path"]
    h06rg_ok = h06rg_ds.is_file() and raw_hash(h06rg_ds) == h06rgm["dataset"]["sha256_raw"]
    add("h06_gate_triggered_replay_prerun_manifest_and_dataset", len(h06rg_bad) == 0 and h06rg_ok, f"text_files={len(h06rgm['text_files'])} bad={h06rg_bad} dataset_ok={h06rg_ok}")
    h06rg_arch = check_archive("h06_gate_triggered_replay_v1", exp / "h06_gate_triggered_replay_v1" / "archive_manifest.csv", h06rg_root)
    vh06rg = json.loads((exp / "h06_gate_triggered_replay_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_gate_triggered_replay_v1", vh06rg.get("pass") is True and vh06rg.get("checks_passed") == 6 and vh06rg.get("checks_total") == 6 and vh06rg.get("verdicts", {}).get("overall") == "H06_GATE_TRIGGERED_REPLAY_V1_SUPPORTED" and vh06rg.get("verdicts", {}).get("GATE_R1") == "H06RG_GATE_R1_SUPPORTED" and vh06rg.get("verdicts", {}).get("GATE_R4") == "H06RG_GATE_R4_NOT_SUPPORTED" and vh06rg.get("verdicts", {}).get("GATE_R8") == "H06RG_GATE_R8_NOT_SUPPORTED", f"pass={vh06rg.get('pass')} checks={vh06rg.get('checks_passed')}/{vh06rg.get('checks_total')}")
    h06g3m = json.loads((exp / "h06_gate_triggered_replay_v2" / "h06g3_manifest.json").read_text(encoding="utf-8"))
    h06g3_bad = [r for r, i in h06g3m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g3_root = LIB / "ARC_AOS_h06_gate_triggered_replay_v2"; h06g3_ds = h06g3_root / h06g3m["dataset"]["path"]
    h06g3_ok = h06g3_ds.is_file() and raw_hash(h06g3_ds) == h06g3m["dataset"]["sha256_raw"]
    add("h06_gate_triggered_replay_v2_prerun_manifest_and_dataset", len(h06g3_bad) == 0 and h06g3_ok, f"text_files={len(h06g3m['text_files'])} bad={h06g3_bad} dataset_ok={h06g3_ok}")
    h06g3_arch = check_archive("h06_gate_triggered_replay_v2", exp / "h06_gate_triggered_replay_v2" / "archive_manifest.csv", h06g3_root)
    vh06g3 = json.loads((exp / "h06_gate_triggered_replay_v2" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_gate_triggered_replay_v2", vh06g3.get("pass") is True and vh06g3.get("checks_passed") == 6 and vh06g3.get("checks_total") == 6 and vh06g3.get("verdicts", {}).get("overall") == "H06_GATE_TRIGGERED_REPLAY_V2_NOT_SUPPORTED" and all(vh06g3.get("verdicts", {}).get(a) == f"H06G3_{a}_NOT_SUPPORTED" for a in ("GATE_T001", "GATE_T002", "GATE_HYST")), f"pass={vh06g3.get('pass')} checks={vh06g3.get('checks_passed')}/{vh06g3.get('checks_total')}")
    h06nrm = json.loads((exp / "h06_noise_replication_v1" / "h06nr_manifest.json").read_text(encoding="utf-8"))
    h06nr_bad = [r for r, i in h06nrm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06nr_root = LIB / "ARC_AOS_h06_noise_replication_v1"; h06nr_ds = h06nr_root / h06nrm["dataset"]["path"]
    h06nr_ok = h06nr_ds.is_file() and raw_hash(h06nr_ds) == h06nrm["dataset"]["sha256_raw"]
    add("h06_noise_replication_prerun_manifest_and_dataset", len(h06nr_bad) == 0 and h06nr_ok, f"text_files={len(h06nrm['text_files'])} bad={h06nr_bad} dataset_ok={h06nr_ok}")
    h06nr_arch = check_archive("h06_noise_replication_v1", exp / "h06_noise_replication_v1" / "archive_manifest.csv", h06nr_root)
    vh06nr = json.loads((exp / "h06_noise_replication_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_noise_replication_v1", vh06nr.get("pass") is True and vh06nr.get("checks_passed") == 6 and vh06nr.get("checks_total") == 6 and vh06nr.get("verdicts", {}).get("overall") == "H06_NOISE_NOT_EXPLAINED_EXPLORATORY", f"pass={vh06nr.get('pass')} checks={vh06nr.get('checks_passed')}/{vh06nr.get('checks_total')}")
    h06prm = json.loads((exp / "h06_protect_acquire_replay_v1" / "h06g4_manifest.json").read_text(encoding="utf-8"))
    h06pr_bad = [r for r, i in h06prm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06pr_root = LIB / "ARC_AOS_h06_protect_acquire_replay_v1"; h06pr_ds = h06pr_root / h06prm["dataset"]["path"]
    h06pr_ok = h06pr_ds.is_file() and raw_hash(h06pr_ds) == h06prm["dataset"]["sha256_raw"]
    add("h06_protect_acquire_replay_prerun_manifest_and_dataset", len(h06pr_bad) == 0 and h06pr_ok, f"text_files={len(h06prm['text_files'])} bad={h06pr_bad} dataset_ok={h06pr_ok}")
    h06pr_arch = check_archive("h06_protect_acquire_replay_v1", exp / "h06_protect_acquire_replay_v1" / "archive_manifest.csv", h06pr_root)
    vh06pr = json.loads((exp / "h06_protect_acquire_replay_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_protect_acquire_replay_v1", vh06pr.get("pass") is True and vh06pr.get("checks_passed") == 6 and vh06pr.get("checks_total") == 6 and vh06pr.get("verdicts", {}).get("overall", "").endswith("_NOT_SUPPORTED") and all(vh06pr.get("verdicts", {}).get(a) == f"H06G4_{a}_NOT_SUPPORTED" for a in ("GATE_T001", "ALT_REPLAY", "FLOOR_REPLAY")), f"pass={vh06pr.get('pass')} checks={vh06pr.get('checks_passed')}/{vh06pr.get('checks_total')}")
    h06g5m = json.loads((exp / "h06_protect_acquire_replay_v2" / "h06g5_manifest.json").read_text(encoding="utf-8"))
    h06g5_bad = [r for r, i in h06g5m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g5_root = LIB / "ARC_AOS_h06_protect_acquire_replay_v2"; h06g5_ds = h06g5_root / h06g5m["dataset"]["path"]
    h06g5_ok = h06g5_ds.is_file() and raw_hash(h06g5_ds) == h06g5m["dataset"]["sha256_raw"]
    add("h06_protect_acquire_replay_v2_prerun_manifest_and_dataset", len(h06g5_bad) == 0 and h06g5_ok, f"text_files={len(h06g5m['text_files'])} bad={h06g5_bad} dataset_ok={h06g5_ok}")
    h06g5_arch = check_archive("h06_protect_acquire_replay_v2", exp / "h06_protect_acquire_replay_v2" / "archive_manifest.csv", h06g5_root)
    vh06g5 = json.loads((exp / "h06_protect_acquire_replay_v2" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_protect_acquire_replay_v2", vh06g5.get("pass") is True and vh06g5.get("checks_passed") == 6 and vh06g5.get("checks_total") == 6 and vh06g5.get("verdicts", {}).get("overall") == "H06_PROTECT_ACQUIRE_REPLAY_V2_NOT_SUPPORTED" and all(vh06g5.get("verdicts", {}).get(a) == f"H06G5_{a}_NOT_SUPPORTED" for a in ("GATE_T001", "FLOOR_REPLAY", "FLOOR_A_REPLAY")), f"pass={vh06g5.get('pass')} checks={vh06g5.get('checks_passed')}/{vh06g5.get('checks_total')}")
    h06g6m = json.loads((exp / "h06_pa_pertask_v3" / "h06g6_manifest.json").read_text(encoding="utf-8"))
    h06g6_bad = [r for r, i in h06g6m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g6_root = LIB / "ARC_AOS_h06_pa_pertask_v3"; h06g6_ds = h06g6_root / h06g6m["dataset"]["path"]
    h06g6_ok = h06g6_ds.is_file() and raw_hash(h06g6_ds) == h06g6m["dataset"]["sha256_raw"]
    add("h06_pa_pertask_v3_prerun_manifest_and_dataset", len(h06g6_bad) == 0 and h06g6_ok, f"text_files={len(h06g6m['text_files'])} bad={h06g6_bad} dataset_ok={h06g6_ok}")
    h06g6_arch = check_archive("h06_pa_pertask_v3", exp / "h06_pa_pertask_v3" / "archive_manifest.csv", h06g6_root)
    vh06g6 = json.loads((exp / "h06_pa_pertask_v3" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_pa_pertask_v3", vh06g6.get("pass") is True and vh06g6.get("checks_passed") == 6 and vh06g6.get("checks_total") == 6 and vh06g6.get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V3_NOT_SUPPORTED" and vh06g6.get("verdicts", {}).get("PER_TASK_RATIO") == "H06G6_PER_TASK_RATIO_NOT_SUPPORTED", f"pass={vh06g6.get('pass')} checks={vh06g6.get('checks_passed')}/{vh06g6.get('checks_total')}")
    h06g7m = json.loads((exp / "h06_pa_pertask_v4" / "h06g7_manifest.json").read_text(encoding="utf-8"))
    h06g7_bad = [r for r, i in h06g7m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g7_root = LIB / "ARC_AOS_h06_pa_pertask_v4"; h06g7_ds = h06g7_root / h06g7m["dataset"]["path"]
    h06g7_ok = h06g7_ds.is_file() and raw_hash(h06g7_ds) == h06g7m["dataset"]["sha256_raw"]
    add("h06_pa_pertask_v4_prerun_manifest_and_dataset", len(h06g7_bad) == 0 and h06g7_ok, f"text_files={len(h06g7m['text_files'])} bad={h06g7_bad} dataset_ok={h06g7_ok}")
    h06g7_arch = check_archive("h06_pa_pertask_v4", exp / "h06_pa_pertask_v4" / "archive_manifest.csv", h06g7_root)
    vh06g7 = json.loads((exp / "h06_pa_pertask_v4" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_pa_pertask_v4", vh06g7.get("pass") is True and vh06g7.get("checks_passed") == 6 and vh06g7.get("checks_total") == 6 and vh06g7.get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V4_NOT_SUPPORTED", f"pass={vh06g7.get('pass')} checks={vh06g7.get('checks_passed')}/{vh06g7.get('checks_total')}")
    h06g8m = json.loads((exp / "h06_pa_pertask_v5" / "h06g8_manifest.json").read_text(encoding="utf-8"))
    h06g8_bad = [r for r, i in h06g8m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g8_root = LIB / "ARC_AOS_h06_pa_pertask_v5"; h06g8_ds = h06g8_root / h06g8m["dataset"]["path"]
    h06g8_ok = h06g8_ds.is_file() and raw_hash(h06g8_ds) == h06g8m["dataset"]["sha256_raw"]
    add("h06_pa_pertask_v5_prerun_manifest_and_dataset", len(h06g8_bad) == 0 and h06g8_ok, f"text_files={len(h06g8m['text_files'])} bad={h06g8_bad} dataset_ok={h06g8_ok}")
    h06g8_arch = check_archive("h06_pa_pertask_v5", exp / "h06_pa_pertask_v5" / "archive_manifest.csv", h06g8_root)
    vh06g8 = json.loads((exp / "h06_pa_pertask_v5" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_pa_pertask_v5", vh06g8.get("pass") is True and vh06g8.get("checks_passed") == 6 and vh06g8.get("checks_total") == 6 and vh06g8.get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V5_SUPPORTED" and vh06g8.get("verdicts", {}).get("RATIO_2_1_W28") == "H06G8_RATIO_2_1_W28_SUPPORTED" and vh06g8.get("verdicts", {}).get("RATIO_2_1_W56") == "H06G8_RATIO_2_1_W56_SUPPORTED" and vh06g8.get("verdicts", {}).get("JOINT_BALANCED_W28") == "H06G8_JOINT_BALANCED_W28_NOT_SUPPORTED", f"pass={vh06g8.get('pass')} checks={vh06g8.get('checks_passed')}/{vh06g8.get('checks_total')}")
    h06g9m = json.loads((exp / "h06_pa_pertask_v6" / "h06g9_manifest.json").read_text(encoding="utf-8"))
    h06g9_bad = [r for r, i in h06g9m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g9_root = LIB / "ARC_AOS_h06_pa_pertask_v6"; h06g9_ds = h06g9_root / h06g9m["dataset"]["path"]
    h06g9_ok = h06g9_ds.is_file() and raw_hash(h06g9_ds) == h06g9m["dataset"]["sha256_raw"]
    add("h06_pa_pertask_v6_prerun_manifest_and_dataset", len(h06g9_bad) == 0 and h06g9_ok, f"text_files={len(h06g9m['text_files'])} bad={h06g9_bad} dataset_ok={h06g9_ok}")
    h06g9_arch = check_archive("h06_pa_pertask_v6", exp / "h06_pa_pertask_v6" / "archive_manifest.csv", h06g9_root)
    vh06g9 = json.loads((exp / "h06_pa_pertask_v6" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_pa_pertask_v6", vh06g9.get("pass") is True and vh06g9.get("checks_passed") == 6 and vh06g9.get("checks_total") == 6 and vh06g9.get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V6_SUPPORTED" and vh06g9.get("verdicts", {}).get("best_ratio_arm") == "RATIO_2_1_W56" and vh06g9.get("verdicts", {}).get("RATIO_1_1_W28") == "H06G9_RATIO_1_1_W28_NOT_SUPPORTED" and vh06g9.get("verdicts", {}).get("RATIO_2_1_W28") == "H06G9_RATIO_2_1_W28_SUPPORTED" and vh06g9.get("verdicts", {}).get("RATIO_4_1_W28") == "H06G9_RATIO_4_1_W28_SUPPORTED" and vh06g9.get("verdicts", {}).get("RATIO_2_1_W56") == "H06G9_RATIO_2_1_W56_SUPPORTED", f"pass={vh06g9.get('pass')} checks={vh06g9.get('checks_passed')}/{vh06g9.get('checks_total')}")
    h06g10m = json.loads((exp / "h06_width_capacity_v7" / "h06g10_manifest.json").read_text(encoding="utf-8"))
    h06g10_bad = [r for r, i in h06g10m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g10_root = LIB / "ARC_AOS_h06_width_capacity_v7"; h06g10_ds = h06g10_root / h06g10m["dataset"]["path"]
    h06g10_ok = h06g10_ds.is_file() and raw_hash(h06g10_ds) == h06g10m["dataset"]["sha256_raw"]
    add("h06_width_capacity_v7_prerun_manifest_and_dataset", len(h06g10_bad) == 0 and h06g10_ok, f"text_files={len(h06g10m['text_files'])} bad={h06g10_bad} dataset_ok={h06g10_ok}")
    h06g10_arch = check_archive("h06_width_capacity_v7", exp / "h06_width_capacity_v7" / "archive_manifest.csv", h06g10_root)
    vh06g10 = json.loads((exp / "h06_width_capacity_v7" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_width_capacity_v7", vh06g10.get("pass") is True and vh06g10.get("checks_passed") == 6 and vh06g10.get("checks_total") == 6 and vh06g10.get("verdicts", {}).get("overall_width") == "H06_WIDTH_EFFECT_V1_NOT_SUPPORTED" and vh06g10.get("verdicts", {}).get("capacity_effect") == "H06_WIDTH_CAPACITY_EFFECT" and vh06g10.get("verdicts", {}).get("representation_effect") == "H06_WIDTH_NO_REPRESENTATION_EFFECT", f"pass={vh06g10.get('pass')} checks={vh06g10.get('checks_passed')}/{vh06g10.get('checks_total')}")
    h06g12m = json.loads((exp / "h06_pa_fourtask_v2" / "h06g12_manifest.json").read_text(encoding="utf-8"))
    h06g12_bad = [r for r, i in h06g12m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g12_root = LIB / "ARC_AOS_h06_pa_fourtask_v2"; h06g12_ds = h06g12_root / h06g12m["dataset"]["path"]
    h06g12_ok = h06g12_ds.is_file() and raw_hash(h06g12_ds) == h06g12m["dataset"]["sha256_raw"]
    add("h06_pa_fourtask_v2_prerun_manifest_and_dataset", len(h06g12_bad) == 0 and h06g12_ok, f"text_files={len(h06g12m['text_files'])} bad={h06g12_bad} dataset_ok={h06g12_ok}")
    h06g12_arch = check_archive("h06_pa_fourtask_v2", exp / "h06_pa_fourtask_v2" / "archive_manifest.csv", h06g12_root)
    vh06g12 = json.loads((exp / "h06_pa_fourtask_v2" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_pa_fourtask_v2", vh06g12.get("pass") is True and vh06g12.get("checks_passed") == 6 and vh06g12.get("checks_total") == 6 and vh06g12.get("verdicts", {}).get("overall") == "H06_PA_FOURTASK_V1_NOT_SUPPORTED" and vh06g12.get("verdicts", {}).get("RATIO_2_1_W28") == "H06G11_RATIO_2_1_W28_NOT_SUPPORTED" and vh06g12.get("verdicts", {}).get("RATIO_2_1_W56") == "H06G11_RATIO_2_1_W56_NOT_SUPPORTED", f"pass={vh06g12.get('pass')} checks={vh06g12.get('checks_passed')}/{vh06g12.get('checks_total')}")
    h06g13m = json.loads((exp / "h06_fivetask_v1" / "h06g13_manifest.json").read_text(encoding="utf-8"))
    h06g13_bad = [r for r, i in h06g13m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g13_root = LIB / "ARC_AOS_h06_fivetask_v1"; h06g13_ds = h06g13_root / h06g13m["dataset"]["path"]
    h06g13_ok = h06g13_ds.is_file() and raw_hash(h06g13_ds) == h06g13m["dataset"]["sha256_raw"]
    add("h06_fivetask_v1_prerun_manifest_and_dataset", len(h06g13_bad) == 0 and h06g13_ok, f"text_files={len(h06g13m['text_files'])} bad={h06g13_bad} dataset_ok={h06g13_ok}")
    h06g13_arch = check_archive("h06_fivetask_v1", exp / "h06_fivetask_v1" / "archive_manifest.csv", h06g13_root)
    vh06g13 = json.loads((exp / "h06_fivetask_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_fivetask_v1", vh06g13.get("pass") is True and vh06g13.get("checks_passed") == 6 and vh06g13.get("checks_total") == 6 and vh06g13.get("verdicts", {}).get("overall") == "H06_FIVETASK_V1_SUPPORTED" and vh06g13.get("verdicts", {}).get("RATIO_2_1_W28") == "H06G13_RATIO_2_1_W28_SUPPORTED" and vh06g13.get("verdicts", {}).get("RATIO_2_1_W56") == "H06G13_RATIO_2_1_W56_SUPPORTED", f"pass={vh06g13.get('pass')} checks={vh06g13.get('checks_passed')}/{vh06g13.get('checks_total')}")
    h06g14m = json.loads((exp / "h06_sixtask_v1" / "h06g14_manifest.json").read_text(encoding="utf-8"))
    h06g14_bad = [r for r, i in h06g14m["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06g14_root = LIB / "ARC_AOS_h06_sixtask_v1"; h06g14_ds = h06g14_root / h06g14m["dataset"]["path"]
    h06g14_ok = h06g14_ds.is_file() and raw_hash(h06g14_ds) == h06g14m["dataset"]["sha256_raw"]
    add("h06_sixtask_v1_prerun_manifest_and_dataset", len(h06g14_bad) == 0 and h06g14_ok, f"text_files={len(h06g14m['text_files'])} bad={h06g14_bad} dataset_ok={h06g14_ok}")
    h06g14_arch = check_archive("h06_sixtask_v1", exp / "h06_sixtask_v1" / "archive_manifest.csv", h06g14_root)
    vh06g14 = json.loads((exp / "h06_sixtask_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_sixtask_v1", vh06g14.get("pass") is True and vh06g14.get("checks_passed") == 6 and vh06g14.get("checks_total") == 6 and vh06g14.get("verdicts", {}).get("overall") == "H06_SIXTASK_V1_SUPPORTED" and vh06g14.get("verdicts", {}).get("RATIO_2_1_W28") == "H06G14_RATIO_2_1_W28_SUPPORTED" and vh06g14.get("verdicts", {}).get("RATIO_2_1_W56") == "H06G14_RATIO_2_1_W56_SUPPORTED", f"pass={vh06g14.get('pass')} checks={vh06g14.get('checks_passed')}/{vh06g14.get('checks_total')}")
    h06xsm = json.loads((exp / "h06_perstep_v1" / "h06xs_manifest.json").read_text(encoding="utf-8"))
    h06xs_bad = [r for r, i in h06xsm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06xs_root = LIB / "ARC_AOS_h06_perstep_v1"; h06xs_ds = h06xs_root / h06xsm["dataset"]["path"]
    h06xs_ok = h06xs_ds.is_file() and raw_hash(h06xs_ds) == h06xsm["dataset"]["sha256_raw"]
    add("h06_perstep_v1_prerun_manifest_and_dataset", len(h06xs_bad) == 0 and h06xs_ok, f"text_files={len(h06xsm['text_files'])} bad={h06xs_bad} dataset_ok={h06xs_ok}")
    h06xs_arch = check_archive("h06_perstep_v1", exp / "h06_perstep_v1" / "archive_manifest.csv", h06xs_root)
    vh06xs = json.loads((exp / "h06_perstep_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_perstep_v1", vh06xs.get("pass") is True and vh06xs.get("checks_passed") == 6 and vh06xs.get("checks_total") == 6 and vh06xs.get("verdict") == "H06_PERSTEP_PREDICTOR_NOT_FOUND_EXPLORATORY", f"pass={vh06xs.get('pass')} checks={vh06xs.get('checks_passed')}/{vh06xs.get('checks_total')}")
    h06om = json.loads((exp / "h06_order_replication_v1" / "h06o_manifest.json").read_text(encoding="utf-8"))
    h06o_bad = [r for r, i in h06om["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06o_root = LIB / "ARC_AOS_h06_order_replication_v1"; h06o_ds = h06o_root / h06om["dataset"]["path"]
    h06o_ok = h06o_ds.is_file() and raw_hash(h06o_ds) == h06om["dataset"]["sha256_raw"]
    add("h06_order_replication_prerun_manifest_and_dataset", len(h06o_bad) == 0 and h06o_ok, f"text_files={len(h06om['text_files'])} bad={h06o_bad} dataset_ok={h06o_ok}")
    h06o_arch = check_archive("h06_order_replication_v1", exp / "h06_order_replication_v1" / "archive_manifest.csv", h06o_root)
    vh06o = json.loads((exp / "h06_order_replication_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_order_replication_v1", vh06o.get("pass") is True and vh06o.get("checks_passed") == 6 and vh06o.get("checks_total") == 6 and vh06o.get("verdict") == "H06_ORDER_NOT_DRIVEN_EXPLORATORY", f"pass={vh06o.get('pass')} checks={vh06o.get('checks_passed')}/{vh06o.get('checks_total')}")
    h06ofm = json.loads((exp / "h06_order_init_factorial_v1" / "h06of_manifest.json").read_text(encoding="utf-8"))
    h06of_bad = [r for r, i in h06ofm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06of_root = LIB / "ARC_AOS_h06_order_init_factorial_v1"; h06of_ds = h06of_root / h06ofm["dataset"]["path"]
    h06of_ok = h06of_ds.is_file() and raw_hash(h06of_ds) == h06ofm["dataset"]["sha256_raw"]
    add("h06_order_init_factorial_prerun_manifest_and_dataset", len(h06of_bad) == 0 and h06of_ok, f"text_files={len(h06ofm['text_files'])} bad={h06of_bad} dataset_ok={h06of_ok}")
    h06of_arch = check_archive("h06_order_init_factorial_v1", exp / "h06_order_init_factorial_v1" / "archive_manifest.csv", h06of_root)
    vh06of = json.loads((exp / "h06_order_init_factorial_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_order_init_factorial_v1", vh06of.get("pass") is True and vh06of.get("checks_passed") == 6 and vh06of.get("checks_total") == 6 and vh06of.get("verdict") == "H06_INIT_DRIVEN_EXPLORATORY", f"pass={vh06of.get('pass')} checks={vh06of.get('checks_passed')}/{vh06of.get('checks_total')}")
    h06ism = json.loads((exp / "h06_init_structure_v1" / "h06is_manifest.json").read_text(encoding="utf-8"))
    h06is_bad = [r for r, i in h06ism["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06is_root = LIB / "ARC_AOS_h06_init_structure_v1"; h06is_ds = h06is_root / h06ism["dataset"]["path"]
    h06is_ok = h06is_ds.is_file() and raw_hash(h06is_ds) == h06ism["dataset"]["sha256_raw"]
    add("h06_init_structure_prerun_manifest_and_dataset", len(h06is_bad) == 0 and h06is_ok, f"text_files={len(h06ism['text_files'])} bad={h06is_bad} dataset_ok={h06is_ok}")
    h06is_arch = check_archive("h06_init_structure_v1", exp / "h06_init_structure_v1" / "archive_manifest.csv", h06is_root)
    vh06is = json.loads((exp / "h06_init_structure_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_init_structure_v1", vh06is.get("pass") is True and vh06is.get("checks_passed") == 6 and vh06is.get("checks_total") == 6 and vh06is.get("verdict") == "H06_VARIANCE_UNEXPLAINED_EXPLORATORY", f"pass={vh06is.get('pass')} checks={vh06is.get('checks_passed')}/{vh06is.get('checks_total')}")
    h06ia_man = json.loads((exp / "h06_init_alignment_v1" / "h06ia_manifest.json").read_text(encoding="utf-8"))
    h06ia_bad = [rel for rel, info in h06ia_man["repository_text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    add("h06_init_alignment_manifest_hashes", len(h06ia_bad) == 0, f"files={len(h06ia_man['repository_text_files'])} bad={h06ia_bad}")
    vh06ia = json.loads((exp / "h06_init_alignment_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_init_alignment_v1", vh06ia.get("pass") is True and vh06ia.get("checks_passed") == 6 and vh06ia.get("checks_total") == 6 and vh06ia.get("verdict") == "H06_INIT_ALIGNMENT_NOT_PREDICTIVE_EXPLORATORY" and vh06ia.get("new_learning_attempts") == 0, f"pass={vh06ia.get('pass')} checks={vh06ia.get('checks_passed')}/{vh06ia.get('checks_total')}")
    h06ig_man = json.loads((exp / "h06_init_gradient_v1" / "h06ig_manifest.json").read_text(encoding="utf-8"))
    h06ig_bad = [rel for rel, info in h06ig_man["repository_text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    add("h06_init_gradient_manifest_hashes", len(h06ig_bad) == 0, f"files={len(h06ig_man['repository_text_files'])} bad={h06ig_bad}")
    vh06ig = json.loads((exp / "h06_init_gradient_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_init_gradient_v1", vh06ig.get("pass") is True and vh06ig.get("checks_passed") == 6 and vh06ig.get("checks_total") == 6 and vh06ig.get("verdict") == "H06_INIT_GRADIENT_NOT_PREDICTIVE_EXPLORATORY" and vh06ig.get("new_learning_attempts") == 0, f"pass={vh06ig.get('pass')} checks={vh06ig.get('checks_passed')}/{vh06ig.get('checks_total')}")
    h06iim = json.loads((exp / "h06_init_intervention_v1" / "h06ii_manifest.json").read_text(encoding="utf-8"))
    h06ii_bad = [r for r, i in h06iim["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06ii_root = LIB / "ARC_AOS_h06_init_intervention_v1"; h06ii_ds = h06ii_root / h06iim["dataset"]["path"]
    h06ii_ok = h06ii_ds.is_file() and raw_hash(h06ii_ds) == h06iim["dataset"]["sha256_raw"]
    add("h06_init_intervention_prerun_manifest_and_dataset", len(h06ii_bad) == 0 and h06ii_ok, f"text_files={len(h06iim['text_files'])} bad={h06ii_bad} dataset_ok={h06ii_ok}")
    h06ii_arch = check_archive("h06_init_intervention_v1", exp / "h06_init_intervention_v1" / "archive_manifest.csv", h06ii_root)
    vh06ii = json.loads((exp / "h06_init_intervention_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_init_intervention_v1", vh06ii.get("pass") is True and vh06ii.get("checks_passed") == 6 and vh06ii.get("checks_total") == 6 and vh06ii.get("verdict") == "H06_ALIGNMENT_NOT_CAUSAL_EXPLORATORY", f"pass={vh06ii.get('pass')} checks={vh06ii.get('checks_passed')}/{vh06ii.get('checks_total')}")
    h06orm = json.loads((exp / "h06_order_init_replicated_v1" / "h06or_manifest.json").read_text(encoding="utf-8"))
    h06or_bad = [r for r, i in h06orm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06or_root = LIB / "ARC_AOS_h06_order_init_replicated_v1"; h06or_ds = h06or_root / h06orm["dataset"]["path"]
    h06or_ok = h06or_ds.is_file() and raw_hash(h06or_ds) == h06orm["dataset"]["sha256_raw"]
    add("h06_order_init_replicated_prerun_manifest_and_dataset", len(h06or_bad) == 0 and h06or_ok, f"text_files={len(h06orm['text_files'])} bad={h06or_bad} dataset_ok={h06or_ok}")
    h06or_arch = check_archive("h06_order_init_replicated_v1", exp / "h06_order_init_replicated_v1" / "archive_manifest.csv", h06or_root)
    vh06or = json.loads((exp / "h06_order_init_replicated_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_order_init_replicated_v1", vh06or.get("pass") is True and vh06or.get("checks_passed") == 6 and vh06or.get("checks_total") == 6 and vh06or.get("verdict") == "H06_MIXED_EXPLORATORY", f"pass={vh06or.get('pass')} checks={vh06or.get('checks_passed')}/{vh06or.get('checks_total')}")
    h06rmm = json.loads((exp / "h06_replay_movecost_v1" / "h06rm_manifest.json").read_text(encoding="utf-8"))
    h06rm_bad = [r for r, i in h06rmm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rm_root = LIB / "ARC_AOS_h06_replay_movecost_v1"; h06rm_ds = h06rm_root / h06rmm["dataset"]["path"]
    h06rm_ok = h06rm_ds.is_file() and raw_hash(h06rm_ds) == h06rmm["dataset"]["sha256_raw"]
    add("h06_replay_movecost_prerun_manifest_and_dataset", len(h06rm_bad) == 0 and h06rm_ok, f"text_files={len(h06rmm['text_files'])} bad={h06rm_bad} dataset_ok={h06rm_ok}")
    h06rm_arch = check_archive("h06_replay_movecost_v1", exp / "h06_replay_movecost_v1" / "archive_manifest.csv", h06rm_root)
    vh06rm = json.loads((exp / "h06_replay_movecost_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_replay_movecost_v1", vh06rm.get("pass") is True and vh06rm.get("checks_passed") == 6 and vh06rm.get("checks_total") == 6 and vh06rm.get("verdicts", {}).get("overall") == "H06_REPLAY_MOVECOST_V1_NOT_SUPPORTED" and vh06rm.get("verdicts", {}).get("movement_adds") == "H06_MOVEMENT_ADDS_NOT_SUPPORTED", f"pass={vh06rm.get('pass')} checks={vh06rm.get('checks_passed')}/{vh06rm.get('checks_total')}")
    h06jbm = json.loads((exp / "h06_joint_budget_replay_v1" / "h06jb_manifest.json").read_text(encoding="utf-8"))
    h06jb_bad = [r for r, i in h06jbm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06jb_root = LIB / "ARC_AOS_h06_joint_budget_replay_v1"; h06jb_ds = h06jb_root / h06jbm["dataset"]["path"]
    h06jb_ok = h06jb_ds.is_file() and raw_hash(h06jb_ds) == h06jbm["dataset"]["sha256_raw"]
    add("h06_joint_budget_replay_prerun_manifest_and_dataset", len(h06jb_bad) == 0 and h06jb_ok, f"text_files={len(h06jbm['text_files'])} bad={h06jb_bad} dataset_ok={h06jb_ok}")
    h06jb_arch = check_archive("h06_joint_budget_replay_v1", exp / "h06_joint_budget_replay_v1" / "archive_manifest.csv", h06jb_root)
    vh06jb = json.loads((exp / "h06_joint_budget_replay_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_joint_budget_replay_v1", vh06jb.get("pass") is True and vh06jb.get("checks_passed") == 6 and vh06jb.get("checks_total") == 6 and vh06jb.get("verdicts", {}).get("overall") == "H06_JOINT_BUDGET_REPLAY_V1_NOT_SUPPORTED" and vh06jb.get("verdicts", {}).get("joint_adds") == "H06_JOINT_ADDS_NOT_SUPPORTED", f"pass={vh06jb.get('pass')} checks={vh06jb.get('checks_passed')}/{vh06jb.get('checks_total')}")
    h06osm = json.loads((exp / "h06_order_init_replicated_v2" / "h06os_manifest.json").read_text(encoding="utf-8"))
    h06os_bad = [r for r, i in h06osm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06os_root = LIB / "ARC_AOS_h06_order_init_replicated_v2"; h06os_ds = h06os_root / h06osm["dataset"]["path"]
    h06os_ok = h06os_ds.is_file() and raw_hash(h06os_ds) == h06osm["dataset"]["sha256_raw"]
    add("h06_order_init_replicated_v2_prerun_manifest_and_dataset", len(h06os_bad) == 0 and h06os_ok, f"text_files={len(h06osm['text_files'])} bad={h06os_bad} dataset_ok={h06os_ok}")
    h06os_arch = check_archive("h06_order_init_replicated_v2", exp / "h06_order_init_replicated_v2" / "archive_manifest.csv", h06os_root)
    vh06os = json.loads((exp / "h06_order_init_replicated_v2" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_order_init_replicated_v2", vh06os.get("pass") is True and vh06os.get("checks_passed") == 6 and vh06os.get("checks_total") == 6 and vh06os.get("verdict") == "H06_MIXED_EXPLORATORY", f"pass={vh06os.get('pass')} checks={vh06os.get('checks_passed')}/{vh06os.get('checks_total')}")
    h06oim = json.loads((exp / "h06_order_cond_intervention_v1" / "h06oi_manifest.json").read_text(encoding="utf-8"))
    h06oi_bad = [r for r, i in h06oim["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06oi_root = LIB / "ARC_AOS_h06_order_cond_intervention_v1"; h06oi_ds = h06oi_root / h06oim["dataset"]["path"]
    h06oi_ok = h06oi_ds.is_file() and raw_hash(h06oi_ds) == h06oim["dataset"]["sha256_raw"]
    add("h06_order_cond_intervention_prerun_manifest_and_dataset", len(h06oi_bad) == 0 and h06oi_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06oim["text_files"]), h06oi_bad, h06oi_ok))
    h06oi_arch = check_archive("h06_order_cond_intervention_v1", exp / "h06_order_cond_intervention_v1" / "archive_manifest.csv", h06oi_root)
    vh06oi = json.loads((exp / "h06_order_cond_intervention_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_order_cond_intervention_v1", vh06oi.get("pass") is True and vh06oi.get("checks_passed") == 6 and vh06oi.get("checks_total") == 6 and vh06oi.get("verdict") == "H06_ORDER_COND_ALIGNMENT_CAUSAL_EXPLORATORY", "pass=%s checks=%s/%s" % (vh06oi.get("pass"), vh06oi.get("checks_passed"), vh06oi.get("checks_total")))
    h06ojm = json.loads((exp / "h06_order_cond_intervention_v2" / "h06oj_manifest.json").read_text(encoding="utf-8"))
    h06oj_bad = [r for r, i in h06ojm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06oj_root = LIB / "ARC_AOS_h06_order_cond_intervention_v2"; h06oj_ds = h06oj_root / h06ojm["dataset"]["path"]
    h06oj_ok = h06oj_ds.is_file() and raw_hash(h06oj_ds) == h06ojm["dataset"]["sha256_raw"]
    add("h06_order_cond_intervention_v2_prerun_manifest_and_dataset", len(h06oj_bad) == 0 and h06oj_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06ojm["text_files"]), h06oj_bad, h06oj_ok))
    h06oj_arch = check_archive("h06_order_cond_intervention_v2", exp / "h06_order_cond_intervention_v2" / "archive_manifest.csv", h06oj_root)
    vh06oj = json.loads((exp / "h06_order_cond_intervention_v2" / "verification.json").read_text(encoding="utf-8"))
    h06oj_ana = json.loads((exp / "h06_order_cond_intervention_v2" / "analysis.json").read_text(encoding="utf-8"))
    add("verification_h06_order_cond_intervention_v2", vh06oj.get("pass") is True and vh06oj.get("checks_passed") == 6 and vh06oj.get("checks_total") == 6 and h06oj_ana.get("verdicts", {}).get("overall") == "H06_ORDER_COND_ALIGNMENT_ROBUST_EXPLORATORY" and h06oj_ana.get("verdicts", {}).get("subspace_prediction") == "H06_ALIGNED_SUBSPACE_PREDICTS_EXPLORATORY", "pass=%s checks=%s/%s (verdicts from analysis; verification summary field new_learning_attempts is a stale template literal, documented erratum)" % (vh06oj.get("pass"), vh06oj.get("checks_passed"), vh06oj.get("checks_total")))
    h06okm = json.loads((exp / "h06_rank1_intervention_v1" / "h06ok_manifest.json").read_text(encoding="utf-8"))
    h06ok_bad = [r for r, i in h06okm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06ok_root = LIB / "ARC_AOS_h06_rank1_intervention_v1"; h06ok_ds = h06ok_root / h06okm["dataset"]["path"]
    h06ok_ok = h06ok_ds.is_file() and raw_hash(h06ok_ds) == h06okm["dataset"]["sha256_raw"]
    add("h06_rank1_intervention_prerun_manifest_and_dataset", len(h06ok_bad) == 0 and h06ok_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06okm["text_files"]), h06ok_bad, h06ok_ok))
    h06ok_arch = check_archive("h06_rank1_intervention_v1", exp / "h06_rank1_intervention_v1" / "archive_manifest.csv", h06ok_root)
    vh06ok = json.loads((exp / "h06_rank1_intervention_v1" / "verification.json").read_text(encoding="utf-8"))
    h06ok_ana = json.loads((exp / "h06_rank1_intervention_v1" / "analysis.json").read_text(encoding="utf-8"))
    add("verification_h06_rank1_intervention_v1", vh06ok.get("pass") is True and vh06ok.get("checks_passed") == 6 and vh06ok.get("checks_total") == 6 and h06ok_ana.get("verdicts", {}).get("overall") == "H06_RANK1_NO_DIRECTION_IDENTIFIED_EXPLORATORY", "pass=%s checks=%s/%s" % (vh06ok.get("pass"), vh06ok.get("checks_passed"), vh06ok.get("checks_total")))
    add("verification_h06_seed_variance_v2", vh06sv.get("pass") is True and vh06sv.get("checks_passed") == 6 and vh06sv.get("checks_total") == 6 and h06sv_ana.get("verdicts", {}).get("overall") == "H06_MULTIVARIATE_3FEAT_NOT_SUPPORTED_EXPLORATORY" and abs(float(h06sv_ana.get("criteria", {}).get("loo_spearman", 0.0)) - 0.22406015037593985) < 1e-9 and abs(float(h06sv_ana.get("criteria", {}).get("loo_r2", 0.0)) + 0.03273428989891536) < 1e-9, f"pass={vh06sv.get('pass')} checks={vh06sv.get('checks_passed')}/{vh06sv.get('checks_total')}")
    h08cm = json.loads((exp / "h08_autonomous_basis_v3" / "h08c_manifest.json").read_text(encoding="utf-8"))
    h08c_bad = [r for r, i in h08cm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h08c_root = LIB / "ARC_AOS_h08_autonomous_basis_v3"; h08c_ds = h08c_root / h08cm["dataset"]["path"]
    h08c_ok = h08c_ds.is_file() and raw_hash(h08c_ds) == h08cm["dataset"]["sha256_raw"]
    add("h08_autonomous_basis_v3_prerun_manifest_and_dataset", len(h08c_bad) == 0 and h08c_ok, f"text_files={len(h08cm['text_files'])} bad={h08c_bad} dataset_ok={h08c_ok}")
    h08c_arch = check_archive("h08_autonomous_basis_v3", exp / "h08_autonomous_basis_v3" / "archive_manifest.csv", h08c_root)


    h15t_manifest = json.loads((exp / "h15_tuned_tf_pilot_v1" / "h15_tuned_manifest.json").read_text(encoding="utf-8"))
    h15t_bad = [rel for rel, info in h15t_manifest["text_files"].items()
                if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    h15t_root = LIB / "ARC_AOS_h15_tuned_tf_v1"
    h15t_ds = h15t_root / h15t_manifest["dataset"]["path"]
    h15t_ds_ok = h15t_ds.is_file() and raw_hash(h15t_ds) == h15t_manifest["dataset"]["sha256_raw"]
    add("h15_tuned_prerun_manifest_and_dataset", len(h15t_bad) == 0 and h15t_ds_ok,
        f"text_files={len(h15t_manifest['text_files'])} bad={h15t_bad} dataset_ok={h15t_ds_ok}")
    h15t_arch = check_archive("h15_tuned_tf_v1", exp / "h15_tuned_tf_pilot_v1" / "archive_manifest.csv", h15t_root)

    # 3. Datasets and pre-run raw files.
    check_dataset("phase1", p1_root, {"explore": p1_manifest["dataset"]})
    check_dataset("kernel_v1", k_root, kernel_manifest["datasets"])
    check_dataset("phase2_fusion_v1", p2_root, phase2_manifest["datasets"])

    binary_bad = []
    for rel, expected in diag_manifest["binary_files"].items():
        if rel == "archive_manifest.csv":
            p = exp / "phase_01_exploration" / "archive_manifest.csv"
        else:
            p = p1_root / rel
        if not p.is_file() or raw_hash(p) != expected:
            binary_bad.append(rel)
    add("diagnostic_binary_files_raw_hashes", len(binary_bad) == 0,
        f"files={len(diag_manifest['binary_files'])} bad={binary_bad}")

    pre_bad = []
    for rel, info in kernel_manifest.get("pre_run_files_raw", {}).items():
        p = REPO / rel
        if not p.is_file() or p.stat().st_size != info["bytes"] or raw_hash(p) != info["sha256_raw"]:
            pre_bad.append(rel)
    add("kernel_pre_run_files_raw_hashes", len(pre_bad) == 0,
        f"files={len(kernel_manifest.get('pre_run_files_raw', {}))} bad={pre_bad}")

    # 4. Full external archive verification.
    p1_arch = check_archive("phase1", exp / "phase_01_exploration" / "archive_manifest.csv", p1_root)
    k_arch = check_archive("kernel_v1", exp / "phase_01_kernel_v1" / "archive_manifest.csv", k_root)
    p2_arch = check_archive("phase2_fusion_v1", exp / "phase_02_fusion_v1" / "archive_manifest.csv", p2_root)

    # 5. Prior independent verification results.
    v0 = json.loads((exp / "phase_00_validation" / "verification.json").read_text(encoding="utf-8"))
    v1 = json.loads((exp / "phase_01_exploration" / "verification.json").read_text(encoding="utf-8"))
    vd = json.loads((exp / "phase_01_diagnostic_v1" / "verification.json").read_text(encoding="utf-8"))
    vk = json.loads((exp / "phase_01_kernel_v1" / "verification.json").read_text(encoding="utf-8"))
    v2 = json.loads((exp / "phase_02_fusion_v1" / "verification.json").read_text(encoding="utf-8"))
    vh = json.loads((exp / "h01_one_step_square_v1" / "verification.json").read_text(encoding="utf-8"))
    v13 = json.loads((exp / "h13_memory_accounting_v1" / "verification.json").read_text(encoding="utf-8"))
    v12 = json.loads((exp / "h12_inference_cost_v1" / "verification.json").read_text(encoding="utf-8"))
    v05 = json.loads((exp / "h05_circuit_specialization_v1" / "verification.json").read_text(encoding="utf-8"))
    v03 = json.loads((exp / "h03_intermittent_plasticity_v1" / "verification.json").read_text(encoding="utf-8"))
    v04 = json.loads((exp / "h04_h06_aggregation_cost_v1" / "verification.json").read_text(encoding="utf-8"))
    v14 = json.loads((exp / "h14_path_optimization_v1" / "verification.json").read_text(encoding="utf-8"))
    v14c = json.loads((exp / "h14_circuit_interventions_v2" / "verification.json").read_text(encoding="utf-8"))
    v12c = json.loads((exp / "r12_circuit_reuse_v1" / "verification.json").read_text(encoding="utf-8"))
    v12c2 = json.loads((exp / "r12_circuit_reuse_v2" / "verification.json").read_text(encoding="utf-8"))
    v11r = json.loads((exp / "r11_rule_agreement_v1" / "verification.json").read_text(encoding="utf-8"))
    v08 = json.loads((exp / "h08_h09_basis_composite_v1" / "verification.json").read_text(encoding="utf-8"))
    v15 = json.loads((exp / "h15_looped_tf_pilot_v1" / "verification.json").read_text(encoding="utf-8"))
    v15s = json.loads((exp / "h15_scaling_pilot_v1" / "verification.json").read_text(encoding="utf-8"))
    v11 = json.loads((exp / "h11_token_io_parity_v1" / "verification.json").read_text(encoding="utf-8"))
    v15t = json.loads((exp / "h15_tuned_tf_pilot_v1" / "verification.json").read_text(encoding="utf-8"))
    v11l = json.loads((exp / "h11_last_token_v1" / "verification.json").read_text(encoding="utf-8"))
    v10 = json.loads((exp / "h10_jepa_structure_v1" / "verification.json").read_text(encoding="utf-8"))
    v10a = json.loads((exp / "h10_arc_jepa_v1" / "verification.json").read_text(encoding="utf-8"))
    v11v = json.loads((exp / "h11_vocab_v1" / "verification.json").read_text(encoding="utf-8"))
    v11f = json.loads((exp / "h11_first_token_v1" / "verification.json").read_text(encoding="utf-8"))
    v15ma = json.loads((exp / "h15_multiarch_v1" / "verification.json").read_text(encoding="utf-8"))
    v15g = json.loads((exp / "h15_gru_v1" / "verification.json").read_text(encoding="utf-8"))
    v15t = json.loads((exp / "h15_tuned_tf_pilot_v1" / "verification.json").read_text(encoding="utf-8"))
    v15tf = json.loads((exp / "h15_transformer_v1" / "verification.json").read_text(encoding="utf-8"))
    v15tt = json.loads((exp / "h15_transformer_tuned_v1" / "verification.json").read_text(encoding="utf-8"))
    v15l = json.loads((exp / "h15_lstm_v1" / "verification.json").read_text(encoding="utf-8"))
    v11lang = json.loads((exp / "h11_language_v1" / "verification.json").read_text(encoding="utf-8"))
    v03a = json.loads((exp / "h03_anomaly_plasticity_v1" / "verification.json").read_text(encoding="utf-8"))
    v08b = json.loads((exp / "h08_autonomous_basis_v2" / "verification.json").read_text(encoding="utf-8"))
    v15x = json.loads((exp / "h15_extra_arch_v1" / "verification.json").read_text(encoding="utf-8"))
    v10v2 = json.loads((exp / "h10_arc_jepa_v2" / "verification.json").read_text(encoding="utf-8"))
    v11m = json.loads((exp / "h11_markov_v1" / "verification.json").read_text(encoding="utf-8"))
    v15ms = json.loads((exp / "h15_multiscale_v1" / "verification.json").read_text(encoding="utf-8"))
    v11kv = json.loads((exp / "h11_kv_comparison_v1" / "verification.json").read_text(encoding="utf-8"))
    v06s = json.loads((exp / "h06_sharing_intervention_v1" / "verification.json").read_text(encoding="utf-8"))
    v11a = json.loads((exp / "h11_assoc_kv_v1" / "verification.json").read_text(encoding="utf-8"))
    v15tm = json.loads((exp / "h15_tuned_multiarch_v1" / "verification.json").read_text(encoding="utf-8"))
    v15ttf = json.loads((exp / "h15_tuned_transformer_v1" / "verification.json").read_text(encoding="utf-8"))
    v11ag = json.loads((exp / "h11_agreement_v1" / "verification.json").read_text(encoding="utf-8"))
    v15tsr = json.loads((exp / "h15_tuned_ssm_rwkv_v1" / "verification.json").read_text(encoding="utf-8"))
    v06ms = json.loads((exp / "h06_multitask_sharing_v1" / "verification.json").read_text(encoding="utf-8"))
    v10r3 = json.loads((exp / "h10_rule_consistency_v3" / "verification.json").read_text(encoding="utf-8"))
    v11gr = json.loads((exp / "h11_grammar_v1" / "verification.json").read_text(encoding="utf-8"))
    v15lsc = json.loads((exp / "h15_tuned_lstm_scaling_v1" / "verification.json").read_text(encoding="utf-8"))
    v11st = json.loads((exp / "h11_story_qa_v1" / "verification.json").read_text(encoding="utf-8"))
    v11sq2 = json.loads((exp / "h11_story_qa_v2" / "verification.json").read_text(encoding="utf-8"))
    v10rot = json.loads((exp / "h10_rotation_rule_v4" / "verification.json").read_text(encoding="utf-8"))
    v06ps = json.loads((exp / "h06_partial_sharing_v2" / "verification.json").read_text(encoding="utf-8"))
    v15tfs = json.loads((exp / "h15_tuned_transformer_scaling_v2" / "verification.json").read_text(encoding="utf-8"))
    v08d = json.loads((exp / "h08_autonomous_basis_v4" / "verification.json").read_text(encoding="utf-8"))
    v10ref = json.loads((exp / "h10_reflection_rule_v5" / "verification.json").read_text(encoding="utf-8"))
    vrlrp = json.loads((exp / "rl_reward_provision_v1" / "verification.json").read_text(encoding="utf-8"))
    v11srl = json.loads((exp / "h11_story_rl_v1" / "verification.json").read_text(encoding="utf-8"))
    vrlp2 = json.loads((exp / "rl_reward_provision_v2" / "verification.json").read_text(encoding="utf-8"))
    vh06rl = json.loads((exp / "h06_rl_task_scheduling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh08rl = json.loads((exp / "h08_rl_basis_transfer_v5" / "verification.json").read_text(encoding="utf-8"))
    vh15gsc = json.loads((exp / "h15_tuned_gru_scaling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh11rel = json.loads((exp / "h11_twohop_relqa_v1" / "verification.json").read_text(encoding="utf-8"))
    vh17f = json.loads((exp / "r17_function_count_scaling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh17m = json.loads((exp / "r17_multiarch_function_scaling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh11rc = json.loads((exp / "h11_twohop_relqa_curriculum_v2" / "verification.json").read_text(encoding="utf-8"))
    vh10rl = json.loads((exp / "h10_rl_rotation_rule_v6" / "verification.json").read_text(encoding="utf-8"))
    vh06rlm = json.loads((exp / "h06_rl_movement_scheduling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06rr = json.loads((exp / "h06_rl_rehearsal_scheduling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh11cot = json.loads((exp / "h11_relqa_cot_rl_v1" / "verification.json").read_text(encoding="utf-8"))
    vh11mct = json.loads((exp / "h11_relqa_mixed_cot_rl_v2" / "verification.json").read_text(encoding="utf-8"))
    vh10d4 = json.loads((exp / "h10_d4_rl_rule_scheduling_v1" / "verification.json").read_text(encoding="utf-8"))
    vr12v3 = json.loads((exp / "r12_cumulative_circuit_reuse_v3" / "verification.json").read_text(encoding="utf-8"))
    vh15lm = json.loads((exp / "h15_large_multiarch_scaling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh08bs = json.loads((exp / "h08_rl_basis_selection_v6" / "verification.json").read_text(encoding="utf-8"))
    vh11act = json.loads((exp / "h11_relqa_anneal_cot_rl_v3" / "verification.json").read_text(encoding="utf-8"))
    vh10d4j = json.loads((exp / "h10_d4_jepa_rl_rule_v2" / "verification.json").read_text(encoding="utf-8"))
    vh16sc = json.loads((exp / "h16_sync_coupled_v1" / "verification.json").read_text(encoding="utf-8"))
    vh16v2 = json.loads((exp / "h16_sync_coupled_v2" / "verification.json").read_text(encoding="utf-8"))
    vh06rpl = json.loads((exp / "h06_rl_replay_scheduling_v1" / "verification.json").read_text(encoding="utf-8"))
    vh16v3 = json.loads((exp / "h16_sync_coupled_v3" / "verification.json").read_text(encoding="utf-8"))
    vh16v4 = json.loads((exp / "h16_sync_coupled_v4" / "verification.json").read_text(encoding="utf-8"))
    vh16v5 = json.loads((exp / "h16_sync_coupled_v5" / "verification.json").read_text(encoding="utf-8"))
    vh16v6 = json.loads((exp / "h16_sync_coupled_v6" / "verification.json").read_text(encoding="utf-8"))
    vh16v7 = json.loads((exp / "h16_sync_coupled_v7" / "verification.json").read_text(encoding="utf-8"))
    vh16v8 = json.loads((exp / "h16_sync_replay_v8" / "verification.json").read_text(encoding="utf-8"))
    vh16v9 = json.loads((exp / "h16_sync_replay_v9" / "verification.json").read_text(encoding="utf-8"))
    vh06pg = json.loads((exp / "h06_rl_plasticity_gating_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06ju = json.loads((exp / "h06_joint_upper_bound_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06gb = json.loads((exp / "h06_gradient_balancing_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06rt = json.loads((exp / "h06_replay_ratio_v1" / "verification.json").read_text(encoding="utf-8"))
    vh16v10 = json.loads((exp / "h16_sync_coupled_v10" / "verification.json").read_text(encoding="utf-8"))
    vh06jl = json.loads((exp / "h06_joint_long_budget_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06rb = json.loads((exp / "h06_joint_budget_robustness_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06gm = json.loads((exp / "h06_gate_margin_seed_factors_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06tp = json.loads((exp / "h06_trajectory_predictors_v1" / "verification.json").read_text(encoding="utf-8"))
    vh06fd = json.loads((exp / "h06_finer_diagnostics_v1" / "verification.json").read_text(encoding="utf-8"))
    vh16v18 = json.loads((exp / "h16_sync_coupled_v18" / "verification.json").read_text(encoding="utf-8"))
    v08c = json.loads((exp / "h08_autonomous_basis_v3" / "verification.json").read_text(encoding="utf-8"))

    add("verification_phase0", v0.get("status") == "PASS" and v0.get("failed") == [] and v0.get("checks") == 49,
        f"status={v0.get('status')} checks={v0.get('checks')} failed={v0.get('failed')}")
    add("verification_phase1_exploration",
        v1.get("status") == "PASS" and v1.get("failed") == [] and v1.get("checks") == 15,
        f"status={v1.get('status')} checks={v1.get('checks')} failed={v1.get('failed')}")
    add("verification_diagnostic",
        vd.get("status") == "PASS" and vd.get("failed") == [] and vd.get("checks") == 11
        and vd.get("diagnostic_verdict_recomputed") == "FUNCTION_EVALUATION_DOMINATED",
        f"status={vd.get('status')} checks={vd.get('checks')} verdict={vd.get('diagnostic_verdict_recomputed')}")
    add("verification_kernel_v1",
        vk.get("pass") is True and vk.get("checks_passed") == 20 and vk.get("checks_total") == 20
        and vk.get("explore_gate") == "PASS"
        and vk.get("selected_cell") == {"cell_width": 56, "family": "nonpolynomial"}
        and vk.get("confirm_decision") == "PASS" and vk.get("major_decision") == "PASS",
        f"pass={vk.get('pass')} checks={vk.get('checks_passed')}/{vk.get('checks_total')} "
        f"cell={vk.get('selected_cell')} confirm={vk.get('confirm_decision')} major={vk.get('major_decision')}")
    add("verification_phase2_fusion_v1",
        v2.get("pass") is True and v2.get("checks_passed") == 17 and v2.get("checks_total") == 17
        and v2.get("explore_gate") == "PASS" and v2.get("selected_arm") == "CAUSAL"
        and v2.get("confirm_decision") == "PASS" and v2.get("major_decision") == "PASS",
        f"pass={v2.get('pass')} checks={v2.get('checks_passed')}/{v2.get('checks_total')} "
        f"arm={v2.get('selected_arm')} confirm={v2.get('confirm_decision')} major={v2.get('major_decision')}")
    add("verification_h01",
        vh.get("pass") is True and vh.get("checks_passed") == 7 and vh.get("checks_total") == 7
        and vh.get("new_learning_attempts") == 0,
        f"pass={vh.get('pass')} checks={vh.get('checks_passed')}/{vh.get('checks_total')}")
    add("verification_h13",
        v13.get("pass") is True and v13.get("checks_passed") == 7 and v13.get("checks_total") == 7
        and v13.get("new_learning_attempts") == 0,
        f"pass={v13.get('pass')} checks={v13.get('checks_passed')}/{v13.get('checks_total')}")
    add("verification_h12",
        v12.get("pass") is True and v12.get("checks_passed") == 9 and v12.get("checks_total") == 9
        and v12.get("new_learning_attempts") == 0,
        f"pass={v12.get('pass')} checks={v12.get('checks_passed')}/{v12.get('checks_total')}")
    add("verification_h05",
        v05.get("pass") is True and v05.get("checks_passed") == 8 and v05.get("checks_total") == 8
        and v05.get("new_learning_attempts") == 0,
        f"pass={v05.get('pass')} checks={v05.get('checks_passed')}/{v05.get('checks_total')}")
    add("verification_h03",
        v03.get("pass") is True and v03.get("checks_passed") == 7 and v03.get("checks_total") == 7
        and v03.get("new_learning_attempts") == 36,
        f"pass={v03.get('pass')} checks={v03.get('checks_passed')}/{v03.get('checks_total')}")
    add("verification_h04_h06",
        v04.get("pass") is True and v04.get("checks_passed") == 7 and v04.get("checks_total") == 7
        and v04.get("new_learning_attempts") == 48
        and v04.get("h04_verdict") == "H04_CAUSAL_AGGREGATION_SUPPORTED"
        and v04.get("h06_proxy_verdict") == "H06_WIRING_PROXY_REDUCED",
        f"pass={v04.get('pass')} checks={v04.get('checks_passed')}/{v04.get('checks_total')}")
    add("verification_h14",
        v14.get("pass") is True and v14.get("checks_passed") == 6 and v14.get("checks_total") == 6
        and v14.get("new_learning_attempts") == 0
        and v14.get("verdict") == "H14_PATH_OPTIMIZATION_SUPPORTED",
        f"pass={v14.get('pass')} checks={v14.get('checks_passed')}/{v14.get('checks_total')}")
    add("verification_h14_circuit_interventions", v14c.get("pass") is True and v14c.get("checks_passed") == 6 and v14c.get("checks_total") == 6 and v14c.get("new_learning_attempts") == 0 and v14c.get("h04_verdict") == "H04_CIRCUIT_SHARING_NOT_SUPPORTED" and v14c.get("h14_verdict") == "H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED", f"pass={v14c.get('pass')} checks={v14c.get('checks_passed')}/{v14c.get('checks_total')}")
    add("verification_r12_circuit_reuse", v12c.get("pass") is True and v12c.get("checks_passed") == 5 and v12c.get("checks_total") == 5 and v12c.get("new_learning_attempts") == 0 and v12c.get("verdict") == "R12_CIRCUIT_REUSE_SUPPORTED", f"pass={v12c.get('pass')} checks={v12c.get('checks_passed')}/{v12c.get('checks_total')}")
    add("verification_r12_circuit_reuse_v2", v12c2.get("pass") is True and v12c2.get("checks_passed") == 5 and v12c2.get("checks_total") == 5 and v12c2.get("new_learning_attempts") == 0 and v12c2.get("verdict") == "R12_CIRCUIT_REUSE_V2_SUPPORTED", f"pass={v12c2.get('pass')} checks={v12c2.get('checks_passed')}/{v12c2.get('checks_total')}")
    add("verification_r11_rule_agreement", v11r.get("pass") is True and v11r.get("checks_passed") == 4 and v11r.get("checks_total") == 4 and v11r.get("new_learning_attempts") == 0 and v11r.get("verdict") == "R11_STATE_RULE_DISSOCIATION_SUPPORTED", f"pass={v11r.get('pass')} checks={v11r.get('checks_passed')}/{v11r.get('checks_total')}")
    add("verification_h08_h09",
        v08.get("pass") is True and v08.get("checks_passed") == 6 and v08.get("checks_total") == 6
        and v08.get("new_learning_attempts") == 9
        and v08.get("h09_verdict") == "H09_BASIS_REUSE_SUPPORTED"
        and v08.get("h08_verdict") == "H08_AUTONOMOUS_BASIS_NOT_VERIFIED",
        f"pass={v08.get('pass')} checks={v08.get('checks_passed')}/{v08.get('checks_total')}")
    add("verification_h15",
        v15.get("pass") is True and v15.get("checks_passed") == 6 and v15.get("checks_total") == 6
        and v15.get("new_learning_attempts") == 6
        and v15.get("verdict") == "H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED",
        f"pass={v15.get('pass')} checks={v15.get('checks_passed')}/{v15.get('checks_total')}")
    add("verification_h15_scaling",
        v15s.get("pass") is True and v15s.get("checks_passed") == 6 and v15s.get("checks_total") == 6
        and v15s.get("new_learning_attempts") == 9
        and v15s.get("verdict") == "H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED",
        f"pass={v15s.get('pass')} checks={v15s.get('checks_passed')}/{v15s.get('checks_total')}")
    add("verification_h11",
        v11.get("pass") is True and v11.get("checks_passed") == 6 and v11.get("checks_total") == 6
        and v11.get("new_learning_attempts") == 3
        and v11.get("verdict") == "H11_PARITY_NOT_LEARNED",
        f"pass={v11.get('pass')} checks={v11.get('checks_passed')}/{v11.get('checks_total')}")
    add("verification_h15_tuned",
        v15t.get("pass") is True and v15t.get("checks_passed") == 6 and v15t.get("checks_total") == 6
        and v15t.get("new_learning_attempts") == 9
        and v15t.get("verdict") == "H15_TUNED_ARC_PARAM_EFFICIENT_NOT_SUPPORTED",
        f"pass={v15t.get('pass')} checks={v15t.get('checks_passed')}/{v15t.get('checks_total')}")
    add("verification_h11_last", v11l.get("pass") is True and v11l.get("checks_passed") == 6 and v11l.get("checks_total") == 6 and v11l.get("new_learning_attempts") == 3 and v11l.get("verdict") == "H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED", f"pass={v11l.get('pass')} checks={v11l.get('checks_passed')}/{v11l.get('checks_total')}")
    add("verification_h10", v10.get("pass") is True and v10.get("checks_passed") == 6 and v10.get("checks_total") == 6 and v10.get("new_learning_attempts") == 6 and v10.get("verdict") == "H10_JEPA_AUX_NOT_SUPPORTED", f"pass={v10.get('pass')} checks={v10.get('checks_passed')}/{v10.get('checks_total')}")
    add("verification_h10_arc", v10a.get("pass") is True and v10a.get("checks_passed") == 6 and v10a.get("checks_total") == 6 and v10a.get("new_learning_attempts") == 6 and v10a.get("verdict") == "H10_ARC_JEPA_NOT_SUPPORTED", f"pass={v10a.get('pass')} checks={v10a.get('checks_passed')}/{v10a.get('checks_total')}")
    add("verification_h11_vocab", v11v.get("pass") is True and v11v.get("checks_passed") == 6 and v11v.get("checks_total") == 6 and v11v.get("new_learning_attempts") == 3 and v11v.get("verdict") == "H11_VOCAB_LENGTH_GENERALIZATION_SUPPORTED", f"pass={v11v.get('pass')} checks={v11v.get('checks_passed')}/{v11v.get('checks_total')}")
    add("verification_h11_first", v11f.get("pass") is True and v11f.get("checks_passed") == 6 and v11f.get("checks_total") == 6 and v11f.get("new_learning_attempts") == 3 and v11f.get("verdict") == "H11_FIRST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED", f"pass={v11f.get('pass')} checks={v11f.get('checks_passed')}/{v11f.get('checks_total')}")
    add("verification_h15_multiarch", v15ma.get("pass") is True and v15ma.get("checks_passed") == 6 and v15ma.get("checks_total") == 6 and v15ma.get("new_learning_attempts") == 12 and v15ma.get("h15_quality_verdict") == "H15_MULTIARCH_QUALITY_SUPPORTED" and v15ma.get("h15_param_mac_verdict") == "H15_MULTIARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15ma.get('pass')} checks={v15ma.get('checks_passed')}/{v15ma.get('checks_total')}")
    add("verification_h15_gru", v15g.get("pass") is True and v15g.get("checks_passed") == 6 and v15g.get("checks_total") == 6 and v15g.get("new_learning_attempts") == 9 and v15g.get("h15_quality_verdict") == "H15_RNN_ARC_QUALITY_SUPPORTED" and v15g.get("h15_param_efficiency_verdict") == "H15_RNN_ARC_PARAM_EFFICIENCY_NOT_SUPPORTED", f"pass={v15g.get('pass')} checks={v15g.get('checks_passed')}/{v15g.get('checks_total')}")
    add("verification_h15_transformer", v15tf.get("pass") is True and v15tf.get("checks_passed") == 6 and v15tf.get("checks_total") == 6 and v15tf.get("new_learning_attempts") == 6 and v15tf.get("h15_quality_verdict") == "H15_TRANSFORMER_ARC_QUALITY_SUPPORTED" and v15tf.get("h15_param_efficiency_verdict") == "H15_TRANSFORMER_ARC_PARAM_EFFICIENCY_SUPPORTED", f"pass={v15tf.get('pass')} checks={v15tf.get('checks_passed')}/{v15tf.get('checks_total')}")
    add("verification_h15_transformer_tuned", v15tt.get("pass") is True and v15tt.get("checks_passed") == 6 and v15tt.get("checks_total") == 6 and v15tt.get("new_learning_attempts") == 12 and v15tt.get("h15_quality_verdict") == "H15_TF_TUNED_ARC_QUALITY_SUPPORTED" and v15tt.get("h15_param_efficiency_verdict") == "H15_TF_TUNED_ARC_PARAM_EFFICIENCY_SUPPORTED", f"pass={v15tt.get('pass')} checks={v15tt.get('checks_passed')}/{v15tt.get('checks_total')}")
    add("verification_h15_lstm", v15l.get("pass") is True and v15l.get("checks_passed") == 6 and v15l.get("checks_total") == 6 and v15l.get("new_learning_attempts") == 9 and v15l.get("h15_quality_verdict") == "H15_LSTM_ARC_QUALITY_SUPPORTED" and v15l.get("h15_param_efficiency_verdict") == "H15_LSTM_ARC_PARAM_EFFICIENCY_SUPPORTED", f"pass={v15l.get('pass')} checks={v15l.get('checks_passed')}/{v15l.get('checks_total')}")
    add("verification_h11_language", v11lang.get("pass") is True and v11lang.get("checks_passed") == 6 and v11lang.get("checks_total") == 6 and v11lang.get("new_learning_attempts") == 12 and v11lang.get("overall_verdict") == "H11_LANGUAGE_PROTOTYPE_NOT_SUPPORTED" and v11lang.get("verdicts") == {"ASSOC_RECALL_task_verdict": "H11_LANG_ASSOC_RECALL_NOT_LEARNED", "DYCK1_task_verdict": "H11_LANG_DYCK1_NOT_SUPPORTED"}, f"pass={v11lang.get('pass')} checks={v11lang.get('checks_passed')}/{v11lang.get('checks_total')}")
    add("verification_h03_anomaly", v03a.get("pass") is True and v03a.get("checks_passed") == 7 and v03a.get("checks_total") == 7 and v03a.get("new_learning_attempts") == 18 and v03a.get("verdict") == "H03_ANOMALY_PLASTICITY_NOT_SUPPORTED", f"pass={v03a.get('pass')} checks={v03a.get('checks_passed')}/{v03a.get('checks_total')}")
    add("verification_h08_autonomous_basis", v08b.get("pass") is True and v08b.get("checks_passed") == 6 and v08b.get("checks_total") == 6 and v08b.get("new_learning_attempts") == 15 and v08b.get("verdict") == "H08_MULTITASK_BASIS_TRANSFER_SUPPORTED", f"pass={v08b.get('pass')} checks={v08b.get('checks_passed')}/{v08b.get('checks_total')}")
    add("verification_h15_extra_arch", v15x.get("pass") is True and v15x.get("checks_passed") == 6 and v15x.get("checks_total") == 6 and v15x.get("new_learning_attempts") == 12 and v15x.get("verdicts", {}).get("overall_quality") == "H15_EXTRA_ARCH_ARC_QUALITY_SUPPORTED" and v15x.get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15x.get('pass')} checks={v15x.get('checks_passed')}/{v15x.get('checks_total')}")
    add("verification_h10_arc_jepa_v2", v10v2.get("pass") is True and v10v2.get("checks_passed") == 6 and v10v2.get("checks_total") == 6 and v10v2.get("new_learning_attempts") == 9 and v10v2.get("verdicts", {}).get("primary") == "H10_ARC_JEPA_EMA_VICREG_NOT_SUPPORTED" and v10v2.get("verdicts", {}).get("jepa_ema") == "H10_ARC_JEPA_EMA_NOT_SUPPORTED", f"pass={v10v2.get('pass')} checks={v10v2.get('checks_passed')}/{v10v2.get('checks_total')}")
    add("verification_h11_markov", v11m.get("pass") is True and v11m.get("checks_passed") == 6 and v11m.get("checks_total") == 6 and v11m.get("new_learning_attempts") == 6 and v11m.get("overall_verdict") == "H11_MARKOV_LENGTH_GENERALIZATION_SUPPORTED" and v11m.get("width_verdicts") == {"14": "SUPPORTED", "28": "SUPPORTED"}, f"pass={v11m.get('pass')} checks={v11m.get('checks_passed')}/{v11m.get('checks_total')}")
    add("verification_h15_multiscale", v15ms.get("pass") is True and v15ms.get("checks_passed") == 6 and v15ms.get("checks_total") == 6 and v15ms.get("new_learning_attempts") == 36 and v15ms.get("verdicts", {}).get("quality") == "H15_MULTISCALE_ARC_QUALITY_NOT_SUPPORTED" and v15ms.get("verdicts", {}).get("param_mac_efficiency") == "H15_MULTISCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15ms.get('pass')} checks={v15ms.get('checks_passed')}/{v15ms.get('checks_total')}")
    add("verification_h11_kv_comparison", v11kv.get("pass") is True and v11kv.get("checks_passed") == 6 and v11kv.get("checks_total") == 6 and v11kv.get("new_learning_attempts") == 9 and v11kv.get("overall_verdict") == "H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED" and v11kv.get("model_verdicts") == {"ARC_W14": "SUPPORTED", "ARC_W28": "SUPPORTED", "TRANSFORMER_LM_D16": "NOT_SUPPORTED"}, f"pass={v11kv.get('pass')} checks={v11kv.get('checks_passed')}/{v11kv.get('checks_total')}")
    add("verification_h06_sharing_intervention", v06s.get("pass") is True and v06s.get("checks_passed") == 6 and v06s.get("checks_total") == 6 and v06s.get("new_learning_attempts") == 18 and v06s.get("verdicts") == {"lowrank_sharing": "H06_LOWRANK_SHARING_NOT_SUPPORTED", "strong_move_cost": "H06_STRONG_MOVE_COST_NOT_SUPPORTED"}, f"pass={v06s.get('pass')} checks={v06s.get('checks_passed')}/{v06s.get('checks_total')}")
    add("verification_h11_assoc_kv", v11a.get("pass") is True and v11a.get("checks_passed") == 6 and v11a.get("checks_total") == 6 and v11a.get("new_learning_attempts") == 9 and v11a.get("overall_verdict") == "H11_ASSOC_KV_COMPARISON_NOT_SUPPORTED" and v11a.get("model_verdicts") == {"ARC_W14": "NOT_LEARNED", "ARC_W28": "NOT_LEARNED", "TRANSFORMER_KV_D16": "NOT_SUPPORTED"}, f"pass={v11a.get('pass')} checks={v11a.get('checks_passed')}/{v11a.get('checks_total')}")
    add("verification_h15_tuned_multiarch", v15tm.get("pass") is True and v15tm.get("checks_passed") == 6 and v15tm.get("checks_total") == 6 and v15tm.get("new_learning_attempts") == 48 and v15tm.get("verdicts", {}).get("overall_quality") == "H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED" and v15tm.get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_TUNED_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15tm.get('pass')} checks={v15tm.get('checks_passed')}/{v15tm.get('checks_total')}")
    add("verification_h15_tuned_transformer", v15ttf.get("pass") is True and v15ttf.get("checks_passed") == 6 and v15ttf.get("checks_total") == 6 and v15ttf.get("new_learning_attempts") == 36 and v15ttf.get("verdicts", {}).get("quality") == "H15_TUNED_TF2L_ARC_QUALITY_NOT_SUPPORTED" and v15ttf.get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_TF2L_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15ttf.get('pass')} checks={v15ttf.get('checks_passed')}/{v15ttf.get('checks_total')}")
    add("verification_h11_agreement", v11ag.get("pass") is True and v11ag.get("checks_passed") == 6 and v11ag.get("checks_total") == 6 and v11ag.get("new_learning_attempts") == 15 and v11ag.get("overall_verdict") == "H11_AGREEMENT_KV_COMPARISON_NOT_SUPPORTED" and v11ag.get("model_verdicts") == {"ARC_W14": "NOT_SUPPORTED", "ARC_W28": "NOT_SUPPORTED", "TFKV_D16_LR0003": "NOT_SUPPORTED", "TFKV_D16_LR0010": "SUPPORTED", "TFKV_D16_LR0030": "SUPPORTED"}, f"pass={v11ag.get('pass')} checks={v11ag.get('checks_passed')}/{v11ag.get('checks_total')}")
    add("verification_h15_tuned_ssm_rwkv", v15tsr.get("pass") is True and v15tsr.get("checks_passed") == 6 and v15tsr.get("checks_total") == 6 and v15tsr.get("new_learning_attempts") == 60 and v15tsr.get("verdicts", {}).get("overall_quality") == "H15_TUNED_SSMRWKV_ARC_QUALITY_SUPPORTED" and v15tsr.get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_TUNED_SSMRWKV_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15tsr.get('pass')} checks={v15tsr.get('checks_passed')}/{v15tsr.get('checks_total')}")
    add("verification_h06_multitask_sharing", v06ms.get("pass") is True and v06ms.get("checks_passed") == 6 and v06ms.get("checks_total") == 6 and v06ms.get("new_learning_attempts") == 9 and v06ms.get("verdict") == "H06_MULTITASK_SHARING_NOT_SUPPORTED", f"pass={v06ms.get('pass')} checks={v06ms.get('checks_passed')}/{v06ms.get('checks_total')}")
    add("verification_h08_autonomous_basis_v3", v08c.get("pass") is True and v08c.get("checks_passed") == 6 and v08c.get("checks_total") == 6 and v08c.get("new_learning_attempts") == 15 and v08c.get("verdict") == "H08_V3_TRANSFER_SUPPORTED", f"pass={v08c.get('pass')} checks={v08c.get('checks_passed')}/{v08c.get('checks_total')}")
    add("verification_h10_rule_consistency", v10r3.get("pass") is True and v10r3.get("checks_passed") == 6 and v10r3.get("checks_total") == 6 and v10r3.get("new_learning_attempts") == 9 and v10r3.get("verdicts", {}).get("primary") == "H10_RULE_CONSISTENCY_NOT_SUPPORTED" and v10r3.get("verdicts", {}).get("quality_preserved") == "H10_RULE_QUALITY_PRESERVED" and v10r3.get("verdicts", {}).get("rule_agreement_improved") == "H10_RULE_AGREEMENT_NOT_IMPROVED", f"pass={v10r3.get('pass')} checks={v10r3.get('checks_passed')}/{v10r3.get('checks_total')}")
    add("verification_h11_grammar", v11gr.get("pass") is True and v11gr.get("checks_passed") == 6 and v11gr.get("checks_total") == 6 and v11gr.get("new_learning_attempts") == 12 and v11gr.get("overall_verdict") == "H11_GRAMMAR_KV_COMPARISON_NOT_SUPPORTED" and v11gr.get("model_verdicts") == {"ARC_W14": "NOT_SUPPORTED", "ARC_W28": "SUPPORTED", "TFKV_D16_LR0010": "NOT_SUPPORTED", "TFKV_D16_LR0030": "SUPPORTED"}, f"pass={v11gr.get('pass')} checks={v11gr.get('checks_passed')}/{v11gr.get('checks_total')}")
    add("verification_h15_tuned_lstm_scaling", v15lsc.get("pass") is True and v15lsc.get("checks_passed") == 6 and v15lsc.get("checks_total") == 6 and v15lsc.get("new_learning_attempts") == 72 and v15lsc.get("verdicts", {}).get("quality") == "H15_TUNED_LSTMSCALE_ARC_QUALITY_NOT_SUPPORTED" and v15lsc.get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_LSTMSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15lsc.get('pass')} checks={v15lsc.get('checks_passed')}/{v15lsc.get('checks_total')}")
    add("verification_h11_story_qa", v11st.get("pass") is True and v11st.get("checks_passed") == 6 and v11st.get("checks_total") == 6 and v11st.get("new_learning_attempts") == 18 and v11st.get("overall_verdict") == "H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED" and v11st.get("model_verdicts") == {"ARC_W14": "NOT_LEARNED", "ARC_W28": "NOT_LEARNED", "ARC_W56": "NOT_LEARNED", "TFKV_D16_LR0003": "NOT_LEARNED", "TFKV_D16_LR0010": "NOT_LEARNED", "TFKV_D16_LR0030": "NOT_LEARNED"}, f"pass={v11st.get('pass')} checks={v11st.get('checks_passed')}/{v11st.get('checks_total')}")
    add("verification_h11_story_qa_v2", v11sq2.get("pass") is True and v11sq2.get("checks_passed") == 6 and v11sq2.get("checks_total") == 6 and v11sq2.get("new_learning_attempts") == 18 and v11sq2.get("overall_verdict") == "H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED" and v11sq2.get("model_verdicts") == {"ARC_W14": "NOT_LEARNED", "ARC_W28": "NOT_LEARNED", "ARC_W56": "NOT_LEARNED", "TFKV_D16_LR0003": "NOT_LEARNED", "TFKV_D16_LR0010": "NOT_LEARNED", "TFKV_D16_LR0030": "NOT_LEARNED"}, f"pass={v11sq2.get('pass')} checks={v11sq2.get('checks_passed')}/{v11sq2.get('checks_total')}")
    add("verification_h10_rotation_rule", v10rot.get("pass") is True and v10rot.get("checks_passed") == 6 and v10rot.get("checks_total") == 6 and v10rot.get("new_learning_attempts") == 12 and v10rot.get("verdicts", {}).get("primary") == "H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED" and v10rot.get("verdicts", {}).get("exploratory_combined") == "H10_ROTATION_JEPA_RULE_CONSISTENCY_NOT_SUPPORTED", f"pass={v10rot.get('pass')} checks={v10rot.get('checks_passed')}/{v10rot.get('checks_total')}")
    add("verification_h06_partial_sharing", v06ps.get("pass") is True and v06ps.get("checks_passed") == 6 and v06ps.get("checks_total") == 6 and v06ps.get("new_learning_attempts") == 18 and v06ps.get("verdicts", {}).get("primary") == "H06_PARTIAL_SHARING_SUPPORTED" and v06ps.get("verdicts", {}).get("PARTIAL_R2") == "H06_PARTIAL_R2_SHARING_SUPPORTED", f"pass={v06ps.get('pass')} checks={v06ps.get('checks_passed')}/{v06ps.get('checks_total')}")
    add("verification_h15_tuned_transformer_scaling", v15tfs.get("pass") is True and v15tfs.get("checks_passed") == 6 and v15tfs.get("checks_total") == 6 and v15tfs.get("new_learning_attempts") == 54 and v15tfs.get("verdicts", {}).get("quality") == "H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED" and v15tfs.get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={v15tfs.get('pass')} checks={v15tfs.get('checks_passed')}/{v15tfs.get('checks_total')}")
    add("verification_h08_autonomous_basis_v4", v08d.get("pass") is True and v08d.get("checks_passed") == 6 and v08d.get("checks_total") == 6 and v08d.get("new_learning_attempts") == 15 and v08d.get("verdict") == "H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED", f"pass={v08d.get('pass')} checks={v08d.get('checks_passed')}/{v08d.get('checks_total')}")
    add("verification_h10_reflection_rule", v10ref.get("pass") is True and v10ref.get("checks_passed") == 6 and v10ref.get("checks_total") == 6 and v10ref.get("new_learning_attempts") == 12 and v10ref.get("verdicts", {}).get("primary") == "H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED" and v10ref.get("verdicts", {}).get("exploratory_combined") == "H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED", f"pass={v10ref.get('pass')} checks={v10ref.get('checks_passed')}/{v10ref.get('checks_total')}")
    add("verification_rl_reward_provision", vrlrp.get("pass") is True and vrlrp.get("checks_passed") == 6 and vrlrp.get("checks_total") == 6 and vrlrp.get("new_learning_attempts") == 15 and vrlrp.get("verdicts", {}).get("overall") == "RL_REWARD_PROVISION_SUPPORTED", f"pass={vrlrp.get('pass')} checks={vrlrp.get('checks_passed')}/{vrlrp.get('checks_total')}")
    add("verification_h11_story_rl", v11srl.get("pass") is True and v11srl.get("checks_passed") == 6 and v11srl.get("checks_total") == 6 and v11srl.get("new_learning_attempts") == 15 and v11srl.get("verdicts", {}).get("overall") == "H11_STORY_RL_NOT_SUPPORTED" and v11srl.get("verdicts", {}).get("H11_STORY_RL_SCRATCH") == "H11_STORY_RL_SCRATCH_NOT_SUPPORTED", f"pass={v11srl.get('pass')} checks={v11srl.get('checks_passed')}/{v11srl.get('checks_total')}")
    add("verification_rl_reward_provision_v2", vrlp2.get("pass") is True and vrlp2.get("checks_passed") == 6 and vrlp2.get("checks_total") == 6 and vrlp2.get("new_learning_attempts") == 15 and vrlp2.get("verdicts", {}).get("overall") == "RL_REWARD_PROVISION_V2_NOT_SUPPORTED", f"pass={vrlp2.get('pass')} checks={vrlp2.get('checks_passed')}/{vrlp2.get('checks_total')}")
    add("verification_h06_rl_task_scheduling", vh06rl.get("pass") is True and vh06rl.get("checks_passed") == 6 and vh06rl.get("checks_total") == 6 and vh06rl.get("new_learning_attempts") == 15 and vh06rl.get("verdicts", {}).get("overall") == "H06_RL_TASK_SCHEDULING_SUPPORTED", f"pass={vh06rl.get('pass')} checks={vh06rl.get('checks_passed')}/{vh06rl.get('checks_total')}")
    add("verification_h08_rl_basis_transfer", vh08rl.get("pass") is True and vh08rl.get("checks_passed") == 6 and vh08rl.get("checks_total") == 6 and vh08rl.get("new_learning_attempts") == 18 and vh08rl.get("verdicts", {}).get("overall") == "H08_RL_BASIS_TRANSFER_NOT_SUPPORTED", f"pass={vh08rl.get('pass')} checks={vh08rl.get('checks_passed')}/{vh08rl.get('checks_total')}")
    add("verification_h15_tuned_gru_scaling", vh15gsc.get("pass") is True and vh15gsc.get("checks_passed") == 6 and vh15gsc.get("checks_total") == 6 and vh15gsc.get("new_learning_attempts") == 72 and vh15gsc.get("verdicts", {}).get("quality") == "H15_TUNED_GRUSCALE_ARC_QUALITY_NOT_SUPPORTED" and vh15gsc.get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_GRUSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED", f"pass={vh15gsc.get('pass')} checks={vh15gsc.get('checks_passed')}/{vh15gsc.get('checks_total')}")
    add("verification_h11_twohop_relqa", vh11rel.get("pass") is True and vh11rel.get("checks_passed") == 6 and vh11rel.get("checks_total") == 6 and vh11rel.get("new_learning_attempts") == 12 and vh11rel.get("overall_verdict") == "H11_RELQA_KV_COMPARISON_NOT_SUPPORTED" and vh11rel.get("model_verdicts") == {"ARC_W28": "NOT_LEARNED", "ARC_W56": "NOT_LEARNED", "TFKV_D16_LR0010": "NOT_LEARNED", "TFKV_D16_LR0030": "NOT_LEARNED"}, f"pass={vh11rel.get('pass')} checks={vh11rel.get('checks_passed')}/{vh11rel.get('checks_total')}")
    add("verification_r17_function_count_scaling", vh17f.get("pass") is True and vh17f.get("checks_passed") == 6 and vh17f.get("checks_total") == 6 and vh17f.get("new_learning_attempts") == 27 and vh17f.get("verdict") == "R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED", f"pass={vh17f.get('pass')} checks={vh17f.get('checks_passed')}/{vh17f.get('checks_total')}")
    add("verification_r17_multiarch_function_scaling", vh17m.get("pass") is True and vh17m.get("checks_passed") == 6 and vh17m.get("checks_total") == 6 and vh17m.get("new_learning_attempts") == 27 and vh17m.get("verdict") == "R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED", f"pass={vh17m.get('pass')} checks={vh17m.get('checks_passed')}/{vh17m.get('checks_total')}")
    add("verification_h11_twohop_relqa_curriculum", vh11rc.get("pass") is True and vh11rc.get("checks_passed") == 6 and vh11rc.get("checks_total") == 6 and vh11rc.get("new_learning_attempts") == 12 and vh11rc.get("overall_verdict") == "H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED" and vh11rc.get("model_verdicts") == {"ARC_W28": "NOT_LEARNED", "ARC_W56": "NOT_LEARNED", "TFKV_D16_LR0010": "NOT_LEARNED", "TFKV_D16_LR0030": "NOT_LEARNED"}, f"pass={vh11rc.get('pass')} checks={vh11rc.get('checks_passed')}/{vh11rc.get('checks_total')}")
    add("verification_h10_rl_rotation_rule_v6", vh10rl.get("pass") is True and vh10rl.get("checks_passed") == 6 and vh10rl.get("checks_total") == 6 and vh10rl.get("new_learning_attempts") == 15 and vh10rl.get("verdicts", {}).get("overall") == "H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED" and vh10rl.get("verdicts", {}).get("REINFORCE") == "H10_RL_REINFORCE_ROTATION_RULE_CONSISTENCY_SUPPORTED" and vh10rl.get("verdicts", {}).get("A2C") == "H10_RL_A2C_ROTATION_RULE_CONSISTENCY_SUPPORTED" and vh10rl.get("verdicts", {}).get("PPO") == "H10_RL_PPO_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED", f"pass={vh10rl.get('pass')} checks={vh10rl.get('checks_passed')}/{vh10rl.get('checks_total')}")
    add("verification_h06_rl_movement_scheduling_v1", vh06rlm.get("pass") is True and vh06rlm.get("checks_passed") == 6 and vh06rlm.get("checks_total") == 6 and vh06rlm.get("new_learning_attempts") == 18 and vh06rlm.get("verdicts", {}).get("overall") == "H06_RL_MOVEMENT_COST_SCHEDULING_NOT_SUPPORTED" and vh06rlm.get("verdicts", {}).get("REINFORCE") == "H06_RL_REINFORCE_MOVEMENT_SCHEDULING_NOT_SUPPORTED" and vh06rlm.get("verdicts", {}).get("A2C") == "H06_RL_A2C_MOVEMENT_SCHEDULING_NOT_SUPPORTED" and vh06rlm.get("verdicts", {}).get("PPO") == "H06_RL_PPO_MOVEMENT_SCHEDULING_NOT_SUPPORTED", f"pass={vh06rlm.get('pass')} checks={vh06rlm.get('checks_passed')}/{vh06rlm.get('checks_total')}")
    add("verification_h06_rl_rehearsal_scheduling_v1", vh06rr.get("pass") is True and vh06rr.get("checks_passed") == 6 and vh06rr.get("checks_total") == 6 and vh06rr.get("new_learning_attempts") == 18 and vh06rr.get("verdicts", {}).get("overall") == "H06_RL_REHEARSAL_SCHEDULING_NOT_SUPPORTED" and vh06rr.get("verdicts", {}).get("REINFORCE") == "H06_RL_REINFORCE_REHEARSAL_SCHEDULING_NOT_SUPPORTED" and vh06rr.get("verdicts", {}).get("A2C") == "H06_RL_A2C_REHEARSAL_SCHEDULING_NOT_SUPPORTED" and vh06rr.get("verdicts", {}).get("PPO") == "H06_RL_PPO_REHEARSAL_SCHEDULING_NOT_SUPPORTED", f"pass={vh06rr.get('pass')} checks={vh06rr.get('checks_passed')}/{vh06rr.get('checks_total')}")
    add("verification_h11_relqa_cot_rl_v1", vh11cot.get("pass") is True and vh11cot.get("checks_passed") == 6 and vh11cot.get("checks_total") == 6 and vh11cot.get("new_learning_attempts") == 12 and vh11cot.get("verdicts", {}).get("overall") == "H11_RELQA_COT_RL_NOT_SUPPORTED" and vh11cot.get("verdicts", {}).get("SUP_COT_TEACHER") == "H11_COT_SUP_COT_TEACHER_SUPPORTED" and vh11cot.get("verdicts", {}).get("RL_COT_PROCESS") == "H11_COT_RL_COT_PROCESS_NOT_LEARNED" and vh11cot.get("verdicts", {}).get("HYBRID_COT_RL") == "H11_COT_HYBRID_COT_RL_NOT_LEARNED", f"pass={vh11cot.get('pass')} checks={vh11cot.get('checks_passed')}/{vh11cot.get('checks_total')}")
    add("verification_h11_relqa_mixed_cot_rl_v2", vh11mct.get("pass") is True and vh11mct.get("checks_passed") == 6 and vh11mct.get("checks_total") == 6 and vh11mct.get("new_learning_attempts") == 12 and vh11mct.get("verdicts", {}).get("overall") == "H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED" and vh11mct.get("verdicts", {}).get("SUP_TEACHER") == "H11_MIXED_COT_SUP_TEACHER_SUPPORTED" and vh11mct.get("verdicts", {}).get("HYBRID_SWITCH") == "H11_MIXED_COT_HYBRID_SWITCH_SUPPORTED" and vh11mct.get("verdicts", {}).get("MIXED_CE_RL") == "H11_MIXED_COT_MIXED_CE_RL_NOT_LEARNED" and vh11mct.get("verdicts", {}).get("MIXED_CE_NO_RL") == "H11_MIXED_COT_MIXED_CE_NO_RL_NOT_LEARNED", f"pass={vh11mct.get('pass')} checks={vh11mct.get('checks_passed')}/{vh11mct.get('checks_total')}")
    add("verification_h10_d4_rl_rule_scheduling_v1", vh10d4.get("pass") is True and vh10d4.get("checks_passed") == 6 and vh10d4.get("checks_total") == 6 and vh10d4.get("new_learning_attempts") == 15 and vh10d4.get("verdicts", {}).get("overall") == "H10_D4_RL_RULE_CONSISTENCY_SUPPORTED" and vh10d4.get("verdicts", {}).get("A2C") == "H10_D4_A2C_RULE_CONSISTENCY_SUPPORTED" and vh10d4.get("verdicts", {}).get("PPO") == "H10_D4_PPO_RULE_CONSISTENCY_SUPPORTED" and vh10d4.get("verdicts", {}).get("REINFORCE") == "H10_D4_REINFORCE_RULE_CONSISTENCY_NOT_SUPPORTED", f"pass={vh10d4.get('pass')} checks={vh10d4.get('checks_passed')}/{vh10d4.get('checks_total')}")
    add("verification_r12_cumulative_circuit_reuse_v3", vr12v3.get("pass") is True and vr12v3.get("checks_passed") == 6 and vr12v3.get("checks_total") == 6 and vr12v3.get("new_learning_attempts") == 18 and vr12v3.get("verdicts", {}).get("overall") == "R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED" and all(vr12v3.get("verdicts", {}).get(a) == f"R12_{a}_CUMULATIVE_REUSE_NOT_SUPPORTED" for a in ("PRETRAIN_CURRENT", "PRETRAIN_EQUAL_JOINT", "REINFORCE", "A2C", "PPO")), f"pass={vr12v3.get('pass')} checks={vr12v3.get('checks_passed')}/{vr12v3.get('checks_total')}")
    add("verification_h15_large_multiarch_scaling_v1", vh15lm.get("pass") is True and vh15lm.get("checks_passed") == 6 and vh15lm.get("checks_total") == 6 and vh15lm.get("new_learning_attempts") == 78 and vh15lm.get("verdicts", {}).get("overall_quality") == "H15_LARGE_MULTIARCH_ARC_QUALITY_NOT_SUPPORTED" and vh15lm.get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED" and vh15lm.get("verdicts", {}).get("vs_gru_quality") == "H15_LARGE_ARC_VS_GRU_QUALITY_NOT_SUPPORTED" and vh15lm.get("verdicts", {}).get("vs_tf_quality") == "H15_LARGE_ARC_VS_TF_QUALITY_NOT_SUPPORTED", f"pass={vh15lm.get('pass')} checks={vh15lm.get('checks_passed')}/{vh15lm.get('checks_total')}")
    add("verification_h08_rl_basis_selection_v6", vh08bs.get("pass") is True and vh08bs.get("checks_passed") == 6 and vh08bs.get("checks_total") == 6 and vh08bs.get("new_learning_attempts") == 18 and vh08bs.get("verdicts", {}).get("overall_rl") == "H08_RL_BASIS_SELECTION_V6_NOT_SUPPORTED" and vh08bs.get("verdicts", {}).get("any_supported") == "H08_BASIS_TRANSFER_ANY_NOT_SUPPORTED" and all(vh08bs.get("verdicts", {}).get(a) == f"H08_{a}_BASIS_TRANSFER_NOT_SUPPORTED" for a in ("FIXED_ALTERNATE_USEFUL", "FIXED_ROUNDROBIN_ALL", "REINFORCE", "A2C", "PPO")), f"pass={vh08bs.get('pass')} checks={vh08bs.get('checks_passed')}/{vh08bs.get('checks_total')}")
    add("verification_h11_relqa_anneal_cot_rl_v3", vh11act.get("pass") is True and vh11act.get("checks_passed") == 6 and vh11act.get("checks_total") == 6 and vh11act.get("new_learning_attempts") == 12 and vh11act.get("verdicts", {}).get("overall") == "H11_RELQA_ANNEAL_COT_RL_SUPPORTED" and all(vh11act.get("verdicts", {}).get(a) == f"H11_ANNEAL_COT_{a}_SUPPORTED" for a in ("SUP_TEACHER", "HYBRID_SWITCH", "ANNEAL_MIX_RL", "ANNEAL_NO_RL")), f"pass={vh11act.get('pass')} checks={vh11act.get('checks_passed')}/{vh11act.get('checks_total')}")
    add("verification_h10_d4_jepa_rl_rule_v2", vh10d4j.get("pass") is True and vh10d4j.get("checks_passed") == 6 and vh10d4j.get("checks_total") == 6 and vh10d4j.get("new_learning_attempts") == 18 and vh10d4j.get("verdicts", {}).get("overall") == "H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED" and all(vh10d4j.get("verdicts", {}).get(a) == f"H10_D4J_{a}_RULE_CONSISTENCY_NOT_SUPPORTED" for a in ("REINFORCE", "A2C", "PPO")), f"pass={vh10d4j.get('pass')} checks={vh10d4j.get('checks_passed')}/{vh10d4j.get('checks_total')}")
    add("verification_h16_sync_coupled_v1", vh16sc.get("pass") is True and vh16sc.get("checks_passed") == 6 and vh16sc.get("checks_total") == 6 and vh16sc.get("new_learning_attempts") == 21 and vh16sc.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V1_NOT_SUPPORTED" and vh16sc.get("verdicts", {}).get("sync_specific") == "H16_SYNC_SPECIFIC_EFFECT_NOT_SUPPORTED" and vh16sc.get("verdicts", {}).get("SYNC_WHEN_NEEDED") == "H16_SYNC_WHEN_NEEDED_SUPPORTED" and vh16sc.get("verdicts", {}).get("SYNC_ALWAYS") == "H16_SYNC_ALWAYS_NOT_SUPPORTED" and all(vh16sc.get("verdicts", {}).get(a) == f"H16_{a}_NOT_SUPPORTED" for a in ("SYNC_TRAIN_ONLY", "AUX_SAME_CAPACITY", "SYNC_PHASE_BROKEN", "SYNC_CUT")), f"pass={vh16sc.get('pass')} checks={vh16sc.get('checks_passed')}/{vh16sc.get('checks_total')}")
    add("verification_h16_sync_coupled_v2", vh16v2.get("pass") is True and vh16v2.get("checks_passed") == 6 and vh16v2.get("checks_total") == 6 and vh16v2.get("new_learning_attempts") == 15 and vh16v2.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V2_NOT_SUPPORTED" and vh16v2.get("verdicts", {}).get("sync_specific") == "H16_SYNC_SPECIFIC_EFFECT_V2_NOT_SUPPORTED" and all(vh16v2.get("verdicts", {}).get(a) == f"H16V2_{a}_NOT_SUPPORTED" for a in ("SYNC_WHEN_NEEDED_K4", "SYNC_WHEN_NEEDED_K8", "AUX_SAME_CAPACITY_H9", "SYNC_PHASE_BROKEN_K8")), f"pass={vh16v2.get('pass')} checks={vh16v2.get('checks_passed')}/{vh16v2.get('checks_total')}")
    add("verification_h06_rl_replay_scheduling_v1", vh06rpl.get("pass") is True and vh06rpl.get("checks_passed") == 6 and vh06rpl.get("checks_total") == 6 and vh06rpl.get("new_learning_attempts") == 18 and vh06rpl.get("verdicts", {}).get("overall") == "H06_RL_REPLAY_SCHEDULING_NOT_SUPPORTED" and all(vh06rpl.get("verdicts", {}).get(a) == f"H06_RL_{a}_REPLAY_SCHEDULING_NOT_SUPPORTED" for a in ("REINFORCE", "A2C", "PPO")), f"pass={vh06rpl.get('pass')} checks={vh06rpl.get('checks_passed')}/{vh06rpl.get('checks_total')}")
    add("verification_h16_sync_coupled_v3", vh16v3.get("pass") is True and vh16v3.get("checks_passed") == 6 and vh16v3.get("checks_total") == 6 and vh16v3.get("new_learning_attempts") == 18 and vh16v3.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V3_NOT_SUPPORTED" and vh16v3.get("verdicts", {}).get("sync_specific") == "H16_SYNC_SPECIFIC_EFFECT_V3_NOT_SUPPORTED" and vh16v3.get("verdicts", {}).get("SYNC_LOCK_LOSS") == "H16V3_SYNC_LOCK_LOSS_NOT_SUPPORTED" and vh16v3.get("verdicts", {}).get("SYNC_EVENT_TRIGGERED") == "H16V3_SYNC_EVENT_TRIGGERED_NOT_SUPPORTED", f"pass={vh16v3.get('pass')} checks={vh16v3.get('checks_passed')}/{vh16v3.get('checks_total')}")
    add("verification_h16_sync_coupled_v4", vh16v4.get("pass") is True and vh16v4.get("checks_passed") == 6 and vh16v4.get("checks_total") == 6 and vh16v4.get("new_learning_attempts") == 18 and vh16v4.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V4_NOT_SUPPORTED" and vh16v4.get("verdicts", {}).get("sync_specific") == "H16_SYNC_SPECIFIC_EFFECT_V4_NOT_SUPPORTED" and all(vh16v4.get("verdicts", {}).get(a) == f"H16V4_{a}_NOT_SUPPORTED" for a in ("SYNC_ALWAYS", "SYNC_LOCK_LOSS", "SYNC_WHEN_NEEDED", "AUX_SAME_CAPACITY", "SYNC_PHASE_BROKEN")), f"pass={vh16v4.get('pass')} checks={vh16v4.get('checks_passed')}/{vh16v4.get('checks_total')}")
    add("verification_h16_sync_coupled_v5", vh16v5.get("pass") is True and vh16v5.get("checks_passed") == 6 and vh16v5.get("checks_total") == 6 and vh16v5.get("new_learning_attempts") == 15 and vh16v5.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V5_NOT_SUPPORTED" and vh16v5.get("verdicts", {}).get("sync_specific") == "H16_SYNC_SPECIFIC_EFFECT_V5_NOT_SUPPORTED" and all(vh16v5.get("verdicts", {}).get(a) == f"H16V5_{a}_NOT_SUPPORTED" for a in ("SYNC_ALWAYS", "SYNC_TARGET_LOCK", "AUX_SAME_CAPACITY", "SYNC_PHASE_BROKEN")), f"pass={vh16v5.get('pass')} checks={vh16v5.get('checks_passed')}/{vh16v5.get('checks_total')}")
    add("verification_h16_sync_coupled_v6", vh16v6.get("pass") is True and vh16v6.get("checks_passed") == 6 and vh16v6.get("checks_total") == 6 and vh16v6.get("new_learning_attempts") == 15 and vh16v6.get("verdicts", {}).get("overall", "").endswith("_NOT_SUPPORTED") and all(vh16v6.get("verdicts", {}).get(a) == f"H16V6_{a}_NOT_SUPPORTED" for a in ("SYNC_ALWAYS", "SYNC_TARGET_LOCK", "AUX_SAME_CAPACITY", "SYNC_PHASE_BROKEN")), f"pass={vh16v6.get('pass')} checks={vh16v6.get('checks_passed')}/{vh16v6.get('checks_total')}")
    add("verification_h16_sync_coupled_v7", vh16v7.get("pass") is True and vh16v7.get("checks_passed") == 6 and vh16v7.get("checks_total") == 6 and vh16v7.get("new_learning_attempts") == 15 and vh16v7.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V7_NOT_SUPPORTED" and vh16v7.get("verdicts", {}).get("sync_specific") == "H16_SYNC_SPECIFIC_EFFECT_V7_NOT_SUPPORTED" and vh16v7.get("verdicts", {}).get("SYNC_PHASE_BROKEN") == "H16V7_SYNC_PHASE_BROKEN_SUPPORTED" and all(vh16v7.get("verdicts", {}).get(a) == f"H16V7_{a}_NOT_SUPPORTED" for a in ("SYNC_ALWAYS", "SYNC_TARGET_LOCK", "AUX_SAME_CAPACITY")), f"pass={vh16v7.get('pass')} checks={vh16v7.get('checks_passed')}/{vh16v7.get('checks_total')}")
    add("verification_h16_sync_replay_v8", vh16v8.get("pass") is True and vh16v8.get("checks_passed") == 6 and vh16v8.get("checks_total") == 6 and vh16v8.get("new_learning_attempts") == 18 and vh16v8.get("verdicts", {}).get("overall") == "H16_SYNC_REPLAY_V8_NOT_SUPPORTED" and vh16v8.get("verdicts", {}).get("sync_specific") == "H16_SYNC_REPLAY_SPECIFIC_EFFECT_V8_NOT_SUPPORTED" and vh16v8.get("verdicts", {}).get("SYNC_TARGET_LOCK_REPLAY") == "H16V8_SYNC_TARGET_LOCK_REPLAY_SUPPORTED" and vh16v8.get("verdicts", {}).get("SYNC_REPLAY") == "H16V8_SYNC_REPLAY_SUPPORTED", f"pass={vh16v8.get('pass')} checks={vh16v8.get('checks_passed')}/{vh16v8.get('checks_total')}")
    add("verification_h16_sync_replay_v9", vh16v9.get("pass") is True and vh16v9.get("checks_passed") == 6 and vh16v9.get("checks_total") == 6 and vh16v9.get("new_learning_attempts") == 15 and vh16v9.get("verdicts", {}).get("overall") == "H16_SYNC_REPLAY_V9_NOT_SUPPORTED" and vh16v9.get("verdicts", {}).get("sync_specific") == "H16_SYNC_REPLAY_SPECIFIC_EFFECT_V9_NOT_SUPPORTED" and vh16v9.get("verdicts", {}).get("AUX_REPLAY_TRUE") == "H16V9_AUX_REPLAY_TRUE_SUPPORTED" and vh16v9.get("verdicts", {}).get("SYNC_REPLAY") == "H16V9_SYNC_REPLAY_SUPPORTED" and vh16v9.get("verdicts", {}).get("SYNC_BROKEN_REPLAY_TRUE") == "H16V9_SYNC_BROKEN_REPLAY_TRUE_NOT_SUPPORTED", f"pass={vh16v9.get('pass')} checks={vh16v9.get('checks_passed')}/{vh16v9.get('checks_total')}")
    add("verification_h06_rl_plasticity_gating_v1", vh06pg.get("pass") is True and vh06pg.get("checks_passed") == 6 and vh06pg.get("checks_total") == 6 and vh06pg.get("new_learning_attempts") == 21 and vh06pg.get("verdicts", {}).get("overall") == "H06_RL_PLASTICITY_GATING_NOT_SUPPORTED" and all(vh06pg.get("verdicts", {}).get(a) == f"H06_RL_{a}_PLASTICITY_GATING_NOT_SUPPORTED" for a in ("REINFORCE", "A2C", "PPO")), f"pass={vh06pg.get('pass')} checks={vh06pg.get('checks_passed')}/{vh06pg.get('checks_total')}")
    add("verification_h06_joint_upper_bound_v1", vh06ju.get("pass") is True and vh06ju.get("checks_passed") == 6 and vh06ju.get("checks_total") == 6 and vh06ju.get("new_learning_attempts") == 15 and vh06ju.get("verdicts", {}).get("overall") == "H06_JOINT_UPPER_BOUND_V1_NOT_SUPPORTED" and vh06ju.get("verdicts", {}).get("alignment_increased") == "H06_JOINT_ALIGNMENT_INCREASED" and all(vh06ju.get("verdicts", {}).get(a) == f"H06_JOINT_{a}_UPPER_BOUND_NOT_SUPPORTED" for a in ("SEQUENTIAL_REPLAY", "JOINT_BALANCED", "JOINT_A_WEIGHTED", "JOINT_ALTERNATE")), f"pass={vh06ju.get('pass')} checks={vh06ju.get('checks_passed')}/{vh06ju.get('checks_total')}")
    add("verification_h06_gradient_balancing_v1", vh06gb.get("pass") is True and vh06gb.get("checks_passed") == 6 and vh06gb.get("checks_total") == 6 and vh06gb.get("new_learning_attempts") == 15 and vh06gb.get("verdicts", {}).get("overall") == "H06_GRADIENT_BALANCING_V1_NOT_SUPPORTED" and vh06gb.get("verdicts", {}).get("p4_prediction") == "H06_P4_PREDICTION_NOT_SUPPORTED" and all(vh06gb.get("verdicts", {}).get(a) == f"H06GB_{a}_NOT_SUPPORTED" for a in ("PCGRAD", "GRAD_BALANCE", "LOSS_NORM", "A_DOMINANT")), f"pass={vh06gb.get('pass')} checks={vh06gb.get('checks_passed')}/{vh06gb.get('checks_total')}")
    add("verification_h06_replay_ratio_v1", vh06rt.get("pass") is True and vh06rt.get("checks_passed") == 6 and vh06rt.get("checks_total") == 6 and vh06rt.get("new_learning_attempts") == 15 and vh06rt.get("verdicts", {}).get("overall") == "H06_REPLAY_RATIO_V1_NOT_SUPPORTED" and vh06rt.get("verdicts", {}).get("p2_prediction") == "H06_P2_PREDICTION_NOT_SUPPORTED" and vh06rt.get("verdicts", {}).get("REINFORCE") == "H06_RL_REINFORCE_REPLAY_RATIO_NOT_SUPPORTED" and vh06rt.get("criteria", {}).get("retention_monotone") is True and vh06rt.get("criteria", {}).get("acquisition_dilution_monotone") is True and vh06rt.get("criteria", {}).get("interior_optimum") is False, f"pass={vh06rt.get('pass')} checks={vh06rt.get('checks_passed')}/{vh06rt.get('checks_total')}")
    add("verification_h16_sync_coupled_v10", vh16v10.get("pass") is True and vh16v10.get("checks_passed") == 6 and vh16v10.get("checks_total") == 6 and vh16v10.get("new_learning_attempts") == 15 and vh16v10.get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V10_NOT_SUPPORTED" and vh16v10.get("verdicts", {}).get("p3_prediction") == "H16_P3_PREDICTION_NOT_SUPPORTED" and all(vh16v10.get("verdicts", {}).get(a) == f"H16V10_{a}_NOT_SUPPORTED" for a in ("OSCILLATOR", "LINEAR_COUPLING", "PHASE_BROKEN", "CUT")), f"pass={vh16v10.get('pass')} checks={vh16v10.get('checks_passed')}/{vh16v10.get('checks_total')}")
    add("verification_h06_joint_long_budget_v1", vh06jl.get("pass") is True and vh06jl.get("checks_passed") == 6 and vh06jl.get("checks_total") == 6 and vh06jl.get("new_learning_attempts") == 12 and vh06jl.get("verdicts", {}).get("overall") == "H06_JOINT_LONG_BUDGET_V1_SUPPORTED" and vh06jl.get("verdicts", {}).get("JOINT_10K") == "H06JL_JOINT_10K_SUPPORTED" and vh06jl.get("verdicts", {}).get("JOINT_GATE_STOP") == "H06JL_JOINT_GATE_STOP_NOT_SUPPORTED" and vh06jl.get("verdicts", {}).get("JOINT_10K_LR_HALF") == "H06JL_JOINT_10K_LR_HALF_NOT_SUPPORTED", f"pass={vh06jl.get('pass')} checks={vh06jl.get('checks_passed')}/{vh06jl.get('checks_total')}")
    add("verification_h06_joint_budget_robustness_v1", vh06rb.get("pass") is True and vh06rb.get("checks_passed") == 6 and vh06rb.get("checks_total") == 6 and vh06rb.get("new_learning_attempts") == 12 and vh06rb.get("verdicts", {}).get("overall") == "H06_JOINT_BUDGET_ROBUSTNESS_V1_SUPPORTED" and vh06rb.get("verdicts", {}).get("10K_robust") == "H06_JOINT_10K_BUDGET_ROBUST" and vh06rb.get("verdicts", {}).get("JOINT_20K") == "H06RB_JOINT_20K_SUPPORTED" and vh06rb.get("verdicts", {}).get("JOINT_10K_LOSS_NORM") == "H06RB_JOINT_10K_LOSS_NORM_NOT_SUPPORTED", f"pass={vh06rb.get('pass')} checks={vh06rb.get('checks_passed')}/{vh06rb.get('checks_total')}")
    add("verification_h06_gate_margin_seed_factors_v1", vh06gm.get("pass") is True and vh06gm.get("checks_passed") == 6 and vh06gm.get("checks_total") == 6 and vh06gm.get("new_learning_attempts") == 10 and vh06gm.get("verdicts", {}).get("overall") == "H06_EPS02_ROBUSTNESS_V1_SUPPORTED" and vh06gm.get("verdicts", {}).get("seed_factor_exploratory") == "H06_SEED_FACTOR_NOT_PREDICTIVE_EXPLORATORY" and vh06gm.get("criteria", {}).get("eps02_both_val_count") == 10 and vh06gm.get("criteria", {}).get("strict01_both_val_count") == 8, f"pass={vh06gm.get('pass')} checks={vh06gm.get('checks_passed')}/{vh06gm.get('checks_total')}")
    add("verification_h06_trajectory_predictors_v1", vh06tp.get("pass") is True and vh06tp.get("checks_passed") == 6 and vh06tp.get("checks_total") == 6 and vh06tp.get("new_learning_attempts") == 10 and vh06tp.get("verdicts", {}).get("overall") == "H06_TRAJECTORY_PREDICTOR_NOT_FOUND_EXPLORATORY" and abs(float(vh06tp.get("criteria", {}).get("best_abs_rho", 0.0)) - 0.5151515151515151) < 1e-9 and vh06tp.get("criteria", {}).get("strict01_both_val_count") == 7, f"pass={vh06tp.get('pass')} checks={vh06tp.get('checks_passed')}/{vh06tp.get('checks_total')}")
    add("verification_h06_finer_diagnostics_v1", vh06fd.get("pass") is True and vh06fd.get("checks_passed") == 6 and vh06fd.get("checks_total") == 6 and vh06fd.get("new_learning_attempts") == 10 and vh06fd.get("verdicts", {}).get("overall") == "H06_FINE_DIAGNOSTIC_PREDICTOR_NOT_FOUND_EXPLORATORY" and vh06fd.get("criteria", {}).get("best_feature") == "loss_autocorr_1000" and abs(float(vh06fd.get("criteria", {}).get("best_abs_rho", 0.0)) - 0.6727272727272727) < 1e-9, f"pass={vh06fd.get('pass')} checks={vh06fd.get('checks_passed')}/{vh06fd.get('checks_total')}")
    add("verification_h16_sync_coupled_v18", vh16v18.get("pass") is True and vh16v18.get("checks_passed") == 6 and vh16v18.get("checks_total") == 6 and vh16v18.get("new_learning_attempts") == 15 and vh16v18.get("verdicts", {}).get("overall") == "H16_INJECTION_SHAPE_V1_NOT_SUPPORTED" and vh16v18.get("verdicts", {}).get("any_rank4_injection") == "H16_INJECTION_ANY_RANK4_NOT_SUPPORTED" and all(vh16v18.get("verdicts", {}).get(a) == f"H16V18_{a}_NOT_SUPPORTED" for a in ("OSCILLATOR", "FROZEN_PHASE_OSC", "RANDOM_PHASE", "PHASE_BROKEN")), f"pass={vh16v18.get('pass')} checks={vh16v18.get('checks_passed')}/{vh16v18.get('checks_total')}")

    # 6. Learning ledger and STATUS consistency.
    def is_record(path: str) -> bool:
        return "/records/" in path or path.startswith("records/")

    p1_records = sum(1 for r in csv.DictReader((exp / "phase_01_exploration" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                     if is_record(r["relative_path"]))
    k_records = sum(1 for r in csv.DictReader((exp / "phase_01_kernel_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                    if is_record(r["relative_path"]))
    p2_records = sum(1 for r in csv.DictReader((exp / "phase_02_fusion_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                     if is_record(r["relative_path"]))
    h03_records = sum(1 for r in csv.DictReader((exp / "h03_intermittent_plasticity_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                      if r["relative_path"].startswith("records/"))
    h04_records = sum(1 for r in csv.DictReader((exp / "h04_h06_aggregation_cost_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                      if r["relative_path"].startswith("records/"))
    h08_records = sum(1 for r in csv.DictReader((exp / "h08_h09_basis_composite_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                      if r["relative_path"].startswith("records/"))
    h15_records = sum(1 for r in csv.DictReader((exp / "h15_looped_tf_pilot_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                      if r["relative_path"].startswith("records/"))
    h15s_records = sum(1 for r in csv.DictReader((exp / "h15_scaling_pilot_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                       if r["relative_path"].startswith("records/"))
    h11_records = sum(1 for r in csv.DictReader((exp / "h11_token_io_parity_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                      if r["relative_path"].startswith("records/"))
    h15t_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_tf_pilot_v1" / "archive_manifest.csv").open(encoding="utf-8", newline=""))
                       if r["relative_path"].startswith("records/"))
    h11l_records = sum(1 for r in csv.DictReader((exp / "h11_last_token_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10_records = sum(1 for r in csv.DictReader((exp / "h10_jepa_structure_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10a_records = sum(1 for r in csv.DictReader((exp / "h10_arc_jepa_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11v_records = sum(1 for r in csv.DictReader((exp / "h11_vocab_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11f_records = sum(1 for r in csv.DictReader((exp / "h11_first_token_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15ma_records = sum(1 for r in csv.DictReader((exp / "h15_multiarch_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15g_records = sum(1 for r in csv.DictReader((exp / "h15_gru_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15tf_records = sum(1 for r in csv.DictReader((exp / "h15_transformer_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15tt_records = sum(1 for r in csv.DictReader((exp / "h15_transformer_tuned_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15l_records = sum(1 for r in csv.DictReader((exp / "h15_lstm_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11lang_records = sum(1 for r in csv.DictReader((exp / "h11_language_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h03a_records = sum(1 for r in csv.DictReader((exp / "h03_anomaly_plasticity_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h08b_records = sum(1 for r in csv.DictReader((exp / "h08_autonomous_basis_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15x_records = sum(1 for r in csv.DictReader((exp / "h15_extra_arch_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10v2_records = sum(1 for r in csv.DictReader((exp / "h10_arc_jepa_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11m_records = sum(1 for r in csv.DictReader((exp / "h11_markov_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15ms_records = sum(1 for r in csv.DictReader((exp / "h15_multiscale_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11kv_records = sum(1 for r in csv.DictReader((exp / "h11_kv_comparison_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06s_records = sum(1 for r in csv.DictReader((exp / "h06_sharing_intervention_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11a_records = sum(1 for r in csv.DictReader((exp / "h11_assoc_kv_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15tm_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_multiarch_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15ttf_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_transformer_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11ag_records = sum(1 for r in csv.DictReader((exp / "h11_agreement_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15tsr_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_ssm_rwkv_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06ms_records = sum(1 for r in csv.DictReader((exp / "h06_multitask_sharing_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10r3_records = sum(1 for r in csv.DictReader((exp / "h10_rule_consistency_v3" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11gr_records = sum(1 for r in csv.DictReader((exp / "h11_grammar_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15lsc_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_lstm_scaling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11st_records = sum(1 for r in csv.DictReader((exp / "h11_story_qa_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11sq2_records = sum(1 for r in csv.DictReader((exp / "h11_story_qa_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10rot_records = sum(1 for r in csv.DictReader((exp / "h10_rotation_rule_v4" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06ps_records = sum(1 for r in csv.DictReader((exp / "h06_partial_sharing_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15tfs_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_transformer_scaling_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h08d_records = sum(1 for r in csv.DictReader((exp / "h08_autonomous_basis_v4" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10ref_records = sum(1 for r in csv.DictReader((exp / "h10_reflection_rule_v5" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    rlrp_records = sum(1 for r in csv.DictReader((exp / "rl_reward_provision_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11srl_records = sum(1 for r in csv.DictReader((exp / "h11_story_rl_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    rlrp2_records = sum(1 for r in csv.DictReader((exp / "rl_reward_provision_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rl_records = sum(1 for r in csv.DictReader((exp / "h06_rl_task_scheduling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h08rl_records = sum(1 for r in csv.DictReader((exp / "h08_rl_basis_transfer_v5" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15gsc_records = sum(1 for r in csv.DictReader((exp / "h15_tuned_gru_scaling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11rel_records = sum(1 for r in csv.DictReader((exp / "h11_twohop_relqa_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h17f_records = sum(1 for r in csv.DictReader((exp / "r17_function_count_scaling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h17m_records = sum(1 for r in csv.DictReader((exp / "r17_multiarch_function_scaling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11rc_records = sum(1 for r in csv.DictReader((exp / "h11_twohop_relqa_curriculum_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10rl_records = sum(1 for r in csv.DictReader((exp / "h10_rl_rotation_rule_v6" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rlm_records = sum(1 for r in csv.DictReader((exp / "h06_rl_movement_scheduling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rr_records = sum(1 for r in csv.DictReader((exp / "h06_rl_rehearsal_scheduling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11cot_records = sum(1 for r in csv.DictReader((exp / "h11_relqa_cot_rl_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11mct_records = sum(1 for r in csv.DictReader((exp / "h11_relqa_mixed_cot_rl_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10d4_records = sum(1 for r in csv.DictReader((exp / "h10_d4_rl_rule_scheduling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    r12v3_records = sum(1 for r in csv.DictReader((exp / "r12_cumulative_circuit_reuse_v3" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h15lm_records = sum(1 for r in csv.DictReader((exp / "h15_large_multiarch_scaling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h08bs_records = sum(1 for r in csv.DictReader((exp / "h08_rl_basis_selection_v6" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h11act_records = sum(1 for r in csv.DictReader((exp / "h11_relqa_anneal_cot_rl_v3" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h10d4j_records = sum(1 for r in csv.DictReader((exp / "h10_d4_jepa_rl_rule_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16sc_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v2_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rpl_records = sum(1 for r in csv.DictReader((exp / "h06_rl_replay_scheduling_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v3_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v3" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v4_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v4" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v5_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v5" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v6_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v6" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v7_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v7" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v8_records = sum(1 for r in csv.DictReader((exp / "h16_sync_replay_v8" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v9_records = sum(1 for r in csv.DictReader((exp / "h16_sync_replay_v9" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06pg_records = sum(1 for r in csv.DictReader((exp / "h06_rl_plasticity_gating_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06ju_records = sum(1 for r in csv.DictReader((exp / "h06_joint_upper_bound_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06gb_records = sum(1 for r in csv.DictReader((exp / "h06_gradient_balancing_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rt_records = sum(1 for r in csv.DictReader((exp / "h06_replay_ratio_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v10_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v10" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06jl_records = sum(1 for r in csv.DictReader((exp / "h06_joint_long_budget_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rb_records = sum(1 for r in csv.DictReader((exp / "h06_joint_budget_robustness_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06gm_records = sum(1 for r in csv.DictReader((exp / "h06_gate_margin_seed_factors_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06tp_records = sum(1 for r in csv.DictReader((exp / "h06_trajectory_predictors_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06fd_records = sum(1 for r in csv.DictReader((exp / "h06_finer_diagnostics_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v18_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v18" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v19_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v19" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06sv_records = sum(1 for r in csv.DictReader((exp / "h06_seed_variance_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v20_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v20" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v21_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v21" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v22_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v22" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v23_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v23" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h16v24_records = sum(1 for r in csv.DictReader((exp / "h16_sync_coupled_v24" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rp2_records = sum(1 for r in csv.DictReader((exp / "h06_replay_capacity_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rg_records = sum(1 for r in csv.DictReader((exp / "h06_gate_triggered_replay_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g3_records = sum(1 for r in csv.DictReader((exp / "h06_gate_triggered_replay_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06nr_records = sum(1 for r in csv.DictReader((exp / "h06_noise_replication_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06pr_records = sum(1 for r in csv.DictReader((exp / "h06_protect_acquire_replay_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g5_records = sum(1 for r in csv.DictReader((exp / "h06_protect_acquire_replay_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g6_records = sum(1 for r in csv.DictReader((exp / "h06_pa_pertask_v3" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g7_records = sum(1 for r in csv.DictReader((exp / "h06_pa_pertask_v4" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g8_records = sum(1 for r in csv.DictReader((exp / "h06_pa_pertask_v5" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g9_records = sum(1 for r in csv.DictReader((exp / "h06_pa_pertask_v6" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g10_records = sum(1 for r in csv.DictReader((exp / "h06_width_capacity_v7" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g12_records = sum(1 for r in csv.DictReader((exp / "h06_pa_fourtask_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g13_records = sum(1 for r in csv.DictReader((exp / "h06_fivetask_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06g14_records = sum(1 for r in csv.DictReader((exp / "h06_sixtask_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06xs_records = sum(1 for r in csv.DictReader((exp / "h06_perstep_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06o_records = sum(1 for r in csv.DictReader((exp / "h06_order_replication_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06of_records = sum(1 for r in csv.DictReader((exp / "h06_order_init_factorial_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06is_records = sum(1 for r in csv.DictReader((exp / "h06_init_structure_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06ii_records = sum(1 for r in csv.DictReader((exp / "h06_init_intervention_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06or_records = sum(1 for r in csv.DictReader((exp / "h06_order_init_replicated_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rm_records = sum(1 for r in csv.DictReader((exp / "h06_replay_movecost_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06jb_records = sum(1 for r in csv.DictReader((exp / "h06_joint_budget_replay_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06os_records = sum(1 for r in csv.DictReader((exp / "h06_order_init_replicated_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06oi_records = sum(1 for r in csv.DictReader((exp / "h06_order_cond_intervention_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06oj_records = sum(1 for r in csv.DictReader((exp / "h06_order_cond_intervention_v2" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06ok_records = sum(1 for r in csv.DictReader((exp / "h06_rank1_intervention_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06ol_records = sum(1 for r in csv.DictReader((exp / "h06_perorder_rank1_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06tunem = json.loads((exp / "h06_activation_tuning_v1" / "h06tune_manifest.json").read_text(encoding="utf-8"))
    h06tune_bad = [r for r, i in h06tunem["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06tune_root = LIB / "ARC_AOS_h06_activation_tuning_v1"; h06tune_ds = h06tune_root / h06tunem["dataset"]["path"]
    h06tune_ok = h06tune_ds.is_file() and raw_hash(h06tune_ds) == h06tunem["dataset"]["sha256_raw"]
    add("h06_activation_tuning_prerun_manifest_and_dataset", len(h06tune_bad) == 0 and h06tune_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06tunem["text_files"]), h06tune_bad, h06tune_ok))
    h06tune_arch = check_archive("h06_activation_tuning_v1", exp / "h06_activation_tuning_v1" / "archive_manifest.csv", h06tune_root)
    vh06tune = json.loads((exp / "h06_activation_tuning_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_activation_tuning_v1", vh06tune.get("pass") is True and vh06tune.get("checks_passed") == 7 and vh06tune.get("checks_total") == 7 and vh06tune.get("criteria", {}).get("best_arm") == "GELU_LR003" and vh06tune.get("replay_bitwise") is False, "pass=%s checks=%s/%s replay_bitwise=%s (GPU bitwise replay documented as infeasible)" % (vh06tune.get("pass"), vh06tune.get("checks_passed"), vh06tune.get("checks_total"), vh06tune.get("replay_bitwise")))
    h06widem = json.loads((exp / "h06_wider_core_v1" / "h06wide_manifest.json").read_text(encoding="utf-8"))
    h06wide_bad = [r for r, i in h06widem["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06wide_root = LIB / "ARC_AOS_h06_wider_core_v1"; h06wide_ds = h06wide_root / h06widem["dataset"]["path"]
    h06wide_ok = h06wide_ds.is_file() and raw_hash(h06wide_ds) == h06widem["dataset"]["sha256_raw"]
    add("h06_wider_core_prerun_manifest_and_dataset", len(h06wide_bad) == 0 and h06wide_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06widem["text_files"]), h06wide_bad, h06wide_ok))
    h06wide_arch = check_archive("h06_wider_core_v1", exp / "h06_wider_core_v1" / "archive_manifest.csv", h06wide_root)
    vh06wide = json.loads((exp / "h06_wider_core_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_wider_core_v1", vh06wide.get("pass") is True and vh06wide.get("checks_passed") == 7 and vh06wide.get("checks_total") == 7 and vh06wide.get("criteria", {}).get("best_arm") == "GELU_LR003", "pass=%s checks=%s/%s (label inherited; width-112 study)" % (vh06wide.get("pass"), vh06wide.get("checks_passed"), vh06wide.get("checks_total")))
    h06vsm = json.loads((exp / "h06_vs_transformer_v1" / "h06vs_manifest.json").read_text(encoding="utf-8"))
    h06vs_bad = [r for r, i in h06vsm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06vs_root = LIB / "ARC_AOS_h06_vs_transformer_v1"; h06vs_ds = h06vs_root / h06vsm["dataset"]["path"]
    h06vs_ok = h06vs_ds.is_file() and raw_hash(h06vs_ds) == h06vsm["dataset"]["sha256_raw"]
    add("h06_vs_transformer_prerun_manifest_and_dataset", len(h06vs_bad) == 0 and h06vs_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06vsm["text_files"]), h06vs_bad, h06vs_ok))
    h06vs_arch = check_archive("h06_vs_transformer_v1", exp / "h06_vs_transformer_v1" / "archive_manifest.csv", h06vs_root)
    vh06vs = json.loads((exp / "h06_vs_transformer_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_vs_transformer_v1", vh06vs.get("pass") is True and vh06vs.get("checks_passed") == 7 and vh06vs.get("checks_total") == 7 and vh06vs.get("verdicts", {}).get("overall") == "H06_ARC_MATCHES_TF_EXPLORATORY", "pass=%s checks=%s/%s" % (vh06vs.get("pass"), vh06vs.get("checks_passed"), vh06vs.get("checks_total")))
    h06tune_records = sum(1 for r in csv.DictReader((exp / "h06_activation_tuning_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06wide_records = sum(1 for r in csv.DictReader((exp / "h06_wider_core_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rlcm = json.loads((exp / "h06_rl_credit_v1" / "h06rlc_manifest.json").read_text(encoding="utf-8"))
    h06rlc_bad = [r for r, i in h06rlcm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06rlc_root = LIB / "ARC_AOS_h06_rl_credit_v1"; h06rlc_ds = h06rlc_root / h06rlcm["dataset"]["path"]
    h06rlc_ok = h06rlc_ds.is_file() and raw_hash(h06rlc_ds) == h06rlcm["dataset"]["sha256_raw"]
    add("h06_rl_credit_prerun_manifest_and_dataset", len(h06rlc_bad) == 0 and h06rlc_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06rlcm["text_files"]), h06rlc_bad, h06rlc_ok))
    h06rlc_arch = check_archive("h06_rl_credit_v1", exp / "h06_rl_credit_v1" / "archive_manifest.csv", h06rlc_root)
    vh06rlc = json.loads((exp / "h06_rl_credit_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_rl_credit_v1", vh06rlc.get("pass") is True and vh06rlc.get("checks_passed") == 6 and vh06rlc.get("checks_total") == 6 and vh06rlc.get("verdicts", {}).get("overall") in ("H06_RL_CREDIT_V1_SUPPORTED", "H06_RL_CREDIT_V1_NOT_SUPPORTED"), "pass=%s checks=%s/%s overall=%s" % (vh06rlc.get("pass"), vh06rlc.get("checks_passed"), vh06rlc.get("checks_total"), vh06rlc.get("verdicts", {}).get("overall")))
    h06wlm = json.loads((exp / "h06_width_lr_replay_v1" / "h06wl_manifest.json").read_text(encoding="utf-8"))
    h06wl_bad = [r for r, i in h06wlm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    h06wl_root = LIB / "ARC_AOS_h06_width_lr_replay_v1"; h06wl_ds = h06wl_root / h06wlm["dataset"]["path"]
    h06wl_ok = h06wl_ds.is_file() and raw_hash(h06wl_ds) == h06wlm["dataset"]["sha256_raw"]
    add("h06_width_lr_replay_prerun_manifest_and_dataset", len(h06wl_bad) == 0 and h06wl_ok, "text_files=%d bad=%s dataset_ok=%s" % (len(h06wlm["text_files"]), h06wl_bad, h06wl_ok))
    h06wl_arch = check_archive("h06_width_lr_replay_v1", exp / "h06_width_lr_replay_v1" / "archive_manifest.csv", h06wl_root)
    vh06wl = json.loads((exp / "h06_width_lr_replay_v1" / "verification.json").read_text(encoding="utf-8"))
    add("verification_h06_width_lr_replay_v1", vh06wl.get("pass") is True and vh06wl.get("checks_passed") == 7 and vh06wl.get("checks_total") == 7 and vh06wl.get("verdicts", {}).get("overall") == "H06_WIDTH_LR_REPLAY_V1_SUPPORTED", "pass=%s checks=%s/%s overall=%s" % (vh06wl.get("pass"), vh06wl.get("checks_passed"), vh06wl.get("checks_total"), vh06wl.get("verdicts", {}).get("overall")))
    h06vs_records = sum(1 for r in csv.DictReader((exp / "h06_vs_transformer_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06wl_records = sum(1 for r in csv.DictReader((exp / "h06_width_lr_replay_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h06rlc_records = sum(1 for r in csv.DictReader((exp / "h06_rl_credit_v1" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    h08c_records = sum(1 for r in csv.DictReader((exp / "h08_autonomous_basis_v3" / "archive_manifest.csv").open(encoding="utf-8", newline="")) if r["relative_path"].startswith("records/"))
    ledger_total = p1_records + k_records + p2_records + h03_records + h04_records + h08_records + h15_records + h15s_records + h11_records + h15t_records + h11l_records + h10_records + h10a_records + h11v_records + h11f_records + h15ma_records + h15g_records + h15tf_records + h15tt_records + h15l_records + h11lang_records + h03a_records + h08b_records + h15x_records + h10v2_records + h11m_records + h15ms_records + h11kv_records + h06s_records + h11a_records + h15tm_records + h15ttf_records + h11ag_records + h15tsr_records + h08c_records + h06ms_records + h10r3_records + h11gr_records + h15lsc_records + h11st_records + h11sq2_records + h10rot_records + h06ps_records + h15tfs_records + h08d_records + h10ref_records + rlrp_records + h11srl_records + rlrp2_records + h06rl_records + h08rl_records + h15gsc_records + h11rel_records + h17f_records + h17m_records + h11rc_records + h10rl_records + h06rlm_records + h06rr_records + h11cot_records + h11mct_records + h10d4_records + r12v3_records + h15lm_records + h08bs_records + h11act_records + h10d4j_records + h16sc_records + h16v2_records + h06rpl_records + h16v3_records + h16v4_records + h16v5_records + h16v6_records + h16v7_records + h16v8_records + h16v9_records + h06pg_records + h06ju_records + h06gb_records + h06rt_records + h16v10_records + h06jl_records + h06rb_records + h06gm_records + h06tp_records + h06fd_records + h16v18_records + h16v19_records + h06sv_records + h16v20_records + h16v21_records + h16v22_records + h16v23_records + h16v24_records + h06rp2_records + h06rg_records + h06g3_records + h06nr_records + h06pr_records + h06g5_records + h06g6_records + h06g7_records + h06g8_records + h06g9_records + h06g10_records + h06g12_records + h06g13_records + h06g14_records + h06xs_records + h06o_records + h06of_records + h06is_records + h06ii_records + h06or_records + h06rm_records + h06jb_records + h06os_records + h06oi_records + h06oj_records + h06ok_records + h06ol_records + h06tune_records + h06wide_records + h06vs_records + h06rlc_records + h06wl_records
    _got_counts = (p1_records, k_records, p2_records, h03_records, h04_records, h08_records, h15_records, h15s_records, h11_records, h15t_records, h11l_records, h10_records, h10a_records, h11v_records, h11f_records, h15ma_records, h15g_records, h15tf_records, h15tt_records, h15l_records, h11lang_records, h03a_records, h08b_records, h15x_records, h10v2_records, h11m_records, h15ms_records, h11kv_records, h06s_records, h11a_records, h15tm_records, h15ttf_records, h11ag_records, h15tsr_records, h08c_records, h06ms_records, h10r3_records, h11gr_records, h15lsc_records, h11st_records, h11sq2_records, h10rot_records, h06ps_records, h15tfs_records, h08d_records, h10ref_records, rlrp_records, h11srl_records, rlrp2_records, h06rl_records, h08rl_records, h15gsc_records, h11rel_records, h17f_records, h17m_records, h11rc_records, h10rl_records, h06rlm_records, h06rr_records, h11cot_records, h11mct_records, h10d4_records, r12v3_records, h15lm_records, h08bs_records, h11act_records, h10d4j_records, h16sc_records, h16v2_records, h06rpl_records, h16v3_records, h16v4_records, h16v5_records, h16v6_records, h16v7_records, h16v8_records, h16v9_records, h06pg_records, h06ju_records, h06gb_records, h06rt_records, h16v10_records, h06jl_records, h06rb_records, h06gm_records, h06tp_records, h06fd_records, h16v18_records, h16v19_records, h06sv_records, h16v20_records, h16v21_records, h16v22_records, h16v23_records, h16v24_records, h06rp2_records, h06rg_records, h06g3_records, h06nr_records, h06pr_records, h06g5_records, h06g6_records, h06g7_records, h06g8_records, h06g9_records, h06g10_records, h06g12_records, h06g13_records, h06g14_records, h06xs_records, h06o_records, h06of_records, h06is_records, h06ii_records, h06or_records, h06rm_records, h06jb_records, h06os_records, h06oi_records, h06oj_records, h06ok_records, h06ol_records, h06tune_records, h06wide_records, h06vs_records, h06rlc_records, h06wl_records, ledger_total)
    _want_counts = (180, 320, 744, 36, 48, 9, 6, 9, 3, 9, 3, 6, 6, 3, 3, 12, 9, 6, 12, 9, 12, 18, 15, 12, 9, 6, 36, 9, 18, 9, 48, 36, 15, 60, 15, 9, 9, 12, 72, 18, 18, 12, 18, 54, 15, 12, 15, 15, 15, 15, 18, 72, 12, 27, 27, 12, 15, 18, 18, 12, 12, 15, 18, 78, 18, 12, 18, 21, 15, 18, 18, 18, 15, 15, 15, 18, 15, 21, 15, 15, 15, 15, 12, 12, 10, 10, 10, 15, 18, 20, 21, 15, 18, 15, 15, 18, 15, 12, 16, 12, 12, 12, 30, 24, 36, 18, 18, 18, 18, 10, 8, 12, 12, 12, 12, 12, 24, 24, 12, 24, 20, 30, 18, 6, 6, 30, 18, 3451)
    add("ledger_record_counts", _got_counts == _want_counts, f"mismatch={[(i, g, w) for i, (g, w) in enumerate(zip(_got_counts, _want_counts)) if g != w]} total={ledger_total} "
        f"phase1={p1_records} kernel={k_records} phase2={p2_records} h03={h03_records} h04={h04_records} h08={h08_records} h15={h15_records} h15s={h15s_records} h11={h11_records} h15t={h15t_records} total={ledger_total} "
        f"diagnostic=0 h01=0 h13=0 h12=0 h05=0 h14=0")

    status = json.loads((ROOT / "STATUS.json").read_text(encoding="utf-8"))
    add("status_ledger_matches",
        status.get("learning_runs_started") == 3451 and status.get("learning_runs_completed") == 3451
        and status.get("learning_run_cap") == "none_user_authorized_2026_12_17"
        and vk.get("new_learning_attempts") == 320 and vk.get("cumulative_learning_attempts") == 500
        and v2.get("new_learning_attempts") == 744 and v2.get("cumulative_learning_attempts") == 1244
        and v2.get("learning_run_cap") == 2000 and phase2_manifest.get("maximum_new_learning_runs") == 744
        and v03.get("new_learning_attempts") == 36 and v04.get("new_learning_attempts") == 48
        and v08.get("new_learning_attempts") == 9 and v15.get("new_learning_attempts") == 6
        and v15s.get("new_learning_attempts") == 9 and v11.get("new_learning_attempts") == 3 and v15t.get("new_learning_attempts") == 9 and v11l.get("new_learning_attempts") == 3 and v10.get("new_learning_attempts") == 6 and v10a.get("new_learning_attempts") == 6 and v11v.get("new_learning_attempts") == 3 and v11f.get("new_learning_attempts") == 3 and v15ma.get("new_learning_attempts") == 12 and v15g.get("new_learning_attempts") == 9 and v15tf.get("new_learning_attempts") == 6 and v15tt.get("new_learning_attempts") == 12 and v15l.get("new_learning_attempts") == 9 and v11lang.get("new_learning_attempts") == 12 and v03a.get("new_learning_attempts") == 18 and v08b.get("new_learning_attempts") == 15 and v15x.get("new_learning_attempts") == 12 and v14c.get("new_learning_attempts") == 0 and v10v2.get("new_learning_attempts") == 9 and v11m.get("new_learning_attempts") == 6 and v15ms.get("new_learning_attempts") == 36 and v11kv.get("new_learning_attempts") == 9 and v06s.get("new_learning_attempts") == 18 and v12c.get("new_learning_attempts") == 0 and v11a.get("new_learning_attempts") == 9 and v11r.get("new_learning_attempts") == 0 and v15tm.get("new_learning_attempts") == 48 and v15ttf.get("new_learning_attempts") == 36 and v11ag.get("new_learning_attempts") == 15 and v15tsr.get("new_learning_attempts") == 60 and v08c.get("new_learning_attempts") == 15 and v06ms.get("new_learning_attempts") == 9 and v10r3.get("new_learning_attempts") == 9 and v11gr.get("new_learning_attempts") == 12 and v15lsc.get("new_learning_attempts") == 72 and v11st.get("new_learning_attempts") == 18 and v11sq2.get("new_learning_attempts") == 18 and v10rot.get("new_learning_attempts") == 12 and v06ps.get("new_learning_attempts") == 18 and v15tfs.get("new_learning_attempts") == 54 and v08d.get("new_learning_attempts") == 15 and v10ref.get("new_learning_attempts") == 12 and vrlrp.get("new_learning_attempts") == 15 and v11srl.get("new_learning_attempts") == 15 and vrlp2.get("new_learning_attempts") == 15 and vh06rl.get("new_learning_attempts") == 15 and vh08rl.get("new_learning_attempts") == 18 and vh15gsc.get("new_learning_attempts") == 72 and vh11rel.get("new_learning_attempts") == 12 and vh17f.get("new_learning_attempts") == 27 and vh17m.get("new_learning_attempts") == 27 and vh11rc.get("new_learning_attempts") == 12 and vh10rl.get("new_learning_attempts") == 15 and vh06rlm.get("new_learning_attempts") == 18 and vh06rr.get("new_learning_attempts") == 18 and vh11cot.get("new_learning_attempts") == 12 and vh11mct.get("new_learning_attempts") == 12 and vh10d4.get("new_learning_attempts") == 15 and vr12v3.get("new_learning_attempts") == 18 and vh15lm.get("new_learning_attempts") == 78 and vh08bs.get("new_learning_attempts") == 18 and vh11act.get("new_learning_attempts") == 12 and vh10d4j.get("new_learning_attempts") == 18 and vh16sc.get("new_learning_attempts") == 21 and vh16v2.get("new_learning_attempts") == 15 and vh06rpl.get("new_learning_attempts") == 18 and vh16v3.get("new_learning_attempts") == 18 and vh16v4.get("new_learning_attempts") == 18 and vh16v5.get("new_learning_attempts") == 15 and vh16v6.get("new_learning_attempts") == 15 and vh16v7.get("new_learning_attempts") == 15 and vh16v8.get("new_learning_attempts") == 18 and vh16v9.get("new_learning_attempts") == 15 and vh06pg.get("new_learning_attempts") == 21 and vh06ju.get("new_learning_attempts") == 15 and vh06gb.get("new_learning_attempts") == 15 and vh06rt.get("new_learning_attempts") == 15 and vh16v10.get("new_learning_attempts") == 15 and vh06jl.get("new_learning_attempts") == 12 and vh06rb.get("new_learning_attempts") == 12 and vh06gm.get("new_learning_attempts") == 10 and vh06tp.get("new_learning_attempts") == 10 and vh06fd.get("new_learning_attempts") == 10 and vh16v18.get("new_learning_attempts") == 15 and vh16v19.get("new_learning_attempts") == 18 and vh16v20.get("new_learning_attempts") == 21 and vh16v21.get("new_learning_attempts") == 15 and vh16v22.get("new_learning_attempts") == 18 and vh16v23.get("new_learning_attempts") == 15 and vh16v24.get("new_learning_attempts") == 15 and vh06rlc.get("new_learning_attempts") == 30 and vh06wl.get("new_learning_attempts") == 18,
        f"STATUS={status.get('learning_runs_completed')}/{status.get('learning_run_cap')} "
        f"kernel={vk.get('new_learning_attempts')}/{vk.get('cumulative_learning_attempts')} "
        f"phase2={v2.get('new_learning_attempts')}/{v2.get('cumulative_learning_attempts')} "
        f"h03={v03.get('new_learning_attempts')} h04={v04.get('new_learning_attempts')} h08={v08.get('new_learning_attempts')} h15={v15.get('new_learning_attempts')} h15s={v15s.get('new_learning_attempts')} h11={v11.get('new_learning_attempts')} h15t={v15t.get('new_learning_attempts')}")
    add("status_verdict_fields",
        status.get("phase_1_diagnostic_v1", {}).get("verdict") == "FUNCTION_EVALUATION_DOMINATED"
        and status.get("phase_2_fusion_v1", {}).get("exploratory_gate") == "PASS"
        and status.get("phase_2_fusion_v1", {}).get("confirmation") == "PASS"
        and status.get("phase_2_fusion_v1", {}).get("major_confirmation") == "PASS"
        and status.get("phase_2_fusion_v1", {}).get("verification_final") == "PASS 17/17 (v2)"
        and status.get("h01_one_step_square_v1", {}).get("verifier") == "PASS 7/7"
        and status.get("h01_one_step_square_v1", {}).get("new_learning_attempts") == 0
        and status.get("h13_memory_accounting_v1", {}).get("verifier") == "PASS 7/7"
        and status.get("h13_memory_accounting_v1", {}).get("new_learning_attempts") == 0
        and status.get("h12_inference_cost_v1", {}).get("verifier") == "PASS 9/9 (v2)"
        and status.get("h12_inference_cost_v1", {}).get("new_learning_attempts") == 0
        and status.get("h12_inference_cost_v1", {}).get("decision") == "H12_INFERENCE_COST_NOT_REDUCED"
        and status.get("h05_circuit_specialization_v1", {}).get("verifier") == "PASS 8/8"
        and status.get("h05_circuit_specialization_v1", {}).get("new_learning_attempts") == 0
        and status.get("h05_circuit_specialization_v1", {}).get("verdict") == "NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET"
        and status.get("h03_intermittent_plasticity_v1", {}).get("verifier") == "PASS 7/7"
        and status.get("h03_intermittent_plasticity_v1", {}).get("new_learning_attempts") == 36
        and status.get("h03_intermittent_plasticity_v1", {}).get("verdict") == "H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED"
        and status.get("h04_h06_aggregation_cost_v1", {}).get("verifier") == "PASS 7/7"
        and status.get("h04_h06_aggregation_cost_v1", {}).get("new_learning_attempts") == 48
        and status.get("h04_h06_aggregation_cost_v1", {}).get("h04_verdict") == "H04_CAUSAL_AGGREGATION_SUPPORTED"
        and status.get("h04_h06_aggregation_cost_v1", {}).get("h06_proxy_verdict") == "H06_WIRING_PROXY_REDUCED"
        and status.get("h14_path_optimization_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h14_path_optimization_v1", {}).get("new_learning_attempts") == 0
        and status.get("h14_path_optimization_v1", {}).get("verdict") == "H14_PATH_OPTIMIZATION_SUPPORTED"
        and status.get("h08_h09_basis_composite_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h08_h09_basis_composite_v1", {}).get("new_learning_attempts") == 9
        and status.get("h08_h09_basis_composite_v1", {}).get("h09_verdict") == "H09_BASIS_REUSE_SUPPORTED"
        and status.get("h08_h09_basis_composite_v1", {}).get("h08_verdict") == "H08_AUTONOMOUS_BASIS_NOT_VERIFIED"
        and status.get("h15_looped_tf_pilot_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h15_looped_tf_pilot_v1", {}).get("new_learning_attempts") == 6
        and status.get("h15_looped_tf_pilot_v1", {}).get("verdict") == "H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED"
        and status.get("h15_scaling_pilot_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_scaling_pilot_v1", {}).get("new_learning_attempts") == 9
        and status.get("h15_scaling_pilot_v1", {}).get("verdict") == "H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED"
        and status.get("h11_token_io_parity_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h11_token_io_parity_v1", {}).get("new_learning_attempts") == 3
        and status.get("h11_token_io_parity_v1", {}).get("verdict") == "H11_PARITY_NOT_LEARNED"
        and status.get("h15_tuned_tf_pilot_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h15_tuned_tf_pilot_v1", {}).get("new_learning_attempts") == 9
        and status.get("h15_tuned_tf_pilot_v1", {}).get("verdict") == "H15_TUNED_ARC_PARAM_EFFICIENT_NOT_SUPPORTED"
        and status.get("h11_last_token_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_last_token_v1", {}).get("new_learning_attempts") == 3
        and status.get("h11_last_token_v1", {}).get("verdict") == "H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED"
        and status.get("h10_jepa_structure_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_jepa_structure_v1", {}).get("new_learning_attempts") == 6
        and status.get("h10_jepa_structure_v1", {}).get("verdict") == "H10_JEPA_AUX_NOT_SUPPORTED"
        and status.get("h10_arc_jepa_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_arc_jepa_v1", {}).get("new_learning_attempts") == 6
        and status.get("h10_arc_jepa_v1", {}).get("verdict") == "H10_ARC_JEPA_NOT_SUPPORTED"
        and status.get("h11_vocab_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_vocab_v1", {}).get("new_learning_attempts") == 3
        and status.get("h11_vocab_v1", {}).get("verdict") == "H11_VOCAB_LENGTH_GENERALIZATION_SUPPORTED"
        and status.get("h11_first_token_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h11_first_token_v1", {}).get("new_learning_attempts") == 3
        and status.get("h11_first_token_v1", {}).get("verdict") == "H11_FIRST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED"
        and status.get("h15_multiarch_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_multiarch_v1", {}).get("new_learning_attempts") == 12
        and status.get("h15_multiarch_v1", {}).get("h15_quality_verdict") == "H15_MULTIARCH_QUALITY_SUPPORTED"
        and status.get("h15_multiarch_v1", {}).get("h15_param_mac_verdict") == "H15_MULTIARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h15_gru_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_gru_v1", {}).get("new_learning_attempts") == 9
        and status.get("h15_gru_v1", {}).get("h15_quality_verdict") == "H15_RNN_ARC_QUALITY_SUPPORTED"
        and status.get("h15_gru_v1", {}).get("h15_param_efficiency_verdict") == "H15_RNN_ARC_PARAM_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h15_transformer_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h15_transformer_v1", {}).get("new_learning_attempts") == 6
        and status.get("h15_transformer_v1", {}).get("h15_quality_verdict") == "H15_TRANSFORMER_ARC_QUALITY_SUPPORTED"
        and status.get("h15_transformer_v1", {}).get("h15_param_efficiency_verdict") == "H15_TRANSFORMER_ARC_PARAM_EFFICIENCY_SUPPORTED"
        and status.get("h15_transformer_tuned_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_transformer_tuned_v1", {}).get("new_learning_attempts") == 12
        and status.get("h15_transformer_tuned_v1", {}).get("h15_quality_verdict") == "H15_TF_TUNED_ARC_QUALITY_SUPPORTED"
        and status.get("h15_transformer_tuned_v1", {}).get("h15_param_efficiency_verdict") == "H15_TF_TUNED_ARC_PARAM_EFFICIENCY_SUPPORTED"
        and status.get("h15_lstm_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_lstm_v1", {}).get("new_learning_attempts") == 9
        and status.get("h15_lstm_v1", {}).get("h15_quality_verdict") == "H15_LSTM_ARC_QUALITY_SUPPORTED"
        and status.get("h15_lstm_v1", {}).get("h15_param_efficiency_verdict") == "H15_LSTM_ARC_PARAM_EFFICIENCY_SUPPORTED"
        and status.get("h11_language_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_language_v1", {}).get("new_learning_attempts") == 12
        and status.get("h11_language_v1", {}).get("overall_verdict") == "H11_LANGUAGE_PROTOTYPE_NOT_SUPPORTED"
        and status.get("h03_anomaly_plasticity_v1", {}).get("verifier") == "PASS 7/7"
        and status.get("h03_anomaly_plasticity_v1", {}).get("new_learning_attempts") == 18
        and status.get("h03_anomaly_plasticity_v1", {}).get("verdict") == "H03_ANOMALY_PLASTICITY_NOT_SUPPORTED"
        and status.get("h08_autonomous_basis_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h08_autonomous_basis_v2", {}).get("new_learning_attempts") == 15
        and status.get("h08_autonomous_basis_v2", {}).get("verdict") == "H08_MULTITASK_BASIS_TRANSFER_SUPPORTED"
        and status.get("h08_autonomous_basis_v2", {}).get("broad_h08_status") == "NOT_VERIFIED"
        and status.get("h15_extra_arch_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_extra_arch_v1", {}).get("new_learning_attempts") == 12
        and status.get("h15_extra_arch_v1", {}).get("verdicts", {}).get("overall_quality") == "H15_EXTRA_ARCH_ARC_QUALITY_SUPPORTED"
        and status.get("h15_extra_arch_v1", {}).get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h14_circuit_interventions_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h14_circuit_interventions_v2", {}).get("new_learning_attempts") == 0
        and status.get("h14_circuit_interventions_v2", {}).get("h04_verdict") == "H04_CIRCUIT_SHARING_NOT_SUPPORTED"
        and status.get("h14_circuit_interventions_v2", {}).get("h14_verdict") == "H14_TEMPORAL_PATH_OPTIMIZATION_SUPPORTED"
        and status.get("h10_arc_jepa_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_arc_jepa_v2", {}).get("new_learning_attempts") == 9
        and status.get("h10_arc_jepa_v2", {}).get("verdicts", {}).get("primary") == "H10_ARC_JEPA_EMA_VICREG_NOT_SUPPORTED"
        and status.get("h10_arc_jepa_v2", {}).get("verdicts", {}).get("jepa_ema") == "H10_ARC_JEPA_EMA_NOT_SUPPORTED"
        and status.get("h11_markov_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_markov_v1", {}).get("new_learning_attempts") == 6
        and status.get("h11_markov_v1", {}).get("overall_verdict") == "H11_MARKOV_LENGTH_GENERALIZATION_SUPPORTED"
        and status.get("h15_multiscale_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_multiscale_v1", {}).get("new_learning_attempts") == 36
        and status.get("h15_multiscale_v1", {}).get("verdicts", {}).get("quality") == "H15_MULTISCALE_ARC_QUALITY_NOT_SUPPORTED"
        and status.get("h15_multiscale_v1", {}).get("verdicts", {}).get("param_mac_efficiency") == "H15_MULTISCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h11_kv_comparison_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h11_kv_comparison_v1", {}).get("new_learning_attempts") == 9
        and status.get("h11_kv_comparison_v1", {}).get("overall_verdict") == "H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h06_sharing_intervention_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_sharing_intervention_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_sharing_intervention_v1", {}).get("verdicts", {}).get("lowrank_sharing") == "H06_LOWRANK_SHARING_NOT_SUPPORTED"
        and status.get("h06_sharing_intervention_v1", {}).get("verdicts", {}).get("strong_move_cost") == "H06_STRONG_MOVE_COST_NOT_SUPPORTED"
        and status.get("r12_circuit_reuse_v1", {}).get("verifier") == "PASS 5/5"
        and status.get("r12_circuit_reuse_v1", {}).get("new_learning_attempts") == 0
        and status.get("r12_circuit_reuse_v1", {}).get("verdict") == "R12_CIRCUIT_REUSE_SUPPORTED"
        and status.get("h11_assoc_kv_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_assoc_kv_v1", {}).get("new_learning_attempts") == 9
        and status.get("h11_assoc_kv_v1", {}).get("overall_verdict") == "H11_ASSOC_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h15_tuned_multiarch_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_tuned_multiarch_v1", {}).get("new_learning_attempts") == 48
        and status.get("h15_tuned_multiarch_v1", {}).get("verdicts", {}).get("overall_quality") == "H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED"
        and status.get("h15_tuned_multiarch_v1", {}).get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_TUNED_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("r11_rule_agreement_v1", {}).get("verifier") == "PASS 4/4"
        and status.get("r11_rule_agreement_v1", {}).get("new_learning_attempts") == 0
        and status.get("r11_rule_agreement_v1", {}).get("verdict") == "R11_STATE_RULE_DISSOCIATION_SUPPORTED"
        and status.get("h15_tuned_transformer_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_tuned_transformer_v1", {}).get("new_learning_attempts") == 36
        and status.get("h15_tuned_transformer_v1", {}).get("verdicts", {}).get("quality") == "H15_TUNED_TF2L_ARC_QUALITY_NOT_SUPPORTED"
        and status.get("h15_tuned_transformer_v1", {}).get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_TF2L_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h11_agreement_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_agreement_v1", {}).get("new_learning_attempts") == 15
        and status.get("h11_agreement_v1", {}).get("overall_verdict") == "H11_AGREEMENT_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h15_tuned_ssm_rwkv_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_tuned_ssm_rwkv_v1", {}).get("new_learning_attempts") == 60
        and status.get("h15_tuned_ssm_rwkv_v1", {}).get("verdicts", {}).get("overall_quality") == "H15_TUNED_SSMRWKV_ARC_QUALITY_SUPPORTED"
        and status.get("h15_tuned_ssm_rwkv_v1", {}).get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_TUNED_SSMRWKV_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h08_autonomous_basis_v3", {}).get("verifier") == "PASS 6/6"
        and status.get("h08_autonomous_basis_v3", {}).get("new_learning_attempts") == 15
        and status.get("h08_autonomous_basis_v3", {}).get("verdict") == "H08_V3_TRANSFER_SUPPORTED"
        and status.get("h06_multitask_sharing_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_multitask_sharing_v1", {}).get("new_learning_attempts") == 9
        and status.get("h06_multitask_sharing_v1", {}).get("verdict") == "H06_MULTITASK_SHARING_NOT_SUPPORTED"
        and status.get("h10_rule_consistency_v3", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_rule_consistency_v3", {}).get("new_learning_attempts") == 9
        and status.get("h10_rule_consistency_v3", {}).get("verdicts", {}).get("primary") == "H10_RULE_CONSISTENCY_NOT_SUPPORTED"
        and status.get("h11_grammar_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h11_grammar_v1", {}).get("new_learning_attempts") == 12
        and status.get("h11_grammar_v1", {}).get("overall_verdict") == "H11_GRAMMAR_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h15_tuned_lstm_scaling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_tuned_lstm_scaling_v1", {}).get("new_learning_attempts") == 72
        and status.get("h15_tuned_lstm_scaling_v1", {}).get("verdicts", {}).get("quality") == "H15_TUNED_LSTMSCALE_ARC_QUALITY_NOT_SUPPORTED"
        and status.get("h15_tuned_lstm_scaling_v1", {}).get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_LSTMSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h11_story_qa_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_story_qa_v1", {}).get("new_learning_attempts") == 18
        and status.get("h11_story_qa_v1", {}).get("overall_verdict") == "H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h11_story_qa_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_story_qa_v2", {}).get("new_learning_attempts") == 18
        and status.get("h11_story_qa_v2", {}).get("overall_verdict") == "H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h10_rotation_rule_v4", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_rotation_rule_v4", {}).get("new_learning_attempts") == 12
        and status.get("h10_rotation_rule_v4", {}).get("verdicts", {}).get("primary") == "H10_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED"
        and status.get("h10_rotation_rule_v4", {}).get("verdicts", {}).get("exploratory_combined") == "H10_ROTATION_JEPA_RULE_CONSISTENCY_NOT_SUPPORTED"
        and status.get("h06_partial_sharing_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_partial_sharing_v2", {}).get("new_learning_attempts") == 18
        and status.get("h06_partial_sharing_v2", {}).get("verdicts", {}).get("primary") == "H06_PARTIAL_SHARING_SUPPORTED"
        and status.get("h06_partial_sharing_v2", {}).get("verdicts", {}).get("PARTIAL_R2") == "H06_PARTIAL_R2_SHARING_SUPPORTED"
        and status.get("r12_circuit_reuse_v2", {}).get("verifier") == "PASS 5/5 (v3)"
        and status.get("r12_circuit_reuse_v2", {}).get("new_learning_attempts") == 0
        and status.get("r12_circuit_reuse_v2", {}).get("verdict") == "R12_CIRCUIT_REUSE_V2_SUPPORTED"
        and status.get("h15_tuned_transformer_scaling_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_tuned_transformer_scaling_v2", {}).get("new_learning_attempts") == 54
        and status.get("h15_tuned_transformer_scaling_v2", {}).get("verdicts", {}).get("quality") == "H15_TUNED_TFSCALE_ARC_QUALITY_NOT_SUPPORTED"
        and status.get("h15_tuned_transformer_scaling_v2", {}).get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h08_autonomous_basis_v4", {}).get("verifier") == "PASS 6/6"
        and status.get("h08_autonomous_basis_v4", {}).get("new_learning_attempts") == 15
        and status.get("h08_autonomous_basis_v4", {}).get("verdict") == "H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED"
        and status.get("h10_reflection_rule_v5", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_reflection_rule_v5", {}).get("new_learning_attempts") == 12
        and status.get("h10_reflection_rule_v5", {}).get("verdicts", {}).get("primary") == "H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED"
        and status.get("h10_reflection_rule_v5", {}).get("verdicts", {}).get("exploratory_combined") == "H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED"
        and status.get("rl_reward_provision_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("rl_reward_provision_v1", {}).get("new_learning_attempts") == 15
        and status.get("rl_reward_provision_v1", {}).get("verdicts", {}).get("overall") == "RL_REWARD_PROVISION_SUPPORTED"
        and status.get("h11_story_rl_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_story_rl_v1", {}).get("new_learning_attempts") == 15
        and status.get("h11_story_rl_v1", {}).get("verdicts", {}).get("overall") == "H11_STORY_RL_NOT_SUPPORTED"
        and status.get("rl_reward_provision_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("rl_reward_provision_v2", {}).get("new_learning_attempts") == 15
        and status.get("rl_reward_provision_v2", {}).get("verdicts", {}).get("overall") == "RL_REWARD_PROVISION_V2_NOT_SUPPORTED"
        and status.get("h06_rl_task_scheduling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_rl_task_scheduling_v1", {}).get("new_learning_attempts") == 15
        and status.get("h06_rl_task_scheduling_v1", {}).get("verdicts", {}).get("overall") == "H06_RL_TASK_SCHEDULING_SUPPORTED"
        and status.get("h08_rl_basis_transfer_v5", {}).get("verifier") == "PASS 6/6"
        and status.get("h08_rl_basis_transfer_v5", {}).get("new_learning_attempts") == 18
        and status.get("h08_rl_basis_transfer_v5", {}).get("verdicts", {}).get("overall") == "H08_RL_BASIS_TRANSFER_NOT_SUPPORTED"
        and status.get("h15_tuned_gru_scaling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_tuned_gru_scaling_v1", {}).get("new_learning_attempts") == 72
        and status.get("h15_tuned_gru_scaling_v1", {}).get("verdicts", {}).get("quality") == "H15_TUNED_GRUSCALE_ARC_QUALITY_NOT_SUPPORTED"
        and status.get("h15_tuned_gru_scaling_v1", {}).get("verdicts", {}).get("param_mac_efficiency") == "H15_TUNED_GRUSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h11_twohop_relqa_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_twohop_relqa_v1", {}).get("new_learning_attempts") == 12
        and status.get("h11_twohop_relqa_v1", {}).get("overall_verdict") == "H11_RELQA_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("r17_function_count_scaling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("r17_function_count_scaling_v1", {}).get("new_learning_attempts") == 27
        and status.get("r17_function_count_scaling_v1", {}).get("verdict") == "R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED"
        and status.get("r17_multiarch_function_scaling_v1", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("r17_multiarch_function_scaling_v1", {}).get("new_learning_attempts") == 27
        and status.get("r17_multiarch_function_scaling_v1", {}).get("verdict") == "R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED"
        and status.get("h11_twohop_relqa_curriculum_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_twohop_relqa_curriculum_v2", {}).get("new_learning_attempts") == 12
        and status.get("h11_twohop_relqa_curriculum_v2", {}).get("overall_verdict") == "H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED"
        and status.get("h10_rl_rotation_rule_v6", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h10_rl_rotation_rule_v6", {}).get("new_learning_attempts") == 15
        and status.get("h10_rl_rotation_rule_v6", {}).get("overall_verdict") == "H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED"
        and status.get("h06_rl_movement_scheduling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_rl_movement_scheduling_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_rl_movement_scheduling_v1", {}).get("overall_verdict") == "H06_RL_MOVEMENT_COST_SCHEDULING_NOT_SUPPORTED"
        and status.get("h06_rl_rehearsal_scheduling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_rl_rehearsal_scheduling_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_rl_rehearsal_scheduling_v1", {}).get("overall_verdict") == "H06_RL_REHEARSAL_SCHEDULING_NOT_SUPPORTED"
        and status.get("h11_relqa_cot_rl_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_relqa_cot_rl_v1", {}).get("new_learning_attempts") == 12
        and status.get("h11_relqa_cot_rl_v1", {}).get("verdicts", {}).get("overall") == "H11_RELQA_COT_RL_NOT_SUPPORTED"
        and status.get("h11_relqa_cot_rl_v1", {}).get("verdicts", {}).get("SUP_COT_TEACHER") == "H11_COT_SUP_COT_TEACHER_SUPPORTED"
        and status.get("h11_relqa_mixed_cot_rl_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_relqa_mixed_cot_rl_v2", {}).get("new_learning_attempts") == 12
        and status.get("h11_relqa_mixed_cot_rl_v2", {}).get("verdicts", {}).get("overall") == "H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED"
        and status.get("h11_relqa_mixed_cot_rl_v2", {}).get("verdicts", {}).get("HYBRID_SWITCH") == "H11_MIXED_COT_HYBRID_SWITCH_SUPPORTED"
        and status.get("h10_d4_rl_rule_scheduling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_d4_rl_rule_scheduling_v1", {}).get("new_learning_attempts") == 15
        and status.get("h10_d4_rl_rule_scheduling_v1", {}).get("verdicts", {}).get("overall") == "H10_D4_RL_RULE_CONSISTENCY_SUPPORTED"
        and status.get("h10_d4_rl_rule_scheduling_v1", {}).get("verdicts", {}).get("A2C") == "H10_D4_A2C_RULE_CONSISTENCY_SUPPORTED"
        and status.get("h10_d4_rl_rule_scheduling_v1", {}).get("verdicts", {}).get("PPO") == "H10_D4_PPO_RULE_CONSISTENCY_SUPPORTED"
        and status.get("r12_cumulative_circuit_reuse_v3", {}).get("verifier") == "PASS 6/6"
        and status.get("r12_cumulative_circuit_reuse_v3", {}).get("new_learning_attempts") == 18
        and status.get("r12_cumulative_circuit_reuse_v3", {}).get("verdicts", {}).get("overall") == "R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED"
        and status.get("h15_large_multiarch_scaling_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h15_large_multiarch_scaling_v1", {}).get("new_learning_attempts") == 78
        and status.get("h15_large_multiarch_scaling_v1", {}).get("verdicts", {}).get("overall_quality") == "H15_LARGE_MULTIARCH_ARC_QUALITY_NOT_SUPPORTED"
        and status.get("h15_large_multiarch_scaling_v1", {}).get("verdicts", {}).get("overall_param_mac_efficiency") == "H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED"
        and status.get("h08_rl_basis_selection_v6", {}).get("verifier") == "PASS 6/6"
        and status.get("h08_rl_basis_selection_v6", {}).get("new_learning_attempts") == 18
        and status.get("h08_rl_basis_selection_v6", {}).get("verdicts", {}).get("overall_rl") == "H08_RL_BASIS_SELECTION_V6_NOT_SUPPORTED"
        and status.get("h11_relqa_anneal_cot_rl_v3", {}).get("verifier") == "PASS 6/6"
        and status.get("h11_relqa_anneal_cot_rl_v3", {}).get("new_learning_attempts") == 12
        and status.get("h11_relqa_anneal_cot_rl_v3", {}).get("verdicts", {}).get("overall") == "H11_RELQA_ANNEAL_COT_RL_SUPPORTED"
        and status.get("h10_d4_jepa_rl_rule_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h10_d4_jepa_rl_rule_v2", {}).get("new_learning_attempts") == 18
        and status.get("h10_d4_jepa_rl_rule_v2", {}).get("verdicts", {}).get("overall") == "H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h16_sync_coupled_v1", {}).get("new_learning_attempts") == 21
        and status.get("h16_sync_coupled_v1", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V1_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v1", {}).get("verdicts", {}).get("SYNC_WHEN_NEEDED") == "H16_SYNC_WHEN_NEEDED_SUPPORTED"
        and status.get("h16_sync_coupled_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v2", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v2", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V2_NOT_SUPPORTED"
        and status.get("h06_rl_replay_scheduling_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h06_rl_replay_scheduling_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_rl_replay_scheduling_v1", {}).get("verdicts", {}).get("overall") == "H06_RL_REPLAY_SCHEDULING_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v3", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v3", {}).get("new_learning_attempts") == 18
        and status.get("h16_sync_coupled_v3", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V3_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v4", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v4", {}).get("new_learning_attempts") == 18
        and status.get("h16_sync_coupled_v4", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V4_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v5", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v5", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v5", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V5_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v6", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h16_sync_coupled_v6", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v6", {}).get("verdicts", {}).get("SYNC_TARGET_LOCK") == "H16V6_SYNC_TARGET_LOCK_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v7", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v7", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v7", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V7_NOT_SUPPORTED"
        and status.get("h16_sync_replay_v8", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h16_sync_replay_v8", {}).get("new_learning_attempts") == 18
        and status.get("h16_sync_replay_v8", {}).get("verdicts", {}).get("overall") == "H16_SYNC_REPLAY_V8_NOT_SUPPORTED"
        and status.get("h16_sync_replay_v9", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h16_sync_replay_v9", {}).get("new_learning_attempts") == 15
        and status.get("h06_rl_plasticity_gating_v1", {}).get("verifier") == "PASS 6/6 (v4)"
        and status.get("h06_rl_plasticity_gating_v1", {}).get("new_learning_attempts") == 21
        and status.get("h06_rl_plasticity_gating_v1", {}).get("verdicts", {}).get("overall") == "H06_RL_PLASTICITY_GATING_NOT_SUPPORTED"
        and status.get("h06_joint_upper_bound_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_joint_upper_bound_v1", {}).get("new_learning_attempts") == 15
        and status.get("h06_joint_upper_bound_v1", {}).get("verdicts", {}).get("overall") == "H06_JOINT_UPPER_BOUND_V1_NOT_SUPPORTED"
        and status.get("h06_gradient_balancing_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_gradient_balancing_v1", {}).get("new_learning_attempts") == 15
        and status.get("h06_gradient_balancing_v1", {}).get("verdicts", {}).get("overall") == "H06_GRADIENT_BALANCING_V1_NOT_SUPPORTED"
        and status.get("h06_replay_ratio_v1", {}).get("verifier") == "PASS 6/6 (v4)"
        and status.get("h06_replay_ratio_v1", {}).get("new_learning_attempts") == 15
        and status.get("h06_replay_ratio_v1", {}).get("verdicts", {}).get("overall") == "H06_REPLAY_RATIO_V1_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v10", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v10", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v10", {}).get("verdicts", {}).get("overall") == "H16_SYNC_COUPLING_V10_NOT_SUPPORTED"
        and status.get("h06_joint_long_budget_v1", {}).get("verifier") == "PASS 6/6 (v4)"
        and status.get("h06_joint_long_budget_v1", {}).get("new_learning_attempts") == 12
        and status.get("h06_joint_long_budget_v1", {}).get("verdicts", {}).get("overall") == "H06_JOINT_LONG_BUDGET_V1_SUPPORTED"
        and status.get("h06_joint_budget_robustness_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_joint_budget_robustness_v1", {}).get("new_learning_attempts") == 12
        and status.get("h06_joint_budget_robustness_v1", {}).get("verdicts", {}).get("overall") == "H06_JOINT_BUDGET_ROBUSTNESS_V1_SUPPORTED"
        and status.get("h06_gate_margin_seed_factors_v1", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h06_gate_margin_seed_factors_v1", {}).get("new_learning_attempts") == 10
        and status.get("h06_gate_margin_seed_factors_v1", {}).get("verdicts", {}).get("overall") == "H06_EPS02_ROBUSTNESS_V1_SUPPORTED"
        and status.get("h06_trajectory_predictors_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h06_trajectory_predictors_v1", {}).get("new_learning_attempts") == 10
        and status.get("h06_trajectory_predictors_v1", {}).get("verdicts", {}).get("overall") == "H06_TRAJECTORY_PREDICTOR_NOT_FOUND_EXPLORATORY"
        and status.get("h06_finer_diagnostics_v1", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h06_finer_diagnostics_v1", {}).get("new_learning_attempts") == 10
        and status.get("h06_finer_diagnostics_v1", {}).get("verdicts", {}).get("overall") == "H06_FINE_DIAGNOSTIC_PREDICTOR_NOT_FOUND_EXPLORATORY"
        and status.get("h16_sync_coupled_v18", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h16_sync_coupled_v18", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v18", {}).get("verdicts", {}).get("overall") == "H16_INJECTION_SHAPE_V1_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v19", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h16_sync_coupled_v19", {}).get("new_learning_attempts") == 18
        and status.get("h16_sync_coupled_v19", {}).get("verdicts", {}).get("overall") == "H16_RANK_SWEEP_V1_NOT_SUPPORTED"
        and status.get("h06_seed_variance_v2", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h06_seed_variance_v2", {}).get("new_learning_attempts") == 20
        and status.get("h06_seed_variance_v2", {}).get("verdicts", {}).get("overall") == "H06_MULTIVARIATE_3FEAT_NOT_SUPPORTED_EXPLORATORY"
        and status.get("h16_sync_coupled_v20", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h16_sync_coupled_v20", {}).get("new_learning_attempts") == 21
        and status.get("h16_sync_coupled_v20", {}).get("verdicts", {}).get("overall") == "H16_FIXED_PROJECTION_V1_SUPPORTED"
        and status.get("h16_sync_coupled_v21", {}).get("verifier") == "PASS 6/6"
        and status.get("h16_sync_coupled_v21", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v21", {}).get("verdicts", {}).get("overall") == "H16_INJECTION_LOCATION_V1_SUPPORTED"
        and status.get("h16_sync_coupled_v22", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h16_sync_coupled_v22", {}).get("new_learning_attempts") == 18
        and status.get("h16_sync_coupled_v22", {}).get("verdicts", {}).get("overall") == "H16_READOUT_INJECTION_V1_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v23", {}).get("verifier") == "PASS 6/6 (v2)"
        and status.get("h16_sync_coupled_v23", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v23", {}).get("verdicts", {}).get("overall") == "H16_READOUT_INJECTION_V1_NOT_SUPPORTED"
        and status.get("h16_sync_coupled_v24", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h16_sync_coupled_v24", {}).get("new_learning_attempts") == 15
        and status.get("h16_sync_coupled_v24", {}).get("verdicts", {}).get("overall") == "H16_STATE_INJECTION_V1_NOT_SUPPORTED"
        and status.get("h06_replay_capacity_v1", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h06_replay_capacity_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_replay_capacity_v1", {}).get("verdicts", {}).get("overall") == "H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED"
        and status.get("h06_gate_triggered_replay_v1", {}).get("verifier") == "PASS 6/6 (v5)"
        and status.get("h06_gate_triggered_replay_v1", {}).get("new_learning_attempts") == 15
        and status.get("h06_gate_triggered_replay_v1", {}).get("verdicts", {}).get("overall") == "H06_GATE_TRIGGERED_REPLAY_V1_SUPPORTED"
        and status.get("h06_gate_triggered_replay_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_gate_triggered_replay_v2", {}).get("new_learning_attempts") == 12
        and status.get("h06_gate_triggered_replay_v2", {}).get("verdicts", {}).get("overall") == "H06_GATE_TRIGGERED_REPLAY_V2_NOT_SUPPORTED"
        and status.get("h06_noise_replication_v1", {}).get("verifier") == "PASS 6/6 (v4)"
        and status.get("h06_noise_replication_v1", {}).get("new_learning_attempts") == 16
        and status.get("h06_noise_replication_v1", {}).get("verdicts", {}).get("overall") == "H06_NOISE_NOT_EXPLAINED_EXPLORATORY"
        and status.get("h06_protect_acquire_replay_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_protect_acquire_replay_v1", {}).get("new_learning_attempts") == 12
        and status.get("h06_protect_acquire_replay_v1", {}).get("verdicts", {}).get("overall", "").endswith("_NOT_SUPPORTED")
        and status.get("h06_protect_acquire_replay_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_protect_acquire_replay_v2", {}).get("new_learning_attempts") == 12
        and status.get("h06_protect_acquire_replay_v2", {}).get("verdicts", {}).get("overall") == "H06_PROTECT_ACQUIRE_REPLAY_V2_NOT_SUPPORTED"
        and status.get("h06_pa_pertask_v3", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_pa_pertask_v3", {}).get("new_learning_attempts") == 12
        and status.get("h06_pa_pertask_v3", {}).get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V3_NOT_SUPPORTED"
        and status.get("h06_pa_pertask_v4", {}).get("verifier") == "PASS 6/6 (v4)"
        and status.get("h06_pa_pertask_v4", {}).get("new_learning_attempts") == 30
        and status.get("h06_pa_pertask_v4", {}).get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V4_NOT_SUPPORTED"
        and status.get("h06_pa_pertask_v5", {}).get("verifier") == "PASS 6/6 (v6)"
        and status.get("h06_pa_pertask_v5", {}).get("new_learning_attempts") == 24
        and status.get("h06_pa_pertask_v5", {}).get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V5_SUPPORTED"
        and status.get("h06_pa_pertask_v6", {}).get("verifier") == "PASS 6/6 (v3)"
        and status.get("h06_pa_pertask_v6", {}).get("new_learning_attempts") == 36
        and status.get("h06_pa_pertask_v6", {}).get("verdicts", {}).get("overall") == "H06_PA_PERTASK_V6_SUPPORTED"
        and status.get("h06_width_capacity_v7", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_width_capacity_v7", {}).get("new_learning_attempts") == 18
        and status.get("h06_width_capacity_v7", {}).get("verdicts", {}).get("overall_width") == "H06_WIDTH_EFFECT_V1_NOT_SUPPORTED"
        and status.get("h06_pa_fourtask_v2", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_pa_fourtask_v2", {}).get("new_learning_attempts") == 18
        and status.get("h06_pa_fourtask_v2", {}).get("verdicts", {}).get("overall") == "H06_PA_FOURTASK_V1_NOT_SUPPORTED"
        and status.get("h06_fivetask_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_fivetask_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_fivetask_v1", {}).get("verdicts", {}).get("overall") == "H06_FIVETASK_V1_SUPPORTED"
        and status.get("h06_sixtask_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_sixtask_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_sixtask_v1", {}).get("verdicts", {}).get("overall") == "H06_SIXTASK_V1_SUPPORTED"
        and status.get("h06_perstep_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_perstep_v1", {}).get("new_learning_attempts") == 10
        and status.get("h06_perstep_v1", {}).get("verdicts", {}).get("overall") == "H06_PERSTEP_PREDICTOR_NOT_FOUND_EXPLORATORY"
        and status.get("h06_order_replication_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_order_replication_v1", {}).get("new_learning_attempts") == 8
        and status.get("h06_order_replication_v1", {}).get("verdicts", {}).get("overall") == "H06_ORDER_NOT_DRIVEN_EXPLORATORY"
        and status.get("h06_order_init_factorial_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_order_init_factorial_v1", {}).get("new_learning_attempts") == 12
        and status.get("h06_order_init_factorial_v1", {}).get("verdicts", {}).get("overall") == "H06_INIT_DRIVEN_EXPLORATORY"
        and status.get("h06_init_structure_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_init_structure_v1", {}).get("new_learning_attempts") == 12
        and status.get("h06_init_structure_v1", {}).get("verdicts", {}).get("overall") == "H06_VARIANCE_UNEXPLAINED_EXPLORATORY"
        and status.get("h16_sync_replay_v9", {}).get("verdicts", {}).get("overall") == "H16_SYNC_REPLAY_V9_NOT_SUPPORTED"
        and status.get("h06_width_lr_replay_v1", {}).get("verifier") == "PASS 7/7 (artifact/analysis; GPU bitwise replay infeasible)"
        and status.get("h06_width_lr_replay_v1", {}).get("new_learning_attempts") == 18
        and status.get("h06_width_lr_replay_v1", {}).get("verdicts", {}).get("overall") == "H06_WIDTH_LR_REPLAY_V1_SUPPORTED"
        and status.get("h06_rl_credit_v1", {}).get("verifier") == "PASS 6/6"
        and status.get("h06_rl_credit_v1", {}).get("new_learning_attempts") == 30
        and status.get("h06_rl_credit_v1", {}).get("verdicts", {}).get("overall") in ("H06_RL_CREDIT_V1_SUPPORTED", "H06_RL_CREDIT_V1_NOT_SUPPORTED")
        and status.get("r11_source_check", {}).get("metadata_and_assumptions_checked") is True
        and status.get("hypothesis_ledger", {}).get("source_documents_reshared") is True,
        "v1 FAIL / diagnostic verdict / kernel PASS / Phase 2 PASS / H01 PASS / H13 PASS / H12 PASS / H05 PASS / H03 PASS / H04/H06 PASS / R11 source / ledger provenance fields present")

    # 7. All repository JSON files parse.
    json_files = sorted((ROOT).rglob("*.json"))
    json_bad = []
    for p in json_files:
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            json_bad.append([str(p.relative_to(REPO)), str(exc)])
    add("all_repository_json_parse", len(json_bad) == 0, f"files={len(json_files)} bad={json_bad[:5]}")

    # 8. Markdown relative links in authored/edited documents.
    for rel in [
        "research/adaptive_self_organization/experiments/h01_one_step_square_v1/README.md",
        "research/adaptive_self_organization/reports/H01_ONE_STEP_SQUARE_V1.md",
        "research/adaptive_self_organization/experiments/h13_memory_accounting_v1/README.md",
        "research/adaptive_self_organization/reports/H13_MEMORY_ACCOUNTING_V1.md",
        "research/adaptive_self_organization/experiments/h12_inference_cost_v1/README.md",
        "research/adaptive_self_organization/reports/H12_INFERENCE_COST_V1.md",
        "research/adaptive_self_organization/experiments/h05_circuit_specialization_v1/README.md",
        "research/adaptive_self_organization/reports/H05_CIRCUIT_SPECIALIZATION_V1.md",
        "research/adaptive_self_organization/experiments/h03_intermittent_plasticity_v1/README.md",
        "research/adaptive_self_organization/reports/H03_INTERMITTENT_PLASTICITY_V1.md",
        "research/adaptive_self_organization/experiments/h04_h06_aggregation_cost_v1/README.md",
        "research/adaptive_self_organization/reports/H04_H06_AGGREGATION_COST_V1.md",
        "research/adaptive_self_organization/experiments/h14_path_optimization_v1/README.md",
        "research/adaptive_self_organization/experiments/h14_circuit_interventions_v2/README.md",
        "research/adaptive_self_organization/reports/H14_CIRCUIT_INTERVENTIONS_V2.md",
        "research/adaptive_self_organization/experiments/h10_arc_jepa_v2/README.md",
        "research/adaptive_self_organization/reports/H10_ARC_JEPA_V2.md",
        "research/adaptive_self_organization/experiments/h11_markov_v1/README.md",
        "research/adaptive_self_organization/reports/H11_MARKOV_V1.md",
        "research/adaptive_self_organization/experiments/h15_multiscale_v1/README.md",
        "research/adaptive_self_organization/reports/H15_MULTISCALE_V1.md",
        "research/adaptive_self_organization/experiments/h11_kv_comparison_v1/README.md",
        "research/adaptive_self_organization/reports/H11_KV_COMPARISON_V1.md",
        "research/adaptive_self_organization/experiments/h06_sharing_intervention_v1/README.md",
        "research/adaptive_self_organization/reports/H06_SHARING_INTERVENTION_V1.md",
        "research/adaptive_self_organization/experiments/r12_circuit_reuse_v1/README.md",
        "research/adaptive_self_organization/reports/R12_CIRCUIT_REUSE_V1.md",
        "research/adaptive_self_organization/experiments/h11_assoc_kv_v1/README.md",
        "research/adaptive_self_organization/reports/H11_ASSOC_KV_V1.md",
        "research/adaptive_self_organization/experiments/h15_tuned_multiarch_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_MULTIARCH_V1.md",
        "research/adaptive_self_organization/experiments/r11_rule_agreement_v1/README.md",
        "research/adaptive_self_organization/reports/R11_RULE_AGREEMENT_V1.md",
        "research/adaptive_self_organization/experiments/h15_tuned_transformer_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_TRANSFORMER_V1.md",
        "research/adaptive_self_organization/experiments/h11_agreement_v1/README.md",
        "research/adaptive_self_organization/reports/H11_AGREEMENT_V1.md",
        "research/adaptive_self_organization/experiments/h15_tuned_ssm_rwkv_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_SSM_RWKV_V1.md",
        "research/adaptive_self_organization/experiments/h08_autonomous_basis_v3/README.md",
        "research/adaptive_self_organization/reports/H08_AUTONOMOUS_BASIS_V3.md",
        "research/adaptive_self_organization/experiments/h06_multitask_sharing_v1/README.md",
        "research/adaptive_self_organization/reports/H06_MULTITASK_SHARING_V1.md",
        "research/adaptive_self_organization/experiments/h10_rule_consistency_v3/README.md",
        "research/adaptive_self_organization/reports/H10_RULE_CONSISTENCY_V3.md",
        "research/adaptive_self_organization/experiments/h11_grammar_v1/README.md",
        "research/adaptive_self_organization/reports/H11_GRAMMAR_V1.md",
        "research/adaptive_self_organization/experiments/h15_tuned_lstm_scaling_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_LSTM_SCALING_V1.md",
        "research/adaptive_self_organization/experiments/h11_story_qa_v1/README.md",
        "research/adaptive_self_organization/reports/H11_STORY_QA_V1.md",
        "research/adaptive_self_organization/experiments/h11_story_qa_v2/README.md",
        "research/adaptive_self_organization/reports/H11_STORY_QA_V2.md",
        "research/adaptive_self_organization/experiments/h10_rotation_rule_v4/README.md",
        "research/adaptive_self_organization/reports/H10_ROTATION_RULE_V4.md",
        "research/adaptive_self_organization/experiments/h06_partial_sharing_v2/README.md",
        "research/adaptive_self_organization/reports/H06_PARTIAL_SHARING_V2.md",
        "research/adaptive_self_organization/experiments/r12_circuit_reuse_v2/README.md",
        "research/adaptive_self_organization/reports/R12_CIRCUIT_REUSE_V2.md",
        "research/adaptive_self_organization/experiments/h15_tuned_transformer_scaling_v2/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_TRANSFORMER_SCALING_V2.md",
        "research/adaptive_self_organization/experiments/h08_autonomous_basis_v4/README.md",
        "research/adaptive_self_organization/reports/H08_AUTONOMOUS_BASIS_V4.md",
        "research/adaptive_self_organization/experiments/h10_reflection_rule_v5/README.md",
        "research/adaptive_self_organization/reports/H10_REFLECTION_RULE_V5.md",
        "research/adaptive_self_organization/experiments/rl_reward_provision_v1/README.md",
        "research/adaptive_self_organization/reports/RL_REWARD_PROVISION_V1.md",
        "research/adaptive_self_organization/experiments/h11_story_rl_v1/README.md",
        "research/adaptive_self_organization/reports/H11_STORY_RL_V1.md",
        "research/adaptive_self_organization/experiments/rl_reward_provision_v2/README.md",
        "research/adaptive_self_organization/reports/RL_REWARD_PROVISION_V2.md",
        "research/adaptive_self_organization/experiments/h06_rl_task_scheduling_v1/README.md",
        "research/adaptive_self_organization/reports/H06_RL_TASK_SCHEDULING_V1.md",
        "research/adaptive_self_organization/experiments/h08_rl_basis_transfer_v5/README.md",
        "research/adaptive_self_organization/reports/H08_RL_BASIS_TRANSFER_V5.md",
        "research/adaptive_self_organization/experiments/h15_tuned_gru_scaling_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_GRU_SCALING_V1.md",
        "research/adaptive_self_organization/experiments/h11_twohop_relqa_v1/README.md",
        "research/adaptive_self_organization/reports/H11_TWO_HOP_RELQA_V1.md",
        "research/adaptive_self_organization/experiments/r17_function_count_scaling_v1/README.md",
        "research/adaptive_self_organization/reports/R17_FUNCTION_COUNT_SCALING_V1.md",
        "research/adaptive_self_organization/experiments/r17_multiarch_function_scaling_v1/README.md",
        "research/adaptive_self_organization/reports/R17_MULTIARCH_FUNCTION_SCALING_V1.md",
        "research/adaptive_self_organization/experiments/h11_twohop_relqa_curriculum_v2/README.md",
        "research/adaptive_self_organization/reports/H11_TWO_HOP_RELQA_CURRICULUM_V2.md",
        "research/adaptive_self_organization/experiments/h10_rl_rotation_rule_v6/README.md",
        "research/adaptive_self_organization/reports/H10_RL_ROTATION_RULE_V6.md",
        "research/adaptive_self_organization/experiments/h06_rl_movement_scheduling_v1/README.md",
        "research/adaptive_self_organization/reports/H06_RL_MOVEMENT_SCHEDULING_V1.md",
        "research/adaptive_self_organization/experiments/h06_rl_rehearsal_scheduling_v1/README.md",
        "research/adaptive_self_organization/reports/H06_RL_REHEARSAL_SCHEDULING_V1.md",
        "research/adaptive_self_organization/experiments/h11_relqa_cot_rl_v1/README.md",
        "research/adaptive_self_organization/reports/H11_RELQA_COT_RL_V1.md",
        "research/adaptive_self_organization/experiments/h11_relqa_mixed_cot_rl_v2/README.md",
        "research/adaptive_self_organization/reports/H11_RELQA_MIXED_COT_RL_V2.md",
        "research/adaptive_self_organization/experiments/h10_d4_rl_rule_scheduling_v1/README.md",
        "research/adaptive_self_organization/reports/H10_D4_RL_RULE_SCHEDULING_V1.md",
        "research/adaptive_self_organization/experiments/r12_cumulative_circuit_reuse_v3/README.md",
        "research/adaptive_self_organization/reports/R12_CUMULATIVE_CIRCUIT_REUSE_V3.md",
        "research/adaptive_self_organization/experiments/h15_large_multiarch_scaling_v1/README.md",
        "research/adaptive_self_organization/reports/H15_LARGE_MULTIARCH_SCALING_V1.md",
        "research/adaptive_self_organization/experiments/h08_rl_basis_selection_v6/README.md",
        "research/adaptive_self_organization/reports/H08_RL_BASIS_SELECTION_V6.md",
        "research/adaptive_self_organization/experiments/h11_relqa_anneal_cot_rl_v3/README.md",
        "research/adaptive_self_organization/reports/H11_RELQA_ANNEAL_COT_RL_V3.md",
        "research/adaptive_self_organization/experiments/h10_d4_jepa_rl_rule_v2/README.md",
        "research/adaptive_self_organization/reports/H10_D4_JEPA_RL_RULE_V2.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v1/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V1.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v2/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V2.md",
        "research/adaptive_self_organization/experiments/h06_rl_replay_scheduling_v1/README.md",
        "research/adaptive_self_organization/reports/H06_RL_REPLAY_SCHEDULING_V1.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v3/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V3.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v4/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V4.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v5/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V5.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v6/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V6.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v7/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V7.md",
        "research/adaptive_self_organization/experiments/h16_sync_replay_v8/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_REPLAY_V8.md",
        "research/adaptive_self_organization/experiments/h16_sync_replay_v9/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_REPLAY_V9.md",
        "research/adaptive_self_organization/experiments/h06_rl_plasticity_gating_v1/README.md",
        "research/adaptive_self_organization/reports/H06_RL_PLASTICITY_GATING_V1.md",
        "research/adaptive_self_organization/experiments/h06_joint_upper_bound_v1/README.md",
        "research/adaptive_self_organization/reports/H06_JOINT_UPPER_BOUND_V1.md",
        "research/adaptive_self_organization/experiments/h06_gradient_balancing_v1/README.md",
        "research/adaptive_self_organization/reports/H06_GRADIENT_BALANCING_V1.md",
        "research/adaptive_self_organization/experiments/h06_replay_ratio_v1/README.md",
        "research/adaptive_self_organization/reports/H06_REPLAY_RATIO_V1.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v10/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V10.md",
        "research/adaptive_self_organization/experiments/h06_joint_long_budget_v1/README.md",
        "research/adaptive_self_organization/reports/H06_JOINT_LONG_BUDGET_V1.md",
        "research/adaptive_self_organization/experiments/h06_joint_budget_robustness_v1/README.md",
        "research/adaptive_self_organization/reports/H06_JOINT_BUDGET_ROBUSTNESS_V1.md",
        "research/adaptive_self_organization/experiments/h06_gate_margin_seed_factors_v1/README.md",
        "research/adaptive_self_organization/reports/H06_GATE_MARGIN_SEED_FACTORS_V1.md",
        "research/adaptive_self_organization/experiments/h06_trajectory_predictors_v1/README.md",
        "research/adaptive_self_organization/reports/H06_TRAJECTORY_PREDICTORS_V1.md",
        "research/adaptive_self_organization/experiments/h06_finer_diagnostics_v1/README.md",
        "research/adaptive_self_organization/reports/H06_FINER_DIAGNOSTICS_V1.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v18/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V18.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v19/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V19.md",
        "research/adaptive_self_organization/experiments/h06_seed_variance_v2/README.md",
        "research/adaptive_self_organization/reports/H06_SEED_VARIANCE_V2.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v20/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V20.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v21/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V21.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v22/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V22.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v23/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V23.md",
        "research/adaptive_self_organization/experiments/h16_sync_coupled_v24/README.md",
        "research/adaptive_self_organization/reports/H16_SYNC_COUPLED_V24.md",
        "research/adaptive_self_organization/experiments/h06_replay_capacity_v1/README.md",
        "research/adaptive_self_organization/reports/H06_REPLAY_CAPACITY_V1.md",
        "research/adaptive_self_organization/experiments/h06_gate_triggered_replay_v1/README.md",
        "research/adaptive_self_organization/reports/H06_GATE_TRIGGERED_REPLAY_V1.md",
        "research/adaptive_self_organization/experiments/h06_gate_triggered_replay_v2/README.md",
        "research/adaptive_self_organization/reports/H06_GATE_TRIGGERED_REPLAY_V2.md",
        "research/adaptive_self_organization/experiments/h06_noise_replication_v1/README.md",
        "research/adaptive_self_organization/reports/H06_NOISE_REPLICATION_V1.md",
        "research/adaptive_self_organization/experiments/h06_protect_acquire_replay_v1/README.md",
        "research/adaptive_self_organization/reports/H06_PROTECT_ACQUIRE_REPLAY_V1.md",
        "research/adaptive_self_organization/experiments/h06_protect_acquire_replay_v2/README.md",
        "research/adaptive_self_organization/reports/H06_PROTECT_ACQUIRE_REPLAY_V2.md",
        "research/adaptive_self_organization/experiments/h06_pa_pertask_v3/README.md",
        "research/adaptive_self_organization/reports/H06_PA_PERTASK_V3.md",
        "research/adaptive_self_organization/experiments/h06_pa_pertask_v4/README.md",
        "research/adaptive_self_organization/reports/H06_PA_PERTASK_V4.md",
        "research/adaptive_self_organization/experiments/h06_pa_pertask_v5/README.md",
        "research/adaptive_self_organization/reports/H06_PA_PERTASK_V5.md",
        "research/adaptive_self_organization/experiments/h06_pa_pertask_v6/README.md",
        "research/adaptive_self_organization/reports/H06_PA_PERTASK_V6.md",
        "research/adaptive_self_organization/experiments/h06_width_capacity_v7/README.md",
        "research/adaptive_self_organization/reports/H06_WIDTH_CAPACITY_V7.md",
        "research/adaptive_self_organization/experiments/h06_pa_fourtask_v2/README.md",
        "research/adaptive_self_organization/reports/H06_PA_FOURTASK_V2.md",
        "research/adaptive_self_organization/experiments/h06_fivetask_v1/README.md",
        "research/adaptive_self_organization/reports/H06_FIVETASK_V1.md",
        "research/adaptive_self_organization/experiments/h06_sixtask_v1/README.md",
        "research/adaptive_self_organization/reports/H06_SIXTASK_V1.md",
        "research/adaptive_self_organization/experiments/h06_perstep_v1/README.md",
        "research/adaptive_self_organization/reports/H06_PERSTEP_V1.md",
        "research/adaptive_self_organization/experiments/h06_order_replication_v1/README.md",
        "research/adaptive_self_organization/reports/H06_ORDER_REPLICATION_V1.md",
        "research/adaptive_self_organization/experiments/h06_order_init_factorial_v1/README.md",
        "research/adaptive_self_organization/reports/H06_ORDER_INIT_FACTORIAL_V1.md",
        "research/adaptive_self_organization/experiments/h06_init_structure_v1/README.md",
        "research/adaptive_self_organization/reports/H06_INIT_STRUCTURE_V1.md",
        "research/adaptive_self_organization/reports/H14_PATH_OPTIMIZATION_V1.md",
        "research/adaptive_self_organization/experiments/h08_h09_basis_composite_v1/README.md",
        "research/adaptive_self_organization/reports/H08_H09_BASIS_COMPOSITE_V1.md",
        "research/adaptive_self_organization/experiments/h15_looped_tf_pilot_v1/README.md",
        "research/adaptive_self_organization/reports/H15_LOOPED_TF_PILOT_V1.md",
        "research/adaptive_self_organization/experiments/h15_scaling_pilot_v1/README.md",
        "research/adaptive_self_organization/reports/H15_SCALING_PILOT_V1.md",
        "research/adaptive_self_organization/experiments/h11_token_io_parity_v1/README.md",
        "research/adaptive_self_organization/reports/H11_TOKEN_IO_PARITY_V1.md",
        "research/adaptive_self_organization/experiments/h15_tuned_tf_pilot_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TUNED_TF_PILOT_V1.md",
        "research/adaptive_self_organization/experiments/h11_last_token_v1/README.md",
        "research/adaptive_self_organization/reports/H11_LAST_TOKEN_V1.md",
        "research/adaptive_self_organization/experiments/h10_jepa_structure_v1/README.md",
        "research/adaptive_self_organization/reports/H10_JEPA_STRUCTURE_V1.md",
        "research/adaptive_self_organization/experiments/h10_arc_jepa_v1/README.md",
        "research/adaptive_self_organization/reports/H10_ARC_JEPA_V1.md",
        "research/adaptive_self_organization/experiments/h11_vocab_v1/README.md",
        "research/adaptive_self_organization/reports/H11_VOCAB_V1.md",
        "research/adaptive_self_organization/experiments/h11_first_token_v1/README.md",
        "research/adaptive_self_organization/reports/H11_FIRST_TOKEN_V1.md",
        "research/adaptive_self_organization/experiments/h15_multiarch_v1/README.md",
        "research/adaptive_self_organization/reports/H15_MULTIARCH_V1.md",
        "research/adaptive_self_organization/experiments/h15_gru_v1/README.md",
        "research/adaptive_self_organization/reports/H15_GRU_V1.md",
        "research/adaptive_self_organization/experiments/h15_transformer_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TRANSFORMER_V1.md",
        "research/adaptive_self_organization/experiments/h15_transformer_tuned_v1/README.md",
        "research/adaptive_self_organization/reports/H15_TRANSFORMER_TUNED_V1.md",
        "research/adaptive_self_organization/experiments/h15_lstm_v1/README.md",
        "research/adaptive_self_organization/reports/H15_LSTM_V1.md",
        "research/adaptive_self_organization/experiments/h11_language_v1/README.md",
        "research/adaptive_self_organization/reports/H11_LANGUAGE_V1.md",
        "research/adaptive_self_organization/experiments/h03_anomaly_plasticity_v1/README.md",
        "research/adaptive_self_organization/reports/H03_ANOMALY_PLASTICITY_V1.md",
        "research/adaptive_self_organization/experiments/h08_autonomous_basis_v2/README.md",
        "research/adaptive_self_organization/reports/H08_AUTONOMOUS_BASIS_V2.md",
        "research/adaptive_self_organization/experiments/h15_extra_arch_v1/README.md",
        "research/adaptive_self_organization/reports/H15_EXTRA_ARCH_V1.md",
        "research/adaptive_self_organization/reports/R11_SOURCE_CHECK_2026_12_16.md",
        "research/adaptive_self_organization/HYPOTHESIS_LEDGER.md",
        "research/adaptive_self_organization/experiments/phase_02_fusion_v1/README.md",
        "research/adaptive_self_organization/reports/PHASE2_FUSION_V1_RESULTS.md",
        "research/README.md",
    ]:
        check_markdown_links(rel)

    passed = sum(1 for c in checks if c["pass"])
    total = len(checks)
    report = {
        "study": "ARC-AOS",
        "version": "all_work_verification_2026_12_16",
        "kind": "zero_new_learning_repository_and_archive_verification",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pass": passed == total,
        "checks_passed": passed,
        "checks_total": total,
        "archives": {"phase1": p1_arch, "kernel_v1": k_arch, "phase2_fusion_v1": p2_arch,
                     "h03_plasticity_v1": h03_arch, "h04_h06_v1": h04_arch,
                     "h08_h09_v1": h08_arch, "h15_looped_tf_v1": h15_arch,
                     "h15_scaling_v1": h15s_arch, "h11_token_io_v1": h11_arch,
                     "h15_tuned_tf_v1": h15t_arch, "h11_last_token_v1": h11l_arch, "h10_jepa_v1": h10_arch, "h10_arc_jepa_v1": h10a_arch, "h11_vocab_v1": h11v_arch, "h11_first_token_v1": h11f_arch, "h15_multiarch_v1": h15ma_arch, "h15_gru_v1": h15g_arch, "h15_transformer_v1": h15xf_arch, "h15_transformer_tuned_v1": h15tt_arch, "h15_lstm_v1": h15l_arch, "h11_language_v1": h11lang_arch, "h03_anomaly_plasticity_v1": h03a_arch, "h08_autonomous_basis_v2": h08b_arch, "h15_extra_arch_v1": h15x_arch, "h10_arc_jepa_v2": h10v2_arch, "h11_markov_v1": h11m_arch, "h15_multiscale_v1": h15ms_arch, "h11_kv_comparison_v1": h11kv_arch, "h06_sharing_intervention_v1": h06s_arch, "h11_assoc_kv_v1": h11a_arch, "h15_tuned_multiarch_v1": h15tm_arch, "h15_tuned_transformer_v1": h15ttf_arch, "h11_agreement_v1": h11ag_arch, "h15_tuned_ssm_rwkv_v1": h15tsr_arch, "h08_autonomous_basis_v3": h08c_arch, "h06_multitask_sharing_v1": h06ms_arch, "h10_rule_consistency_v3": h10r3_arch, "h11_grammar_v1": h11gr_arch, "h15_tuned_lstm_scaling_v1": h15lsc_arch, "h11_story_qa_v1": h11st_arch, "h11_story_qa_v2": h11sq2_arch, "h10_rotation_rule_v4": h10rot_arch, "h06_partial_sharing_v2": h06ps_arch, "h15_tuned_transformer_scaling_v2": h15tfs_arch, "h08_autonomous_basis_v4": h08d_arch, "h10_reflection_rule_v5": h10ref_arch, "rl_reward_provision_v1": rlrp_arch, "h11_story_rl_v1": h11srl_arch, "rl_reward_provision_v2": rlrp2_arch, "h06_rl_task_scheduling_v1": h06rl_arch, "h08_rl_basis_transfer_v5": h08rl_arch, "h15_tuned_gru_scaling_v1": h15gsc_arch, "h11_twohop_relqa_v1": h11rel_arch, "r17_function_count_scaling_v1": h17f_arch, "r17_multiarch_function_scaling_v1": h17m_arch, "h11_twohop_relqa_curriculum_v2": h11rc_arch, "h10_rl_rotation_rule_v6": h10rl_arch, "h06_rl_movement_scheduling_v1": h06rlm_arch, "h06_rl_rehearsal_scheduling_v1": h06rr_arch, "h11_relqa_cot_rl_v1": h11cot_arch, "h11_relqa_mixed_cot_rl_v2": h11mct_arch, "h10_d4_rl_rule_scheduling_v1": h10d4_arch, "r12_cumulative_circuit_reuse_v3": r12v3_arch, "h15_large_multiarch_scaling_v1": h15lm_arch, "h08_rl_basis_selection_v6": h08bs_arch, "h11_relqa_anneal_cot_rl_v3": h11act_arch, "h10_d4_jepa_rl_rule_v2": h10d4j_arch, "h16_sync_coupled_v1": h16sc_arch, "h16_sync_coupled_v2": h16v2_arch, "h06_rl_replay_scheduling_v1": h06rpl_arch, "h16_sync_coupled_v3": h16v3_arch, "h16_sync_coupled_v4": h16v4_arch, "h16_sync_coupled_v5": h16v5_arch, "h16_sync_coupled_v6": h16v6_arch, "h16_sync_coupled_v7": h16v7_arch, "h16_sync_replay_v8": h16v8_arch, "h16_sync_replay_v9": h16v9_arch, "h06_rl_plasticity_gating_v1": h06pg_arch, "h06_joint_upper_bound_v1": h06ju_arch, "h06_gradient_balancing_v1": h06gb_arch, "h06_replay_ratio_v1": h06rt_arch, "h16_sync_coupled_v10": h16v10_arch, "h06_joint_long_budget_v1": h06jl_arch, "h06_joint_budget_robustness_v1": h06rb_arch, "h06_gate_margin_seed_factors_v1": h06gm_arch, "h06_trajectory_predictors_v1": h06tp_arch, "h06_finer_diagnostics_v1": h06fd_arch, "h16_sync_coupled_v18": h16v18_arch, "h16_sync_coupled_v19": h16v19_arch, "h06_seed_variance_v2": h06sv_arch, "h16_sync_coupled_v20": h16v20_arch, "h16_sync_coupled_v21": h16v21_arch, "h16_sync_coupled_v22": h16v22_arch, "h16_sync_coupled_v23": h16v23_arch, "h16_sync_coupled_v24": h16v24_arch, "h06_replay_capacity_v1": h06rp_arch, "h06_gate_triggered_replay_v1": h06rg_arch, "h06_gate_triggered_replay_v2": h06g3_arch, "h06_noise_replication_v1": h06nr_arch, "h06_protect_acquire_replay_v1": h06pr_arch, "h06_protect_acquire_replay_v2": h06g5_arch, "h06_pa_pertask_v3": h06g6_arch, "h06_pa_pertask_v4": h06g7_arch, "h06_pa_pertask_v5": h06g8_arch, "h06_pa_pertask_v6": h06g9_arch, "h06_width_capacity_v7": h06g10_arch, "h06_pa_fourtask_v2": h06g12_arch, "h06_fivetask_v1": h06g13_arch, "h06_sixtask_v1": h06g14_arch, "h06_perstep_v1": h06xs_arch, "h06_order_replication_v1": h06o_arch, "h06_order_init_factorial_v1": h06of_arch, "h06_init_structure_v1": h06is_arch},
        "ledger": {"phase1_records": p1_records, "kernel_records": k_records,
                   "phase2_records": p2_records, "h03_records": h03_records,
                   "h04_records": h04_records, "h08_records": h08_records,
                   "h15_records": h15_records, "h15_scaling_records": h15s_records,
                   "h11_records": h11_records, "h15_tuned_records": h15t_records, "h11_last_records": h11l_records, "h10_records": h10_records, "h10_arc_records": h10a_records, "h11_vocab_records": h11v_records, "h11_first_records": h11f_records, "h15_multiarch_records": h15ma_records, "h15_gru_records": h15g_records, "h15_transformer_records": h15tf_records, "h15_transformer_tuned_records": h15tt_records, "h15_lstm_records": h15l_records, "h11_language_records": h11lang_records, "h03_anomaly_records": h03a_records, "h08_autonomous_basis_records": h08b_records, "h15_extra_arch_records": h15x_records, "h10_arc_jepa_v2_records": h10v2_records, "h11_markov_records": h11m_records, "h15_multiscale_records": h15ms_records, "h11_kv_comparison_records": h11kv_records, "h06_sharing_intervention_records": h06s_records, "h11_assoc_kv_records": h11a_records, "h15_tuned_multiarch_records": h15tm_records, "h15_tuned_transformer_records": h15ttf_records, "h11_agreement_records": h11ag_records, "h15_tuned_ssm_rwkv_records": h15tsr_records, "h08_autonomous_basis_v3_records": h08c_records, "h06_multitask_sharing_records": h06ms_records, "h10_rule_consistency_v3_records": h10r3_records, "h11_grammar_v1_records": h11gr_records, "h15_tuned_lstm_scaling_v1_records": h15lsc_records, "h11_story_qa_v1_records": h11st_records, "h11_story_qa_v2_records": h11sq2_records, "h10_rotation_rule_v4_records": h10rot_records, "h06_partial_sharing_v2_records": h06ps_records, "h15_tuned_transformer_scaling_v2_records": h15tfs_records, "h08_autonomous_basis_v4_records": h08d_records, "h10_reflection_rule_v5_records": h10ref_records, "rl_reward_provision_v1_records": rlrp_records, "h11_story_rl_v1_records": h11srl_records, "rl_reward_provision_v2_records": rlrp2_records, "h06_rl_task_scheduling_v1_records": h06rl_records, "h08_rl_basis_transfer_v5_records": h08rl_records, "h15_tuned_gru_scaling_v1_records": h15gsc_records, "h11_twohop_relqa_v1_records": h11rel_records, "r17_function_count_scaling_v1_records": h17f_records, "r17_multiarch_function_scaling_v1_records": h17m_records, "h11_twohop_relqa_curriculum_v2_records": h11rc_records, "h10_rl_rotation_rule_v6_records": h10rl_records, "h06_rl_movement_scheduling_v1_records": h06rlm_records, "h06_rl_rehearsal_scheduling_v1_records": h06rr_records, "h11_relqa_cot_rl_v1_records": h11cot_records, "h11_relqa_mixed_cot_rl_v2_records": h11mct_records, "h10_d4_rl_rule_scheduling_v1_records": h10d4_records, "r12_cumulative_circuit_reuse_v3_records": r12v3_records, "h15_large_multiarch_scaling_v1_records": h15lm_records, "h08_rl_basis_selection_v6_records": h08bs_records, "h11_relqa_anneal_cot_rl_v3_records": h11act_records, "h10_d4_jepa_rl_rule_v2_records": h10d4j_records, "h16_sync_coupled_v1_records": h16sc_records, "h16_sync_coupled_v2_records": h16v2_records, "h06_rl_replay_scheduling_v1_records": h06rpl_records, "h16_sync_coupled_v3_records": h16v3_records, "h16_sync_coupled_v4_records": h16v4_records, "h16_sync_coupled_v5_records": h16v5_records, "h16_sync_coupled_v6_records": h16v6_records, "h16_sync_coupled_v7_records": h16v7_records, "h16_sync_replay_v8_records": h16v8_records, "h16_sync_replay_v9_records": h16v9_records, "h06_rl_plasticity_gating_v1_records": h06pg_records, "h06_joint_upper_bound_v1_records": h06ju_records, "h06_gradient_balancing_v1_records": h06gb_records, "h06_replay_ratio_v1_records": h06rt_records, "h16_sync_coupled_v10_records": h16v10_records, "h06_joint_long_budget_v1_records": h06jl_records, "h06_joint_budget_robustness_v1_records": h06rb_records, "h06_gate_margin_seed_factors_v1_records": h06gm_records, "h06_trajectory_predictors_v1_records": h06tp_records, "h06_finer_diagnostics_v1_records": h06fd_records, "h16_sync_coupled_v18_records": h16v18_records, "h16_sync_coupled_v19_records": h16v19_records, "h06_seed_variance_v2_records": h06sv_records, "h16_sync_coupled_v20_records": h16v20_records, "h16_sync_coupled_v21_records": h16v21_records, "h16_sync_coupled_v22_records": h16v22_records, "h16_sync_coupled_v23_records": h16v23_records, "h16_sync_coupled_v24_records": h16v24_records, "h06_replay_capacity_v1_records": h06rp2_records, "h06_gate_triggered_replay_v1_records": h06rg_records, "h06_gate_triggered_replay_v2_records": h06g3_records, "h06_noise_replication_v1_records": h06nr_records, "h06_protect_acquire_replay_v1_records": h06pr_records, "h06_protect_acquire_replay_v2_records": h06g5_records, "h06_pa_pertask_v3_records": h06g6_records, "h06_pa_pertask_v4_records": h06g7_records, "h06_pa_pertask_v5_records": h06g8_records, "h06_pa_pertask_v6_records": h06g9_records, "h06_width_capacity_v7_records": h06g10_records, "h06_pa_fourtask_v2_records": h06g12_records, "h06_fivetask_v1_records": h06g13_records, "h06_sixtask_v1_records": h06g14_records, "h06_perstep_v1_records": h06xs_records, "h06_order_replication_v1_records": h06o_records, "h06_order_init_factorial_v1_records": h06of_records, "h06_init_structure_v1_records": h06is_records,
                   "diagnostic_new_attempts": 0, "h01_new_attempts": 0,
                   "total": ledger_total, "cap": "none_user_authorized_2026_12_17"},
        "new_learning_attempts": 0,
        "checks": checks,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "pass": report["pass"],
        "checks_passed": passed,
        "checks_total": total,
        "archives": report["archives"],
        "ledger": report["ledger"],
        "failed_checks": [c for c in checks if not c["pass"]],
        "report": str(OUT),
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

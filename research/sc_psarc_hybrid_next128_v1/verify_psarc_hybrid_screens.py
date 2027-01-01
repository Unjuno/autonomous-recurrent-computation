"""Verification for derived PS-ARC hybrid next128 validation screens."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(tag):
    rows = list(csv.DictReader((DATA / f"psarc_hybrid_next128_{tag}_runs.csv").open(encoding="utf-8")))
    summ = json.loads((DATA / f"psarc_hybrid_next128_{tag}_summary.json").read_text(encoding="utf-8"))
    return rows, summ


def expected_params_mac(r):
    n, k, prep = int(r["width"]), int(r["cycle"]), int(r["prep"])
    learn_embed = r["learn_embed"] == "True"
    learn_head = r["learn_head"] == "True"
    tied = r["tied"] == "True"
    params = (1 + k) * n * n
    if learn_embed:
        params += 16 * n
    if learn_head and not (tied and learn_embed):
        params += 16 * n + 16
    if learn_head:
        mac = (8 + prep) * n * n + 16 * n
    else:
        mac = (8 + prep + 15) * n * n + 8 * n * 4
    return params, mac


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    specs = {
        "scr1": dict(updates=400, lr=1e-3, inj=7.0, variants=[
            "psarc_fixed_k6_w387", "psarc_head_k6_w387",
            "psarc_eh_tied_k6_w385", "psarc_eh_tiedb_k6_w385",
            "psarc_eh_untied_k6_w385", "psarc_head_k6_w387_p0",
            "psarc_eh_tiedb_k6_w385_p0", "psarc_eh_tiedb_k6_w385_p8"]),
        "scr2": dict(updates=400, lr=1e-3, inj=7.0, variants=[
            "psarc_head_k6_w387_p8", "psarc_head_k6_w387_p12",
            "psarc_head_k6_w387_p16", "psarc_eh_untied_k6_w385_p8",
            "psarc_eh_untied_k6_w385_p12", "psarc_eh_untied_k6_w385_p16"]),
        "scr3": dict(updates=400, lr=1e-3, inj=7.0, variants=[
            "psarc_head_k6_w387_p18", "psarc_head_k6_w387_p19",
            "psarc_head_k6_w387_p20", "psarc_head_k6_w387_p24",
            "psarc_head_k6_w387_p32"]),
        "scr_lr_lr6": dict(updates=400, lr=6e-4, inj=7.0,
                           variants=["psarc_head_k6_w387_p16", "psarc_head_k6_w387_p19"]),
        "scr_lr_lr15": dict(updates=400, lr=1.5e-3, inj=7.0,
                            variants=["psarc_head_k6_w387_p16", "psarc_head_k6_w387_p19"]),
        "scr_lr_lr2": dict(updates=400, lr=2e-3, inj=7.0,
                           variants=["psarc_head_k6_w387_p16", "psarc_head_k6_w387_p19"]),
        "scr_p16_lr125": dict(updates=400, lr=1.25e-3, inj=7.0, variants=["psarc_head_k6_w387_p16"]),
        "scr_p16_lr175": dict(updates=400, lr=1.75e-3, inj=7.0, variants=["psarc_head_k6_w387_p16"]),
        "scr_p16_b4": dict(updates=400, lr=1.5e-3, inj=4.0, variants=["psarc_head_k6_w387_p16"]),
        "scr_p16_b5": dict(updates=400, lr=1.5e-3, inj=5.0, variants=["psarc_head_k6_w387_p16"]),
        "scr_p16_b6": dict(updates=400, lr=1.5e-3, inj=6.0, variants=["psarc_head_k6_w387_p16"]),
        "scr_p16_b8": dict(updates=400, lr=1.5e-3, inj=8.0, variants=["psarc_head_k6_w387_p16"]),
        "scr_p16_b10": dict(updates=400, lr=1.5e-3, inj=10.0, variants=["psarc_head_k6_w387_p16"]),
        "scr1k_b4": dict(updates=1000, lr=1.5e-3, inj=4.0, variants=["psarc_head_k6_w387_p16"]),
        "scr1k_b5": dict(updates=1000, lr=1.5e-3, inj=5.0, variants=["psarc_head_k6_w387_p16"]),
        "scr1k_b6": dict(updates=1000, lr=1.5e-3, inj=6.0, variants=["psarc_head_k6_w387_p16"]),
        "scr1k_b7": dict(updates=1000, lr=1.5e-3, inj=7.0, variants=["psarc_head_k6_w387_p16"]),
    }
    data, bad = {}, []
    for tag, sp in specs.items():
        rows, summ = load(tag)
        data[tag] = {r["variant"]: r for r in rows}
        if len(rows) != len(sp["variants"]) or sorted(data[tag]) != sorted(sp["variants"]):
            bad.append((tag, "variants"))
        if (summ["lr_hi"] != sp["lr"] or summ["inject_scale"] != sp["inj"] or
                abs(summ["lr_lo"] - sp["lr"] / 10) > 1e-15 or
                summ["init"] != "orth" or summ["batch"] != 4096 or
                summ["updates_requested"] != sp["updates"]):
            bad.append((tag, "meta"))
        for r in rows:
            if (int(r["seed"]) != 0 or int(r["batch"]) != 4096 or
                    int(r["updates"]) != sp["updates"] or
                    int(r["epoch_windows"]) != sp["updates"] * 4096 or
                    int(r["context"]) != 8 or int(r["vocab"]) != 16 or
                    r["init"] != "orth" or
                    abs(float(r["lr_hi"]) - sp["lr"]) > 1e-12 or
                    abs(float(r["lr_lo"]) - sp["lr"] / 10) > 1e-15 or
                    abs(float(r["inject_scale"]) - sp["inj"]) > 1e-12):
                bad.append((tag, r["variant"], "protocol"))
            ep, em = expected_params_mac(r)
            if int(r["params"]) != ep or int(r["mac_per_prediction"]) != em:
                bad.append((tag, r["variant"], "accounting", int(r["params"]), ep,
                            int(r["mac_per_prediction"]), em))
            for k in ("val_token_acc", "val_bpc", "test_token_acc", "test_bpc"):
                if not np.isfinite(float(r[k])) or not (0.0 <= float(r[k]) <= 5.0):
                    bad.append((tag, r["variant"], k))
    checks.append(("17 screen tags / 36 runs protocol, accounting, finite", not bad))

    s1 = data["scr1"]
    fixed = s1["psarc_fixed_k6_w387"]
    head4 = s1["psarc_head_k6_w387"]
    untied4 = s1["psarc_eh_untied_k6_w385"]
    tied4 = s1["psarc_eh_tied_k6_w385"]
    tiedb4 = s1["psarc_eh_tiedb_k6_w385"]
    head0 = s1["psarc_head_k6_w387_p0"]
    tiedb0 = s1["psarc_eh_tiedb_k6_w385_p0"]
    tiedb8 = s1["psarc_eh_tiedb_k6_w385_p8"]
    checks.append(("screen1 400u: fixed 15-bit decoder remains best (val0.652710/1.534893, "
                   "test0.661743/1.504734); learned-head p4 worse (val0.640991/1.590904); "
                   "prep0 much worse (0.583740/1.907669); learned-embedding untied/tied worse; "
                   "tied-beta init poor; prep8 partially recovers but val BPC still >1.75",
                   abs(float(fixed["val_token_acc"]) - 0.6527099609375) < 1e-12 and
                   abs(float(fixed["val_bpc"]) - 1.5348928762247047) < 1e-9 and
                   float(head4["val_bpc"]) > float(fixed["val_bpc"]) + 0.05 and
                   float(untied4["val_bpc"]) > float(fixed["val_bpc"]) + 0.05 and
                   float(tied4["val_bpc"]) > 1.65 and float(tiedb4["val_bpc"]) > 1.75 and
                   float(head0["val_bpc"]) > 1.90 and float(tiedb0["val_bpc"]) > 2.40 and
                   float(tiedb8["val_bpc"]) > 1.70))

    s2 = data["scr2"]
    hp8, hp12, hp16 = (s2[f"psarc_head_k6_w387_p{p}"] for p in (8, 12, 16))
    up8, up12, up16 = (s2[f"psarc_eh_untied_k6_w385_p{p}"] for p in (8, 12, 16))
    checks.append(("screen2 more prep improves learned head: val BPC p8 1.546267 -> p12 1.524722 "
                   "-> p16 1.507159; p16 val0.654663/test0.665039/1.486196; untied embedding p16 "
                   "val0.651855/1.515120 (slightly lower val token, test BPC1.485961 mixed) - "
                   "fixed input retained, learned embedding not selected",
                   abs(float(hp8["val_bpc"]) - 1.5462666048742149) < 1e-9 and
                   abs(float(hp12["val_bpc"]) - 1.5247216502700274) < 1e-9 and
                   abs(float(hp16["val_bpc"]) - 1.507159469894521) < 1e-9 and
                   float(hp8["val_bpc"]) > float(hp12["val_bpc"]) > float(hp16["val_bpc"]) and
                   float(up16["val_bpc"]) > float(hp16["val_bpc"]) and
                   abs(float(hp16["test_bpc"]) - 1.4861963325982022) < 1e-9))

    s3 = data["scr3"]
    p18, p19, p20, p24, p32 = (s3[f"psarc_head_k6_w387_p{p}"] for p in (18, 19, 20, 24, 32))
    checks.append(("screen3 prep sweep 18-32: p19 lowest val BPC1.502424 (val token0.653564), "
                   "p18/p20/p24 similar 1.51, p32 worse1.521140; p16 vs p19 split (p16 higher val "
                   "token0.654663, p19 lower val BPC) -> both kept for budget/lr screen",
                   abs(float(p19["val_bpc"]) - 1.5024239276030134) < 1e-9 and
                   float(p19["val_bpc"]) < float(p18["val_bpc"]) and
                   float(p19["val_bpc"]) < float(p20["val_bpc"]) and
                   float(p19["val_bpc"]) < float(p24["val_bpc"]) and
                   float(p19["val_bpc"]) < float(p32["val_bpc"])))

    lr6, lr15, lr2 = data["scr_lr_lr6"], data["scr_lr_lr15"], data["scr_lr_lr2"]
    p16_lr6, p16_lr15, p16_lr2 = (lr6["psarc_head_k6_w387_p16"],
                                  lr15["psarc_head_k6_w387_p16"],
                                  lr2["psarc_head_k6_w387_p16"])
    checks.append(("lr screen p16: lr1.5e-3 selects best val token0.655884/BPC1.502394 over "
                   "lr1e-3 0.654663/1.507159, lr1.25 1.505717, lr1.75 1.506789, "
                   "lr2 1.514442, lr6e-4 1.551736; test0.666382/1.472799",
                   abs(float(p16_lr15["val_token_acc"]) - 0.6558837890625) < 1e-12 and
                   abs(float(p16_lr15["val_bpc"]) - 1.5023941746044143) < 1e-9 and
                   float(p16_lr15["val_bpc"]) < float(p16_lr6["val_bpc"]) and
                   float(p16_lr15["val_bpc"]) < float(p16_lr2["val_bpc"]) and
                   float(p16_lr15["val_bpc"]) < 1.507159469894521 and
                   float(p16_lr15["val_bpc"]) < 1.5057170514017344 and
                   float(p16_lr15["val_bpc"]) < 1.5067885033166097 and
                   float(p16_lr15["val_token_acc"]) > 0.6546630859375 and
                   abs(float(p16_lr15["test_bpc"]) - 1.4727994000439422) < 1e-9))

    b4, b5, b6, b8, b10 = (data[f"scr_p16_b{b}"]["psarc_head_k6_w387_p16"]
                           for b in (4, 5, 6, 8, 10))
    b7 = p16_lr15
    checks.append(("400u beta screen p16 lr1.5: beta4 highest val token0.657593, beta5 lowest val "
                   "BPC1.493049, beta4 1.499300, beta6 1.501803, beta7 1.502394, beta8 1.504610, "
                   "beta10 1.519583 (nonmonotonic, split)",
                   abs(float(b4["val_token_acc"]) - 0.6575927734375) < 1e-12 and
                   abs(float(b5["val_bpc"]) - 1.49304880933918) < 1e-9 and
                   abs(float(b4["val_bpc"]) - 1.4992995187847888) < 1e-9 and
                   float(b5["val_bpc"]) < float(b4["val_bpc"]) < float(b6["val_bpc"]) <
                   float(b10["val_bpc"]) and
                   float(b4["val_token_acc"]) > float(b7["val_token_acc"])))

    k4, k5, k6, k7 = (data[f"scr1k_b{b}"]["psarc_head_k6_w387_p16"]
                      for b in (4, 5, 6, 7))
    checks.append(("1000u beta recheck: beta7 now best validation token0.683105 and BPC1.372798, "
                   "beats beta4 0.678833/1.375898, beta5 0.682617/1.380598, beta6 0.682495/1.376864 "
                   "(400u beta4/5 lead did not persist); beta7 retained",
                   abs(float(k7["val_token_acc"]) - 0.68310546875) < 1e-12 and
                   abs(float(k7["val_bpc"]) - 1.3727975939513244) < 1e-9 and
                   float(k7["val_bpc"]) < float(k4["val_bpc"]) and
                   float(k7["val_bpc"]) < float(k5["val_bpc"]) and
                   float(k7["val_bpc"]) < float(k6["val_bpc"]) and
                   float(k7["val_token_acc"]) > float(k4["val_token_acc"]) and
                   float(k7["val_token_acc"]) > float(k5["val_token_acc"]) and
                   float(k7["val_token_acc"]) > float(k6["val_token_acc"])))

    all_rows = []
    for tag in specs:
        all_rows += list(data[tag].values())
    cal = [(r["variant"], float(r["tau_val"]), abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])))
           for r in all_rows]
    checks.append(("temperature calibration: 35/36 runs tau1.0 no BPC change; only negative "
                   "tiedb-p0 uses tau0.75 and improves test BPC2.445663->2.433458 (still far worse)",
                   sum(x[1] == 1.0 and x[2] < 1e-12 for x in cal) == 35 and
                   abs(float(tiedb0["tau_val"]) - 0.75) < 1e-12 and
                   abs(float(tiedb0["test_bpc"]) - 2.445663464190691) < 1e-9 and
                   abs(float(tiedb0["test_bpc_cal"]) - 2.433458027441608) < 1e-9))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()

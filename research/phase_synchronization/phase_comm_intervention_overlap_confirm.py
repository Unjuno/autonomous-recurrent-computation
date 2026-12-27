"""PS03 diagnostic addendum: overlap of single-coordinate top-4 sensitivity sets.

Reads phase_comm_interventions_confirm_results.json (20 seeds) and reports overlap
of topA/topB/topP coordinate sets across outputs and seeds, plus directional
blocking tallies. No new model evaluation.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

r = json.loads((HERE / "phase_comm_interventions_confirm_results.json").read_text(encoding="utf-8"))
per = r["per_seed"]
seeds = [str(s) for s in r["summary"]["n"] and r["seeds"]]
keys = [str(s) for s in r["seeds"]]
pairs = (("topA", "topB"), ("topA", "topP"), ("topB", "topP"))
out = {"study": "phase_comm_intervention_overlap_confirm", "n": len(keys), "pairs": {}}
for a, b in pairs:
    inter = [len(set(per[s][a]) & set(per[s][b])) for s in keys]
    union = [len(set(per[s][a]) | set(per[s][b])) for s in keys]
    jac = [i / u if u else 0.0 for i, u in zip(inter, union)]
    out["pairs"][f"{a}_{b}"] = {
        "mean_intersection": float(np.mean(inter)),
        "mean_jaccard": float(np.mean(jac)),
        "seeds_with_overlap": int(sum(x > 0 for x in inter)),
        "random_expected_intersection_top4_of_56": 16 / 56,
        "random_expected_jaccard_top4_of_56": (16 / 56) / (8 - 16 / 56),
    }
# blocking directional tallies from per-seed block metrics
recA = [per[s]["block"]["A"] for s in keys]
recB = [per[s]["block"]["B"] for s in keys]
out["blocking"] = {
    "topA_recall_A_gt_recall_B": int(sum(x["recall_A"] > x["recall_B"] for x in recA)),
    "topB_recall_B_gt_recall_A": int(sum(x["recall_B"] > x["recall_A"] for x in recB)),
    "topA_prod_total_median": float(np.median([x["prod1"] + x["prod2"] for x in recA])),
    "topB_prod_total_median": float(np.median([x["prod1"] + x["prod2"] for x in recB])),
    "random_block_p95_median": float(np.median([per[s]["random_block_p95"] for s in keys])),
    "topA_prod_exceeds_random_p95": int(sum((per[s]["block"]["A"]["prod1"] + per[s]["block"]["A"]["prod2"]) > per[s]["random_block_p95"] for s in keys)),
    "topB_prod_exceeds_random_p95": int(sum((per[s]["block"]["B"]["prod1"] + per[s]["block"]["B"]["prod2"]) > per[s]["random_block_p95"] for s in keys)),
}
out["phase_shift"] = {
    "A_adv_shift_plus1_lt_base": int(sum(per[s]["phase_targets"]["A_adv_to_shift+1"] < per[s]["phase_targets"]["A_adv_to_base"] for s in keys)),
    "B_adv_shift_plus1_lt_base": int(sum(per[s]["phase_targets"]["B_adv_to_shift+1"] < per[s]["phase_targets"]["B_adv_to_base"] for s in keys)),
}
(HERE / "phase_comm_intervention_overlap_confirm_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
PY
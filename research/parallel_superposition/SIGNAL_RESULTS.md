# ARC: moving signal retention — exploratory verification

2026-12-23 JST. Base a3c0f4fc5c4d03341dab257b1adc1ada285922d1. No architecture changes. Files are in research/parallel_superposition. Plans: SIGNAL_PLAN.md and SIGNAL_EXTRA_PLAN.md (second written after the first diagnostic, before the follow-up). Reproduce from that directory using the existing CPU setup, python signal_check.py then python signal_extra.py. These regenerate 40 existing fits and diagnostic datasets deterministically; original runs.csv stays unchanged. Raw data generated locally, not uploaded; exact learned weight hashes in signal_reproduction.csv and matching base runs.csv.

## Exact argument
Let F(h)=phi(Wh). Since phi is strictly monotonic with range (-1,1), if W is nonsingular then F has inverse W^{-1}phi^{-1} on (-1,1)^N. For any two initial states x,y, F^t(x)=F^t(y) implies by repeated injectivity x=y. Thus at any finite time in exact real arithmetic, initial state information is uniquely recoverable from the full state. This is neither a robustness bound nor a guarantee that the internal recurrence or fixed output can decode it. Saturation, products of Jacobians, finite precision and observation noise can make recovery impractical. If W is singular, noninjectivity on the whole state space follows from a nonzero kernel, but a restricted input manifold may still be injectively mapped.

## Constructive example (24 nonzero connections, 14 states, 196 model parameters)
Use three coordinate pairs (0,1),(2,3),(4,5). For each pair (a,b), route its half-difference q=(h_a-h_b)/2 to preactivations +q and -q in the next pair, in a cyclic order. Start with h0[0:2]=(u,-u), all other states zero, |u|<=.5. Because phi(q)-phi(-q)=2q, the half-difference is exactly u in the active pair, rotating every update. The unused pairs remain zero since phi(0)=0. For t>=1 the active pair has state (phi(u),phi(-u)); its sum is u^2. Additionally feed the sum from pair (4,5) to coordinates 6,7 with opposite signs, and feed the sum of coordinates 4,5,6,7 with opposite signs scaled by 1/sqrt(2) into readout coordinates 12,13. No other outgoing connections from 6,7 or 12,13. At t=3k (k>=1) the fixed readout gives u^2; at t=3k+1 it gives u^4; other times zero. All preactivations of the nonzero signals lie in the central interval by |u|<=.5. Induction establishes the repeated computation for arbitrary finite k. This is a sparse analysis witness only, never a training mask.

CPU verification 2048 inputs, 120 updates: 40 square and 39 fourth-power outputs; max output abs error 1.3878e-16; recovered half-difference max error 0; inactive pair max magnitude 0; independent activation syntax versus reference states max error 0.0. Only exact ideal dynamics proven, perturbation stability of this particular ring not proved.

## Learned models
40 GN fits reexecuted (tasks 1 and 3, seeds 910–929). All 40 test threshold passes, exact FP64 raw weight SHA256 and original test NMSE match 40/40. All W numerically rank14; conditional theorem applies if truly nonsingular (floating point rank is numerical evidence). Independent 2048 diagnostic train and 2048 test; random initialization matched; linear pinv probe both with all coordinates and excluding readout coordinates, observation-only Gaussian noise sd=1e-4. See signal_summary.csv, signal_probe.csv, signal_noport.csv. Probe time is external diagnostic only, not model inference.

Noport noise probe on relevant variables (u,v in task1 and u in task3), joint passes NMSE<=.01:
|t|independent squares trained|same init|square/fourth trained|same init|
|--:|--:|--:|--:|--:|
|1|20|20|20|20|
|2|20|20|20|20|
|3|20|20|20|20|
|6|15|16|20|17|
|12|8|6|13|8|
|24|2|0|5|0|
|48|0|0|0|0|

At t=3 all learned models retain task-relevant information outside the two readout coordinates under this diagnostic, even after the last trained output. By 48 updates no model passes the noport noisy probe; initial W also supports short-horizon decodability. Neither localized nor distributed *arithmetic reuse* is established.

Native intervention: zero readout coordinates at t=2, run one unchanged update, evaluate original t=3 output. Independent squares 6/20 pass, NMSE median .02544 [ .001429, 2.174 ]; square/fourth 1/20, median 9.577 [ .002102,70.46 ]. Therefore the information's decodability outside the readout is distinct from the ability of W to operate without readout-coordinate contributions; intervention may be off-manifold. Readout coordinates are normal internal states too.

H: task-relevant information can move across internal coordinates and survive after output. T: constructive proof, 120-step numeric witness and 40 fixed fits with independent probes. D: exact possibility PASS; short-time observable retention PASS in these samples; universal long-horizon noisy linear recoverability FAIL; causal repeated use learned and robustness UNCERTAIN. C: probe computes from available signal, original mapping may simply retain raw input and direct computation may be sensitive to perturbation or rely on port states. U: finite sample, linear decoder only, noise chosen by investigator and applied only at observation, trained horizon 3, no independent new training seeds, no GPU.
ERROR CHECK: units all dimensionless except seconds. Fixed phi, single W, no feedback, fixed readout, unchanged original model. Analytic witness not learned. CPU AMD EPYC 9V74, NumPy 2.3.5, OpenBLAS 0.3.30, FP64, training minibatch 32, diagnostic batch 2048, BLAS/OMP one thread, clock unmeasured. Local reproduction extracted the unchanged propose function and imported pinned core directly to avoid unrelated dependencies. 

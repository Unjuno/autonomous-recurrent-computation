# ARC-AOS Phase 0–1 independent design audit

**Status:** prospective design audit, before task-learning outcomes. This audit writes no implementation code and launches no learning. The authoritative scope is the user-approved 12-week / 2,000-learning-run plan. Session decisions supplied by the parent through the final task-family alignment are incorporated below.

**Sources inspected:** ../IMPLEMENTATION_PLAN.md; ../../../arc/core.py, especially activation, rollout, loss_grad and adam_update; ../../nonlinear_reuse/experiment.py, especially the sign-normalized orthogonal initialization in run_group. External methodological sources appear in Section 11.

## 1. Main conclusion and preflight findings

The proposed small experiment can compare **acquisition of a fixed validation accuracy under an explicitly measured implementation**, followed by a final test-quality safeguard. It cannot by itself establish circuit sharing, general superiority of adaptive activations, held-out quality at an earlier first-hit checkpoint, or performance on general recurrent computation.

The primary decision must require A2 to beat **both A0 and A4**. A1 and A3 remain essential secondary comparisons. All 180 exploratory results, including failures and ineligible cells, remain in the record.

| Finding | Required resolution / interpretation |
|---|---|
| The five methods were named but family targets, times and selection were initially unspecified. | Freeze Sections 3–8 before any learning. The final nonpolynomial trio is periodic / absolute-value / rational; the earlier tanh suggestion is superseded prospectively. |
| Raw first-hit medians are undefined when many runs never hit. | Store event/censor/failure status and intervals. Use conservative ratio bounds for decisions; never enter a budget endpoint as an observed event. |
| “Median cost reduction” was ambiguous. | Primary: **median of paired cost ratios**, including conservative bounds. Report marginal cost medians separately; do not substitute a ratio of marginal medians. |
| A4 has a different state dimension. | It is seed/data/order blocked, but it is not identical-weight paired. Its nearest widths are **18, 32, 60**, all 16 parameters above the corresponding A2 count. |
| A3 starts with nonzero random corrections, while A2 starts with zero corrections. | This is an intentional initialization-and-heterogeneity control. It does not isolate the causal effect of learning from an identical initial function. |
| Joint clipping and shared versus individual coefficient gradients change optimization geometry. | Log component gradient norms and clipping frequency when available. Any benefit is a benefit of the frozen method/optimizer combination, not a clean capacity-only effect. |
| A spline correction is C2, but the original activation is only globally C1. | Adding a C2 correction preserves the original second-derivative jumps. Do not label the complete activation globally C2. |
| A0/A4 could be slowed by extra new-engine bookkeeping. | Timed A0/A4 use the unchanged original loss_grad. Timed A3 skips the coefficient-gradient contraction but retains basis evaluation and the state derivative. Backend differences are part of observed costs and must be reported. |
| Test is evaluated only at the final checkpoint. | First-hit CPU measures validation-threshold acquisition. The final test safeguard does not retrospectively verify first-hit test quality. Report actual full-budget expenditure separately. |
| The data seed is common within each stage. | Seed uncertainty is conditional on one stage dataset. Eight or twenty model seeds are not eight or twenty independently sampled datasets. |
| Dense recurrence has no spatial geometry. | Neither locality nor short physical wiring can be inferred. |
| A previous width-14 A4 suggestion of 17 was an arithmetic error. | Corrected before any outcomes: width 18 is closer. The correction is retained here. |

No listed methodological concern licenses changing a failed threshold, replacing a failed method, or extending its budget before recording the original failure.

## 2. Variable table and implementation assumptions

All learning quantities are dimensionless. An SI unit of 1 below means dimensionless; update counts and operation counts are discrete counts, not seconds.

| Symbol | 意味（日本語） | SI unit | Definition | Domain / assumptions | Type |
|---|---|---|---|---|---|
| \(u,v\) | 元入力の二成分 | 1 | Independent uniform input coordinates | Each in [-1,1] | Scalars |
| \(N,M\) | 通常幅とA4の幅 | 1 | A0–A3 width; separately generated A4 width | N in {14,28,56}; M in {18,32,60} | Integers |
| \(h_t\) | 内部時刻tの状態 | 1 | Synchronous recurrent state | Vector of N or M finite FP64 numbers | Vector |
| \(W\) | 時間共有の再帰重み | 1 | Dense recurrent weight matrix | Square; asymmetric allowed; diagonal allowed | Matrix |
| \(\phi_0,\phi_i\) | 元活性化と補正後活性化 | 1 | Exact original activation; neuron activation with correction | Finite inputs and coefficients | Scalar-valued functions |
| \(c_{ij}\) | スプライン補正係数 | 1 | Shared, per-neuron, or frozen coefficients | Zero initialization for A1/A2; A3 normal SD 0.05 | Scalars / coefficient matrix |
| \(b_j,\psi_j\) | 原点固定基底と元基底 | 1 | Eight anchored corrections; nine raw cardinal cubic bases | Raw centers -2 to 2, spacing 0.5 | Scalar-valued functions |
| \(J\) | 補正基底数 | 1 | Eight independent anchored basis functions | J = 8 | Integer |
| \(t\) | 内部更新時刻 | 1 | Time after synchronous state update | 1 through 6 | Integer |
| \(T\) | 内部展開長 | 1 | Number of recurrent updates | T = 6 | Integer |
| \(\hat y_t\) | 固定読出しによる予測 | 1 | Difference of state coordinates 12 and 13, divided by sqrt(2) | Zero-based coordinates; N or M at least 14 | Scalar |
| \(\mathbf y_f\) | 課題族fの三つの教師値 | 1 | Targets at internal times 2,4,6 | f in polynomial, nonpolynomial, recurrent, mixed | 3-vector |
| \(r_k\) | 教師再帰の状態 | 1 | Scalar autonomous two-step recurrence | k from -1 to 6; values in [-0.5,0.5] | Scalar |
| \(\nu_j\) | 学習分散の逆数 | 1 | Reciprocal of training-target population variance, ddof=0 | Positive; computed once; no test information | Scalar |
| \(\mathrm{NMSE}_j\) | 出力jの正規化誤差 | 1 | Mean squared residual times training inverse variance | j in {1,2,3} | Nonnegative scalar |
| \(B\) | 学習ミニバッチ数 | 1 | Examples in one update | B = 32 | Integer |
| \(q\) | パラメータ更新回数 | 1 | Adam update index | 0 through 6000 | Integer |
| \(q_{\max}\) | 一試行の更新上限 | 1 | Fixed administrative budget | 6000; no outcome-triggered extension | Integer |
| \(m,s,n\) | 手法、シード、シード数 | 1 | Method, model seed, number of seed blocks | m=A0…A4; n=3,8,20 by stage | Index / integers |
| \(C_{m,s}\) | 初回検証合格までの総CPU費用 | s | Process CPU through completed gate checkpoint | Observed only when a valid first hit exists | Nonnegative scalar |
| \(D_{m,s}\) | 打切り時点までのCPU費用 | s | Process CPU through final checkpoint without a hit | Administrative censoring only | Nonnegative scalar |
| \(L_b\) | 比較手法bの中央値更新数の下限 | 1 | Median of individual first-hit-update interval lower endpoints | b in {A0,A4}; this is a bound, not an event estimate | Scalar |
| \(R_{b,s}\) | A2対bの対応費用比 | 1 | Candidate first-hit CPU divided by baseline first-hit CPU | Can be interval-valued when censored | Scalar / interval |
| \(R^+_{b,s}\) | 判定用の保守的費用比上限 | 1 | Upper bound on ratio; infinity if not certifiable | Includes conservative quality/failure handling | Extended nonnegative scalar |
| \(M_b\) | 対応費用比中央値の上限 | 1 | Median of the n decision upper bounds | Ordinary arithmetic median; even n averages middle two values | Extended scalar |
| \(I_{b,s}\) | 対応する費用改善の証明指標 | 1 | 1 when A2 is certified strictly cheaper, 0 otherwise | Unknown, ties and A2 failures are nonwins | Boolean |
| \(Q_m\) | 最終品質に合格した試行数 | 1 | Count of final all-output quality successes | Validation in selection; held-out test in confirmation | Integer |
| \(P_m\) | 学習可能パラメータ数 | 1 | Trainable scalar parameter count | Frozen A3 coefficients reported separately | Integer |
| \(K\) | 改善した対応シード数 | 1 | Sum of the improvement indicators for a comparator | 0 through n | Integer |
| \(p\) | 記述用の符号検定確率 | 1 | One-sided exact binomial upper tail under probability 0.5 | Descriptive only; not a replacement for the accepted gate | Probability |

The implementation assumptions are CPU NumPy, FP64, no Torch/Numba acceleration, Adam learning rate 0.001, batch 32, and one joint gradient-norm clip at 1. The original Adam defaults remain explicit: beta1 0.9, beta2 0.999, epsilon 1e-8. There is no coefficient projection, weight decay, extra regularizer, learned readout, bias injection, hidden-state supervision, or data injection after initialization.

## 3. Frozen small task suite

One family is **one joint three-output learning run**, not three independently fitted models. Thus five methods, three widths, four families and three exploratory seeds still produce exactly 180 runs.

The only initialized input coordinates and the readout are

\[
h_0[0]=u/2,\quad h_0[1]=v/2,\quad h_0[i]=0\ \text{for all other coordinates},
\qquad
\hat y_t=\frac{h_t[12]-h_t[13]}{\sqrt 2}.
\]

The full horizon is six synchronous updates; active internal times are 2,4,6. The public zero-based output-column array is therefore **[1,3,5]**, not [2,4,6]. The initial state is not an output-time-0 training target. Other internal output times are not rewarded.

| Family | Targets, ordered at internal times 2,4,6 | Purpose and limitation |
|---|---|---|
| Polynomial | \(\mathbf y_{\rm P}=(u^2/2,\ uv/2,\ u^3/2)\) | Three distinct nonlinear scalar functions; shared ingredients may be useful. |
| Nonpolynomial | \(\mathbf y_{\rm N}=(\sin(\pi u)/2,\ \lvert v\rvert/2,\ u/[2(1+v^2)])\) | One complete sine cycle, one cusp, and one smooth rational target. |
| Recurrent | \(\mathbf y_{\rm R}=(r_2,r_4,r_6)\) | Three distinct horizon maps from an autonomous nonlinear recurrence; no external sequence is supplied. |
| Mixed | \(\mathbf y_{\rm M}=(u^2/2,\ \sin(\pi u)/2,\ r_6)\) | Reuses specified polynomial, nonpolynomial and recurrent outputs within one temporal workload. |

The recurrent teacher is

\[
r_{-1}=v/2,\qquad r_0=u/2,\qquad
r_{k+1}=0.7r_k+0.2r_{k-1}+0.2r_kr_{k-1}\quad(k=0,\ldots,5).
\]

**Input/output compatibility proof.** Initially both teacher states have magnitude at most 0.5. If two consecutive states satisfy that bound, the triangle inequality gives

\[
|r_{k+1}|
\le 0.7(0.5)+0.2(0.5)+0.2(0.5)^2
=0.5.
\]

Induction therefore bounds every target recurrent state. Each polynomial, sine and absolute-value target has magnitude at most 0.5. The rational denominator is at least 1, so its magnitude is also at most 0.5. No target requires an amplitude outside the original readout's available range. This is an amplitude-compatibility result, **not a proof of representability or learnability within 6,000 updates**.

**Zero-origin proof.** The original activation maps zero to zero. Every anchored correction satisfies \(b_j(0)=0\), so every method's activation maps zero to zero even with arbitrary finite coefficients. Zero input therefore gives zero preactivations and zero states by induction over internal time, then zero readout. Every listed target also vanishes at \(u=v=0\); the recurrent targets do so by induction from two zero initial teacher states. Do not append a constant-one input or center the actual target values by subtracting their means. Either change would alter this constraint.

**Units check.** Inputs, states, coefficients and weights have unit 1. The sine argument is dimensionless; both terms in the rational denominator have unit 1. Every term added in the recurrence has unit 1, as does the readout. The teacher's bilinear coefficient has unit 1 because both state variables are dimensionless.

The recurrent family is itself polynomial in its initial conditions. These are workload families, not four disjoint mathematical function classes. The absolute-value target is nonsmooth; all finite-parameter model functions here remain C1. Exact cusp representation is therefore not claimed, while approximate squared-error fitting remains a meaningful task.

Identity and cumulative-sum sanity tasks can be recorded separately as Phase 0/reference checks. They are not replacements for these primary functions and cannot count toward the primary gate.

## 4. Data, initialization and checkpoint protocol

Each stage uses 2,048 training, 512 validation and 2,048 test examples. Draw the same raw input arrays for all methods and widths within that stage, then compute the frozen family teachers. Training inverse variances use ddof=0 and are reused without alteration on validation/test data. NMSE is

\[
\mathrm{NMSE}_j
=\mathrm{mean}\!\left[(\hat y_j-y_j)^2\right]\nu_j.
\]

The training loss is the arithmetic mean of the three NMSE components. The gate requires **each active output** to have validation NMSE at most 0.01. An average below 0.01 does not excuse a failing output. Numerator and denominator both have squared dimensionless-output units, so NMSE has unit 1. Retain actual training variances; a nonpositive/nonfinite variance is a data/preflight error, not an invitation to choose a favorable variance floor.

| Stage | Model seeds | Data seed | Runs if entered |
|---|---|---|---:|
| Explore | 2026121801 through 2026121803 | 2026121800 | 180 |
| Intermediate confirmation | 2026121901 through 2026121908 | 2026121900 | 40 |
| Major confirmation | 2026122001 through 2026122020 | 2026122000 | 100 |

These identifiers are seed IDs, not execution-date claims. Separate train/validation/test draws within each stage must be recorded without overlap.

For W, use exactly the previous sign-normalized orthogonal QR construction at gain 1: Gaussian square matrix, NumPy QR, then multiply each Q column by the sign of the corresponding R diagonal, treating zero as positive. A0–A3 receive identical copies of the same W. A4 generates a separate matrix at its own size using the same model-seed ID; this does not produce an identical W block. A1/A2 coefficients start exactly at zero. A3 coefficients are independent normal draws with standard deviation 0.05 from seed + 300000; coefficients remain frozen. There is no output-range constraint on learned/frozen corrected activations.

Each run resets the batch RNG to seed + 900000. Record the actual index schedule or enough RNG state to reproduce it exactly. The seed offset fixes pairing only if the sampling algorithm, dataset ordering and RNG implementation are also fixed. Keep NumPy/BLAS/Python versions and CPU/OS metadata.

Use 6,000 updates without an outcome-based extension. Scheduled checks are 0,50,100,250 and every 250 thereafter through 6,000: 27 checks in total. Train through the fixed cap even after the first hit, so the final-quality comparison uses a common update budget. Preserve the first-hit checkpoint and any later loss of the gate.

At each scheduled check, evaluate full training and validation data; run diagnostics on the same fixed 32 validation examples; persist weights, Adam state, RNG state and metadata; then record CPU through the completed checkpoint. The fixed diagnostics are basis-support occupancy, activation slopes, state amplitude and coefficient norms. Their exact aggregation and diagnostic-point indices belong in the preregistration/configuration. No diagnostic is used as a target or scheduler input.

Test outcomes are revealed/evaluated only after the validation-based selection is frozen; the held-out evaluation is at the final checkpoint. Retrospective exploratory test reporting cannot change the candidate or rankings. Confirmation and major confirmation use the selected width/family unchanged and all five methods.

Use one BLAS thread per worker, at most three workers. Prefer isolated one-worker execution for confirmation/major confirmation; record the actual mode before that stage starts and apply it consistently. Measured timings from different concurrency modes must not be silently pooled.

## 5. Parameter controls and valid pairing

\[
P_{\rm A0}=N^2,\qquad
P_{\rm A1}=N^2+8,\qquad
P_{\rm A2}=N^2+8N,\qquad
P_{\rm A3}=N^2,\qquad
P_{\rm A4}=M^2.
\]

A3 additionally stores 8N fixed coefficients. Stored degrees of freedom and trainable parameters are different counts.

| N | A0 / A3 trainable | A1 trainable | A2 trainable / A3 total stored | A4 width | A4 trainable | A4 excess over A2 |
|---:|---:|---:|---:|---:|---:|---:|
| 14 | 196 | 204 | 308 | 18 | 324 | 16, or 5.1948% |
| 28 | 784 | 792 | 1,008 | 32 | 1,024 | 16, or 1.5873% |
| 56 | 3,136 | 3,144 | 3,584 | 60 | 3,600 | 16, or 0.4464% |

At N=14, width 17 has 289 parameters, 19 below 308; width 18 has 324, 16 above. The larger width is therefore the nearest match. The larger-scale arithmetic previously questioned is correct:

\[
448^2+8(448)=200704+3584=204288,\qquad
896^2+8(896)=802816+7168=809984.
\]

| Comparison | What is controlled | What remains different |
|---|---|---|
| A2–A0 | Same W, inputs, batches, width, initial function | Learned activation parameters and their optimizer/compute cost |
| A2–A1 | Same W and zero-correction initial function | Per-neuron versus shared adaptation, number of coefficients, gradient aggregation and joint clipping |
| A2–A3 | Same W and width; spline family | Learned versus frozen coefficients **and initial function** |
| A2–A4 | Same data, batch schedule and seed block; near total parameter count | Width, W initialization realization, recurrent state capacity and compute |

A0/A1/A2 must agree at initialization; their initial W gradients agree before coefficient gradients affect joint clipping. A3 shares W but not the initial function. A4 observations can be statistically analyzed as paired seed blocks because the common workload/order is fixed, but must not be described as identical-initial-weights paired.

Passing A2–A0/A4 but not A2–A1 supports the adaptive-activation package, not a necessity for neuron-specific shapes. A2–A3 alone cannot isolate “learning the activation helped” because their initial functions differ. Coefficient diversity is not evidence of circuit sharing.

## 6. Complete cost accounting

Primary cost is **per-process CPU seconds from before per-run data loading and initialization through the entire completed first-hit checkpoint**. It includes data loading, model/optimizer initialization, forward computation, BPTT, basis formation and evaluation, coefficient contractions, clipping, Adam, all scheduled full train/validation evaluations, diagnostics and serialization CPU. Record wall time alongside CPU; CPU timing excludes blocking/wait time and is not an energy measurement. This distinction follows the Python timer definitions [S1].

Keep three distinct ledgers:

1. First-validation-hit total CPU/wall, or the administrative censoring endpoint.
2. Actual full-6,000-update CPU/wall plus final test/replay/analysis overhead.
3. Study-wide preparation, synthetic-data generation, benchmarking, verification, failed attempts and storage costs, counted once in total research expenditure.

The first ledger is the acquisition-cost endpoint. The second is the actual experiment expenditure. A 30% reduction in the first does not imply a 30% reduction in the second. Final-only testing supports “validation-threshold cost with a final held-out-quality safeguard”; it does not establish earlier held-out-threshold acquisition.

The dense training component has approximately

\[
3BTN^2
\]

multiply-accumulate operations per update: forward recurrence, W-gradient products and adjoint-state products. This is only a component count. It omits activation arithmetic, basis construction, memory traffic, optimizer work and every diagnostic/evaluation/serialization stage.

With the declared batch/horizon, this component is 112,896; 451,584; and 1,806,336 MACs per update for widths 14,28,56. For A4 widths 18,32,60 it is 186,624; 589,824; and 2,073,600.

The learned-correction contractions add approximately \(3BTNJ\) MACs: correction values, correction derivatives, and coefficient gradients. A frozen correction still needs approximately \(2BTNJ\), plus basis and basis-derivative formation. If implementation computes a discarded coefficient gradient, that actual extra cost must still be counted. The timed A3 implementation will omit it. These counts are operation counts, not measured seconds or hardware-independent FLOP equivalences.

Timed A0/A4 call unchanged original-core loss_grad after numerical equivalence is verified. New-engine overhead is not imposed on the baseline. Conversely, no measured spline cost may be removed because coefficients are frozen or start at zero.

Benchmark only outcome-independent fixed tensors before learning. Record CPU model, frequency/governor if observable, thread settings, concurrency, NumPy/BLAS versions, batch/horizon/dtype, warmup policy and median/range over repetitions. No runtime estimate is asserted by this audit. A benchmark can guide launch scheduling; it cannot justify changing an accuracy or success gate after observing outcomes.

## 7. Censoring, paired ratios and uncertainty

The event is the **first scheduled checkpoint passing all active validation outputs**, not an inferred continuous crossing. Store the last failed checkpoint and first passing checkpoint, but do not assume the loss was monotone between them. Validation noise can create and later lose a hit; retain both facts.

| Outcome | Correct record | Prohibited shortcut |
|---|---|---|
| Observed first hit | Event=true; actual checkpoint update and CPU | Replace by an earlier unobserved crossing |
| No hit through update 6,000 | Administrative right censor; first-hit update exceeds 6,000 and first-hit CPU exceeds measured D | Pretend the event occurred at 6,000 or D |
| Nonfinite trajectory / unrecoverable numerical failure | Separate failure status; last finite/checkpoint evidence retained | Treat early numerical termination as benign independent censoring |
| Infrastructure interruption | Separate incomplete status; exact resume from saved state when possible | Drop, reseed, or restart until a desirable run appears |

With a successful A2 event and an observed baseline event, the ratio is the observed quotient. With a successful A2 event and an administratively censored baseline, the valid bound follows directly:

\[
C_{b,s}>D_{b,s}>0
\quad\Longrightarrow\quad
0\le R_{b,s}<\frac{C_{{\rm A2},s}}{D_{b,s}}.
\]

Thus a ratio upper bound at most 0.70 is a conservative certificate of at least 30% lower cost, even though the baseline event time is unknown. For example, A2 hitting at 6 CPU seconds and a baseline remaining unqualified after 10 CPU seconds gives a ratio below 0.60; the baseline is **not** reported as a 10-second success.

When A2 is censored and a baseline hits, only a lower bound on the ratio is available. With both censored there is generally no finite upper bound. Numerical baseline failure before any gate gives no free cost win. Preserve each interval and its provenance.

For decisions, set an uncertifiable ratio upper bound to positive infinity; this is an **uncertainty bound**, not an imputed event time. A2 numerical failure or final-quality failure also receives no certified improvement and an infinite decision bound, even if a transient validation hit existed; retain its raw observed cost separately. Baseline numerical failure before a gate is also uncertifiable, not an infinite event-time “win” for A2.

Define a certified cheaper pair when the observed ratio is strictly below 1, or the censor-derived upper bound is at most 1 (its upper endpoint is open). Exact observed ties are nonwins. Count unknown and A2-failure pairs as nonwins.

The median of the upper bounds is an upper bound on the median paired ratio: coordinatewise bounds preserve every order statistic, and averaging the two middle order statistics also preserves the inequality. Use the ordinary arithmetic median for 8 and 20 seeds; do not silently switch to a geometric median, median log ratio or a ratio of marginal medians.

Do not average only successful seeds. If an ordinary event-time median is not identified, report its interval or “not reached,” accompanied by success counts. Survival plots in update units have a common administrative horizon. Kaplan–Meier and restricted-mean summaries require explicit censoring assumptions and a fixed restriction horizon [S2,S3]; varying CPU censor endpoints do not automatically meet independent-censoring assumptions. They are secondary summaries here, not substitutes for interval-based primary decisions. A restricted mean is a different estimand from uncensored mean event time.

Timing uncertainty includes timer resolution, cache/allocator effects, CPU-frequency variation, concurrent workload and BLAS implementation. Seed uncertainty includes initialization, batches and A3 coefficients, conditional on the one shared stage dataset. No combined standard uncertainty or coverage factor is numerically asserted without measurements; report such quantities as not estimated instead of inventing a precision claim.

## 8. Deterministic exploration selection and frozen gates

### 8.1 Hard-cell eligibility and exact ranking

For each of the 12 width/family cells, use **only exploratory validation, timing and status records**. A final-quality pass here means all three final validation NMSEs are at most 0.01 and finite.

The update interval is a point for an observed event, and extends strictly above 6,000 for administrative censoring. Let the baseline's median lower bound be the median of these lower endpoints. For a numerical/incomplete record without a valid event, use an uninformative lower endpoint of zero for selection, with its original failure status retained; it is not counted as an administrative censor.

A cell is eligible only if every condition holds:

1. A2 has an observed first hit and final validation-quality pass in all three seeds.
2. Both A0 and A4 have median first-hit-update lower bounds at least **2,000**.
3. Against each baseline separately, A2 has at least **two of three certified cheaper pairs**.
4. Against each baseline separately, the median conservative paired-ratio upper bound is at most **0.70**.

Rank eligible cells lexicographically:

1. Larger minimum of the A0 and A4 administrative-censor counts.
2. Larger sum of those censor counts.
3. Larger minimum of the A0 and A4 median first-hit-update lower bounds.
4. Smaller maximum of the two median paired-ratio upper bounds.
5. Smaller width N.
6. Fixed family order: polynomial, nonpolynomial, recurrent, mixed.

Save the complete candidate table and ranking key. Choose its first row, at most one width and one family. If the table is empty, record **exploratory gate FAIL**. Do not choose an ineligible “promising” runner-up. A failed exploratory gate allows only a separately specified bounded diagnostic; it does not authorize an unqualified Phase 2.

No exploratory p-value is confirmatory after this selection. A successful fresh-seed stage supports only the selected width/family, not all four families or all widths.

### 8.2 Intermediate and major decisions

All comparisons retain A0,A1,A2,A3,A4. The primary gate is the conjunction of the requirements against **both** A0 and A4. Final quality uses the held-out final-checkpoint test, with all three NMSEs finite and at most 0.01.

| Requirement | Fresh 8-seed stage | Fresh 20-seed stage |
|---|---:|---:|
| Median conservative paired CPU-ratio upper bound against each A0/A4 | At most 0.70 | At most 0.70 |
| Certified cheaper pairs against each A0/A4 | At least 6/8 | At least 16/20 |
| A2 final test-quality successes | At least 7/8 | At least 18/20 |
| Reliability safeguard | A2 success count not below A0 or A4 | A2 success count not below A0 or A4 |
| Unknown/nonfinite handling | No free wins; preserve statuses and bounds | Same |

The 30%, 6/8 and 16/20 criteria are the user's accepted practical gates and must remain unchanged. For context only, under an independent fair-sign null, the exact one-sided upper-tail probabilities at the minimum win counts are

\[
p_{\text{8,6}}=\frac{28+8+1}{256}=0.14453125,\qquad
p_{\text{20,16}}=\frac{4845+1140+190+20+1}{1048576}
=0.005908966\ldots.
\]

The 8-seed win-count requirement by itself is not a conventional 5% statistical-significance test. Do not “repair” that fact by changing 6 to 7 after outcomes. These p-values are descriptive and do not test the 30% median-margin criterion, final-quality criterion, or a multi-comparator global claim.

**PASS:** all numerical/protocol preflight gates hold and every applicable cost, improvement and quality condition above holds.

**FAIL:** complete valid records show a required condition does not hold. The failed gate is retained even if later diagnostic work is undertaken.

**UNCERTAIN:** missing/corrupt evidence, an unresumed infrastructure interruption, or unresolved numerical-verification/measurement incompatibility prevents a valid determination. Censoring alone is not automatically UNCERTAIN: conservative bounds can either certify PASS or fail the predeclared progression criterion. Neither FAIL nor UNCERTAIN permits unqualified advancement.

The maximum directly planned learning count is 180 + 40 + 100 = 320 when both later stages are entered, before any separately declared diagnostics. Count every actual learning attempt in the 2,000-run ledger; a restart is not free. A pre-outcome no-learning tensor benchmark is not a task-learning run, but its compute remains in the study-cost ledger.

## 9. Phase 0 gates and bounded failure handling

Before any task learning, independently verify original-core agreement; basis values and first derivatives including support and piecewise joins; zero-origin behavior; shared and per-neuron complete BPTT gradients; correct input-once and fixed readout; legal hidden-neuron permutation equivalence with inputs/readout fixed; A3 coefficient immutability and exclusion from optimizer state/update; and no alteration of original arc/core.py.

Check numerical tolerances in FP64 at both generic inputs and the specified joins. “Permutation equivariance” requires permuting the A2/A3 coefficient rows with their neurons; leaving their coefficients in place is a different network. Passing coefficient finite differences alone does not verify recurrent W gradients or time indexing.

The nine raw splines are independent: order them by increasing left support endpoint. On the interval between the first and second endpoints, only the first spline is nonzero, so its coefficient in a zero linear combination must vanish. On the next such interval, the already-eliminated earlier spline contributes nothing and only the next unevaluated spline can contribute; its coefficient must vanish. Repeating through the ordered supports eliminates every coefficient. The anchored eight-function basis is then independent: any zero combination would give a zero combination of these nine raw splines, with coefficients on the eight noncentral functions unchanged. Those eight coefficients must therefore vanish. Anchoring forces value zero at the origin but does not force derivative zero there. Do not claim unchanged local linearization after coefficients learn.

At a failed gate, preserve the exact first failure and its original thresholds before any correction. A software fix invalidates affected numerical certificates and requires revalidation; it does not erase failed artifacts. A scientific change to tasks, initialization, budget or targets becomes a new preregistered diagnostic/study version.

A bounded diagnostic must specify its question, methods/cells, seeds, update cap, maximum number of learning attempts and decision rule **before** launch. This audit does not silently allocate an additional diagnostic campaign or choose a rescue from later outcomes.

## 10. H / T / D / C / U and transfer of the result

| Item | Preregistered interpretation |
|---|---|
| H: falsifiable hypothesis | In the selected width/family, A2 meets the fixed practical CPU-cost, paired-improvement and final-quality gates against both A0 and A4 under the recorded NumPy CPU implementation. |
| T: minimum test | 180 exploratory runs after Phase 0; one selected cell only; all five methods on eight fresh model seeds; twenty further fresh seeds only if the intermediate gate passes. No optional success-based early exit from a stage. |
| D: decision | Section 8's exact PASS/FAIL/UNCERTAIN conditions. Report every output and every seed, plus all censored and numerical-failure records. |
| C: alternatives / failure modes | Benefit may be shared-shape learning rather than neuron specificity; extra parameters rather than adaptive structure; initial random heterogeneity; optimizer/clipping geometry; implementation overhead; or selection noise. Narrow success need not transfer to other tasks. |
| U: uncertainty | Shared-dataset conditioning, finite seed count, discrete checking, CPU timing drift, heterogeneity of implementations, censoring, and final-only test evaluation. Combined timing uncertainty is not estimated until measurements exist; no unsupported coverage factor is assigned. |

Three relevant transfers are:

- **Numerical analysis:** independent derivative and zero-origin verification separate a solver bug from a learning failure.
- **Experimental design and survival analysis:** blocked randomness, fresh confirmation and censor-aware bounds prevent favorable-seed selection and fabricated completion times.
- **Computer architecture and systems measurement:** full activation/optimizer/diagnostic costs distinguish fewer updates from lower realized compute expenditure.

Control/dynamical-systems reasoning provides a fourth connection: the teacher recurrence has a proved invariant amplitude interval, while learned network stability remains a separate measured property.

**Question for the next research decision:** if A2 passes against A0/A4 but does not beat A1, what additional observation would justify claiming that neuron-specific adaptation is necessary rather than shared activation learning being sufficient?

## 11. Sources and ERROR CHECK

- **[S1] Python Software Foundation, time module.** Primary documentation for process_time and perf_counter: https://docs.python.org/3/library/time.html#time.process_time . Process CPU includes user/system CPU and excludes sleep/wait; wall time must be retained separately.
- **[S2] Kaplan, E. L.; Meier, P. (1958).** Nonparametric Estimation from Incomplete Observations. Journal of the American Statistical Association 53, 457–481. DOI: https://doi.org/10.1080/01621459.1958.10501452 . Used only as background for incomplete event-time observations, not as automatic justification of independent CPU censoring.
- **[S3] Royston, P.; Parmar, M. K. B. (2013).** Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome. BMC Medical Research Methodology 13, 152. DOI: https://doi.org/10.1186/1471-2288-13-152 . A restricted mean has an explicitly bounded horizon and differs from the unrestricted event-time mean.

**ERROR CHECK**

- No learning outcome or benchmark result is asserted by this audit.
- Final family targets include absolute value; the earlier tanh proposal is not part of the frozen suite.
- Internal times 2,4,6 map to output indices 1,3,5.
- All target amplitudes and zero-origin conditions were checked algebraically; learnability is left empirical.
- A4 widths 18/32/60 and parameter totals, including the 448/896 arithmetic, were checked explicitly.
- Censor endpoints are retained as bounds, never mislabeled event times.
- Primary accepted gates remain 30%, 6/8, and 16/20; descriptive p-values do not replace them.
- Exact-weight pairing is claimed only where W shapes and realizations match; A4 is a seed-block comparison.
- Frozen A3 coefficients still incur basis and derivative costs; A3's initial-function confound is explicit.
- The limited interpretation of first-hit cost with final-only testing is retained.
- Output and cost ratios are dimensionless; CPU/wall costs are in seconds; operation counts are not timing claims.

# Scaling, path candidates, and local expressivity (2026-12-15)

The architecture in [architecture.md](../docs/architecture.md) is unchanged. This supplement consolidates the latest mathematical results; it does not claim that learned subcircuits are shared or that useful computation scales superlinearly.

## 1. Definitions and assumptions

All quantities below are dimensionless (SI dimension 1). Counts are integers.

| Symbol | Definition and domain | Type |
|---|---|---|
| N | State width, integer at least 14 | scalar |
| P | N² independently trainable matrix entries | scalar |
| W | Shared N×N real weight matrix | matrix |
| T | Positive integer horizon | scalar |
| d | Number of independent input coordinates, 1≤d≤N−2 | scalar |
| E | Fixed N×d input embedding, EᵀE=I, using coordinates disjoint from the readout | matrix |
| x, h_t | Raw d-vector, N-vector internal state | vectors |
| r | Fixed unit readout vector (+1/√2 at index12, −1/√2 at index13, zero elsewhere) | vector |
| φ | Fixed scalar activation applied elementwise; φ(0)=0 and φ′(0)=1 | function |
| o_t | rᵀh_t | scalar |
| c_t | Input derivative of o_t at the origin | 1×d row vector |

The recurrence is h₀=Ex, h_(t+1)=φ(Wh_t), with no bias or further input. Unless stated otherwise, mathematical results use exact real arithmetic and finite weights.

## 2. Graph walks and the limits of path counting

For a dense directed N-node graph including self-loops, fix a start and end node. A length-T walk has T−1 intermediate node positions. Every position has N choices, independently as a combinatorial enumeration. Thus

$$
H=N^{T-1}=P^{(T-1)/2}.
$$

Fix a particular contiguous k-edge subwalk, k≥1, and its position strictly inside the full walk (both ends of the subwalk are intermediate positions, T≥k+2). It fixes k+1 node positions. The number H_k of walks that contain this fixed subwalk at that position is

$$
H_k=N^{T-k-2},\qquad \frac{H_k}{H}=N^{-(k+1)}.
$$

Both H and H_k are counts of walks, allowing repeated nodes and edges, not counts of independent parameters or different functional subcircuits. For fixed T and k, widening increases the absolute number of candidates containing a fixed interior subwalk when T>k+2, but decreases their fraction. No claim about the learned probability of reusing it follows. The recurrence is nonlinear and cannot be identified with an independent sum of graph walks.

## 3. Exact first-order coefficient capacity

**Theorem.** For 1≤T≤N under the assumptions in Section 1, the maximum local dimension of the set of stacked first-order output coefficients (c₁,…,c_T) is exactly dT. In particular, at d=N−2 and T=N it is N(N−2)=P−2√P.

**Proof.** At x=0 all states are zero because φ(0)=0. The derivative of elementwise φ at the zero vector is the identity. The chain rule therefore gives D_x h_(t+1)(0)=W D_x h_t(0). The initial derivative is E. Induction yields D_x h_t(0)=W^tE and hence c_t=rᵀW^tE.

Complete the row rᵀ to an orthonormal row basis v₀⁰=rᵀ,v₁⁰,…,v_(N−1)⁰, and set v_N⁰=v₀⁰. Let c_t⁰=v_t⁰E. Specify arbitrary row vectors c₁,…,c_T in a sufficiently small neighborhood of these reference coefficients, and set c_t=c_t⁰ for the remaining times through N. Keep v₀=rᵀ and define, for t=1,…,N,

$$
v_t=v_t^0+(c_t-c_t^0)E^\top.
$$

Since EᵀE=I, v_tE=c_t. Form the N×N matrices V with rows v₀,…,v_(N−1), and V′ with rows v₁,…,v_N. At the reference coefficients, V is orthogonal and hence invertible. By continuity of determinant, V remains invertible on a sufficiently small open neighborhood. Define

$$
W=V^{-1}V'.
$$

Then VW=V′, so v_(t−1)W=v_t for every t=1,…,N. Starting from v₀=rᵀ and applying induction proves rᵀW^t=v_t. Consequently rᵀW^tE=v_tE=c_t, simultaneously for all desired t. This is a smooth local right inverse of the coefficient map, so its derivative is surjective at the reference point as well. Every coefficient vector in an open subset of R^(dT) is attainable. The coefficient space has only dT coordinates, giving the matching upper bound. QED.

The proof applies to T=N because v_N is allowed to differ from v₀ away from the reference. It does not require W to stay orthogonal. Dimensions match: W^tE is N×d, rᵀW^tE is 1×d. The ratio for d=N−2,T=N is

$$
\frac{N(N-2)}{P}=1-\frac{2}{N}\longrightarrow 1.
$$

This ratio is the attainable dimension of this particular coefficient map divided by parameter count, not the fraction of nonzero weights, empirical parameter utilization, functional sharing, or arbitrary nonlinear output capacity. Input dimension and horizon both grow in this limit. With d,T fixed, the ratio instead decreases as width grows. For T>N this theorem makes no claim of attaining dT; a finite-dimensional shared recurrence imposes additional relations.

### Reproduction

[check_scaling.py](check_scaling.py) independently checks the construction in FP64 with the actual fixed readout, fixed disjoint input-coordinate embedding, T=N and d=N−2, seed20261215. [scaling_check.csv](scaling_check.csv) records the new publication-time check for N=14,28,56,112,224; maximum coefficient error 5.4401e−15. This is numerical validation of the algebraic construction, not a new training experiment. A passing check is not the proof.

## 4. Exact pure-power depth versus acquisition

The [analytic-difficulty study](../research/analytic_difficulty/README.md) proves the exact minimum horizon for y=u^q/√2 with q=2^j, j a positive integer, u=a/0.9, scalar a in [−0.9,0.9]. These symbols are dimensionless real scalars except integer j,q.

At the input origin all preactivations vanish; by continuity and finite horizon the recurrence uses the central quadratic branch on a neighborhood. The degree of h_(T−1) is at most 2^(T−1) by induction (linear maps preserve the upper bound, squaring doubles it). Write z₊ and z₋ for the two final preactivations. The output factorizes there:

$$
\sqrt2 o_T=(z_+-z_-)\left(1+\frac{z_++z_-}{2}\right).
$$

The second factor has constant coefficient 1. The first nonzero exponent of a nonzero product with this factor is the first nonzero exponent of the first factor. Exact equality to u^q requires that exponent to be q. Since the degree of the first factor is at most 2^(T−1), q≤2^(T−1). Therefore T≥j+1. For attainment, the six-edge paired construction in [expressivity.md](expressivity.md) initializes the difference to u and squares it at every subsequent step. Its preactivations remain in [−1/2,1/2], giving exact T=j+1. The six entries are a sufficient witness, not a minimal edge count. This is an exact-expression result, not a finite-error lower bound.

In the fixed T=5, peak-matched terminal-only experiments, 14-state students' first observed validation NMSE≤.01 median update counts were 250, 2000, 8000, >16000 for powers 2,4,8,16. With 56 states they were 125,2000,6000,>16000 (three seeds per cell). A different two-edge degree witness attained high germ degree without the same acquisition difficulty. Consequently exact depth, degree, target shape, numerical conditioning and finite-budget acquisition are not interchangeable.

## 5. Local preservation of old outputs

All symbols are dimensionless. Let w∈R^P be vectorized W, A(w) the vector of existing outputs on a specified finite probe, J_A its real Jacobian, and r_A=rank(J_A). Let U be a P×r_A orthonormal column basis for the row space of J_A. I is the P×P identity, Π=I−UUᵀ the orthogonal projection onto ker J_A, g a nonzero P-vector of a new loss gradient, ε>0 a scalar step size, and δ=−εΠg a P-vector update.

Rank-nullity gives dim ker J_A=P−r_A. For the update δ, J_Aδ=0, while the first-order change of the new loss is

$$
g^\top\delta=-\epsilon g^\top\Pi g=-\epsilon\|\Pi g\|^2.
$$

The last equality follows from Π=Πᵀ=Π². Thus the old finite probe is preserved only to first order; the new loss has a nonpositive first-order change. If Πg=0 this direction does not improve the new loss. There is no guarantee of finite-step preservation or global improvement.

Define the squared surviving gradient fraction R=||Πg||²/||g||²∈[0,1]. **Conditional model:** if the normalized gradient direction is isotropic relative to a fixed J_A, its expected outer product is I/P. To see this, orthogonal invariance makes all diagonal entries equal and off-diagonal entries zero (sign-flip symmetry); trace is 1, so each diagonal is 1/P. Hence

$$
\mathbb E[R]=\frac{\operatorname{tr}\Pi}{P}
=1-\frac{r_A}{P}.
$$

For fixed r_A, the lost expected fraction falls as 1/N². If the independent constraint count increases proportionally to P or gradients align with the constrained directions, this conclusion changes. Isotropy has not been established for ARC. This is a geometric diagnostic, not a mandated optimizer or an imposed internal module.

## 6. Conditional functional sharing and inference cost

For K≥1 functions sharing exactly s≥0 nonzero entries, each with b≥0 distinct private entries (s+b>0), assume a compatible joint realization exists, with no additional routing or timing overhead and no other overlap. K,s,b are dimensionless counts; let P_sep and P_share be the separate and shared nonzero counts. Then P_sep=K(s+b) and P_share=s+Kb. The nonzero-entry savings fraction S∈[0,1] is

$$
S=1-\frac{P_{\rm share}}{P_{\rm sep}}
=\frac{s}{s+b}\left(1-\frac1K\right).
$$

This is conditional accounting, not proof that learning constructs such a compatible realization or that S increases with N. It compares nonzero entries, not dense parameter storage or execution. A dense N×N ARC still performs N² MAC per state update, even if an exact mathematical witness has six nonzero entries.

For D≥0 preparatory updates and L≥1 consecutive useful scalar outputs at one per update, the primary inference MAC count C is N²(D+L); mean per output C/L=N²(1+D/L). D,L,C are dimensionless counts. This amortizes preparation for fixed D and attainable output quality. It does not prove superiority over a well-implemented direct or recurrent predictor, nor over Transformer inference with its own cache. See [amortization measurements](../research/amortization/README.md).

## 7. Evidence boundary and next steps

Exact: path counts for the specified graphs and placements; the first-order coefficient theorem; pure-power minimum horizon under the stated assumptions; rank-nullity and conditional projection/sharing formulas. Observed: width may reduce optimizer updates, but total training MAC need not decrease. Open: learned functional overlap, acquisition of new combinations without old-function damage, useful capacity per parameter under finite precision, and quality-matched inference advantage. Avoid interpreting a large set of possible walks as independent learned computation, or choosing rank in place of conditioning and acquisition.

ERROR CHECK: all products have compatible dimensions and all numerical quantities are dimensionless; the proof does not rely on the FP64 experiment. No change to the recurrent core or reward optimizer accompanies this supplement.


## 8. Nonlinear follow-up (2026-12-15)

The [nonlinear coefficient and reuse study](../research/nonlinear_reuse/README.md) extends the first-order construction to full terminal linear/quadratic coefficient freedom in two updates, gives a general multi-time Hessian dimension bound, and supplies exact finite-field witnesses attaining the full parameter count at N=14,16,28 through four observation times. It also derives the dimension and compatibility restrictions of shared quadratic-feature families. The full proofs are in [THEORY.md](../research/nonlinear_reuse/THEORY.md), [JET_RANK.md](../research/nonlinear_reuse/JET_RANK.md), and [SHARING.md](../research/nonlinear_reuse/SHARING.md). These are local coefficient results; the separate 233 learning segments do not establish autonomous sharing-rate scaling or Transformer efficiency. No original claim or architecture is removed by this addendum.

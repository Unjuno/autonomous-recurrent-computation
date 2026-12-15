# ARC: scaling audit and a constructive second-order capacity theorem

Research date: 2026-12-15 (Asia/Tokyo). Complete proofs for the nonlinear-reuse study. Learning results are reported separately in README.md.

## 1. Sources actually inspected

The following files were fetched through the GitHub connector at the exact requested commit, `d88c382a0592202f9cce76b9206348d219532017`:

- [theory/scaling.md](https://github.com/Unjuno/autonomous-recurrent-computation/blob/d88c382a0592202f9cce76b9206348d219532017/theory/scaling.md), blob `76c66d08c9c6e8a5174739bc08c80e55252a6478`.
- [theory/expressivity.md](https://github.com/Unjuno/autonomous-recurrent-computation/blob/d88c382a0592202f9cce76b9206348d219532017/theory/expressivity.md), blob `443afe6fe481d27f9d27330b8e7bbab130739cce`.
- [docs/architecture.md](https://github.com/Unjuno/autonomous-recurrent-computation/blob/d88c382a0592202f9cce76b9206348d219532017/docs/architecture.md), blob `86bd92409dd18d08e071e1073a13912695cb499a`.

This proof audit uses the exact repository files. The full study separately verified three original ZIP checksums; it does not claim a replay of all historical training.

## 2. Notation

Every numeric symbol has SI unit 1 (dimensionless). Time indices count updates rather than physical seconds.

| Symbol | Meaning / definition | Domain and assumptions | Type | SI |
|---|---|---|---|---|
| N, P | Width and dense trainable parameter count, P=N² | N≥14 | integers | 1 |
| d | Input dimension | 1≤d≤N−2 | integer | 1 |
| T,t,s | Horizon, update index, summation index | T finite; 0≤t≤T; 1≤s≤t | integers | 1 |
| x | Raw input | A neighborhood of 0 in R^d | vector | 1 |
| E | Fixed coordinate input embedding | R^(N×d), EᵀE=I, disjoint from ports 12,13 | matrix | 1 |
| h_t | State, h_0=Ex | R^N | vector | 1 |
| W | Shared finite real weight matrix | R^(N×N) | matrix | 1 |
| r | Fixed differential readout | +1/√2 at 12, −1/√2 at 13 | vector | 1 |
| φ | Specified bounded activation | Its central branch is z+z²/2 | scalar function | 1 |
| o_t | rᵀh_t | Real scalar | scalar | 1 |
| c_t | Input gradient of o_t at 0, as a column | R^d | vector | 1 |
| H_t | Input Hessian of o_t at 0 | Sym_d | symmetric matrix | 1 |
| A_t | Input derivative of h_t at 0, W^tE | R^(N×d) | matrix | 1 |
| B_{t,i} | Hessian of state coordinate i at 0 | Sym_d | symmetric matrix | 1 |
| q | Maximum degree retained in a Taylor jet, or pure-power degree where stated | Positive integer | integer | 1 |
| M_q | Number of nonconstant monomials up to degree q, binom(d+q,q)−1 | Positive integer | integer | 1 |
| F_{T,q} | Map from W to coefficients of outputs 1,…,T through degree q | R^(N²)→R^(T M_q) | polynomial map | 1 |
| h_t^[k] | Homogeneous degree-k part of the local polynomial state | Vector-valued homogeneous polynomial | vector function | 1 |
| ⊙, diag | Elementwise product; diagonal matrix with supplied vector on diagonal | Compatible dimensions | operators | 1 |
| A,b | Constructive internal block and output coefficients | A∈R^(d×d), b∈R^d | matrix, vector | 1 |
| 1_d, I_d | All-ones vector and identity matrix | R^d, R^(d×d) | vector, matrix | 1 |
| ΔA, Δb | Parameter perturbations in the witness family | Sym_d and R^d in the local proof | matrix, vector | 1 |
| u,V | Desired scaled coefficient perturbations, Δc/√2 and ΔH/√2 | R^d and Sym_d | vector, matrix | 1 |
| m,S,L | Pure-quadratic construction: m=d+1, SᵀS=I and Sᵀ1_m=0, L a factor | S∈R^(m×d), L∈R^(d×d) | integer, matrices | 1 |

## 3. Audit of the current theory

**Verified mathematical result:** The first-order dT theorem in `scaling.md` is correct under its stated assumptions. The smooth local right inverse is valid at T=N as well: the terminal row v_N is allowed to move independently of the fixed initial row v_0. The construction does not impose orthogonality of the perturbed W. The dimension-to-parameter ratio approaching one requires both input dimension and horizon to grow with width. It is not a theorem at fixed input dimension and fixed horizon.

**Verified mathematical result:** The graph-walk formulas are correct because the specified interior subwalk fixes exactly k+1 of the T−1 intermediate vertex positions. Repeated nodes/edges are permitted. These are counts of candidate walks, not dimensions of a family of independently adjustable computations.

**Verified mathematical result:** The minimum pure-power horizon proof is valid. At the origin, all preactivations vanish. Finite horizon and finite weights imply a neighborhood where the activation is central. The final output factors as the preactivation difference times a polynomial whose constant coefficient is one. Multiplication by that factor cannot alter the first nonzero degree. The preactivation difference has degree at most 2^(T−1). Consequently a nonzero pure monomial of degree q requires q≤2^(T−1), giving T≥1+ceil(log₂q). The supplied repeated-squaring witness attains the bound when q is a power of two. This is not an approximation lower bound.

**Verified mathematical result:** Rank-nullity, the conditional isotropic projection expectation, and the conditional nonzero-entry sharing arithmetic are correct. Their stated assumptions are essential. In particular, a sparse witness does not reduce the cost of a dense implementation.

**Additional precision:** The specified activation is globally C1 but need not be globally C2. All higher-order Taylor arguments here are local to the origin, where the activation is exactly polynomial; global C2 regularity is not being assumed.

## 4. Exact nonlinear coefficient propagation

### 4.1 Full homogeneous recurrence

For a finite horizon there is an input neighborhood in which the activation is central. Expand the state into homogeneous components. There is no constant component because the initial input is linear and φ(0)=0. Multiplication by W preserves degree. The central activation adds one half the componentwise square. Therefore, for every positive k,

$$
h_{t+1}^{[k]}=W h_t^{[k]}+
\frac12\sum_{a=1}^{k-1}
(W h_t^{[a]})\odot(W h_t^{[k-a]}).
$$

The initial condition is h_0^[1]=Ex and h_0^[k]=0 for k>1. The sum is empty for k=1. This identity follows by multiplying the finite polynomial expansion and collecting all pairs whose degrees sum to k, so it introduces no approximation. It gives a coefficient-level implementation independent of automatic differentiation. Degrees larger than 2^t vanish at time t.

### 4.2 Hessian recurrence and closed form

At the origin the first derivative of φ is one and its second derivative is one. The chain rule gives

$$
A_{t+1}=WA_t,\qquad A_0=E,
$$

so induction gives A_t=W^tE. For each state coordinate i, the second-order chain rule gives

$$
B_{t+1,i}=
\sum_j W_{ij} B_{t,j}
+(A_{t+1})_{i,:}^{\top}(A_{t+1})_{i,:},
\qquad B_{0,i}=0.
$$

An injection of curvature at update s is propagated linearly through the remaining t−s updates. Multiplying the recurrence repeatedly and then applying r gives

$$
\boxed{
H_t=\sum_{s=1}^{t}
A_s^{\top}\operatorname{diag}\bigl((W^{t-s})^{\top}r\bigr)A_s.
}
$$

To verify the unrolling without an omitted step, the claim is true at t=1 directly from the recurrence. Suppose the state Hessians after t steps equal the sum of injections at s=1,…,t propagated by W^(t−s). Multiplying them once by W changes those powers to W^(t+1−s), and the new outer-product term appends the s=t+1 injection. This proves the state formula by induction; multiplying by r yields the boxed formula.

Each summand is a weighted Gram matrix. Its feature directions, weights, and across-time repetitions depend on the same W. They are not free coefficients indexed by walks.

**Shape/unit check:** A_s is N×d, diag is N×N, and the product is d×d. Every factor is dimensionless. H_t is symmetric, as a Hessian must be.

## 5. General independent-dimension upper bound

The homogeneous recurrence shows that every retained coefficient is a polynomial in the N² matrix entries. Thus F_{T,q} is a smooth polynomial map. Its derivative has T M_q rows and N² columns. Rank cannot exceed either count:

$$
\boxed{\operatorname{rank}D F_{T,q}(W)
\le \min\{N^2,T[\binom{d+q}{q}-1]\}.}
$$

The same bound applies to any local smoothly adjustable family of those coefficients: its tangent image lies in this derivative image. More generally, the image of a polynomial map cannot have algebraic/semialgebraic dimension greater than its source dimension. If “useful expression” is defined as the dimension of independently adjustable finite coefficients, superlinear growth in the number of trainable parameters is therefore impossible. This does **not** prohibit an exponential number of algebraically linked outputs, reusable compositions, a larger numerically resolved fraction of directions, or cheaper acquisition of a related task.

## 6. A sharp one-step obstruction

Let a and b temporarily denote the two input-row vectors of the positive and negative final port at one update. Define c=(a−b)/√2 and s=(a+b)/2. Then exact central-branch expansion gives

$$
o_1(x)=c^{\top}x+(c^{\top}x)(s^{\top}x),
\qquad H_1=cs^{\top}+sc^{\top}.
$$

Here a,b,c,s are real d-vectors of SI unit 1. The linear coefficient and Hessian are linked. In particular, zero linear coefficient forces zero quadratic coefficient; a nonzero pure quadratic is impossible at one step. The Hessian rank is at most two.

At c≠0, the coefficient map from (c,s) has differential of rank exactly 2d. Indeed, a zero differential first requires Δc=0 from the linear output. The quadratic differential then requires cΔsᵀ+Δscᵀ=0. Multiplying by c and decomposing Δs into components parallel and orthogonal to c shows both components vanish. Conversely, the map uses only 2d parameters, proving the upper bound. For d=1 this already equals the whole two-coefficient ambient space; for d>1 it does not.

## 7. New constructive theorem: full terminal quadratic freedom in two steps

### 7.1 Statement

**Proved here.** For a fixed coordinate embedding with d≤N−2, the maximum local dimension of the terminal first and second input coefficients at T=2 is

$$
\boxed{d+\frac{d(d+1)}2=\frac{d(d+3)}2.}
$$

This is the full ambient dimension. Moreover, there is a family that realizes an open set of complete degree-at-most-two terminal polynomials, not merely those coefficients with uncontrolled higher terms. The nonlinear coefficients remain independently adjustable with the terminal linear coefficient fixed locally.

### 7.2 ARC witness

Use d non-port coordinates for both the raw input and internal calculation. Set their incoming block from these d coordinates to A. Set the two output rows on these d coordinates to bᵀ and −bᵀ. Set every other entry to zero. Thus no output feeds back into this particular witness, but the same W is used in both updates. All of these zeros are for an existence proof, not a training mask.

At the first step the d internal coordinates equal φ(Ax). At the second step the output preactivations are bᵀφ(Ax) and its negative. On a sufficiently small neighborhood of the origin the exact sign-pair identity gives

$$
o_2(x)=\sqrt2\,b^{\top}\phi(Ax)
=\sqrt2\,b^{\top}Ax+
\frac1{\sqrt2}x^{\top}A^{\top}\operatorname{diag}(b)Ax.
$$

Consequently,

$$
c_2=\sqrt2 A^{\top}b,\qquad
H_2=\sqrt2 A^{\top}\operatorname{diag}(b)A.
$$

The output has no higher degree terms. Finiteness of A,b and continuity guarantee the needed neighborhood. A single common neighborhood can be selected for all matrices in a sufficiently small compact neighborhood of the reference construction.

### 7.3 Explicit surjective differential

Choose the reference A=I_d and b=1_d. Restrict A to symmetric matrices in a neighborhood of I; this is a parameterized witness subfamily of dimension d(d+1)/2+d. Linearizing the displayed coefficient formulas gives

$$
\frac{\Delta c_2}{\sqrt2}=(\Delta A)^{\top}1_d+\Delta b,
$$

$$
\frac{\Delta H_2}{\sqrt2}=(\Delta A)^{\top}+\Delta A+
\operatorname{diag}(\Delta b).
$$

For arbitrary requested u∈R^d and V∈Sym_d, define

$$
\Delta b=2u-V1_d,\qquad
\Delta A=\frac12[V-\operatorname{diag}(\Delta b)].
$$

This ΔA is symmetric. Direct substitution gives

$$
(\Delta A)^{\top}1_d+\Delta b
=\frac12V1_d+\frac12\Delta b=u,
$$

$$
(\Delta A)^{\top}+\Delta A+
\operatorname{diag}(\Delta b)=V.
$$

Hence the differential maps onto every first-plus-second coefficient perturbation. Its domain and target dimensions are equal in the symmetric subfamily, so the differential is invertible. The inverse function theorem gives a local smooth inverse and an open set of exactly realized terminal quadratic polynomials. The target space itself has only d+d(d+1)/2 coordinates, so the lower and upper bounds agree. Setting u=0 shows all Hessian directions can vary while holding the terminal linear coefficient fixed; the local inverse upgrades this differential statement to a local exact coefficient-level construction. This completes the proof.

**Shape/unit check:** Aᵀb is a d-vector; Aᵀdiag(b)A is d×d and symmetric; all factors have SI unit 1. This is a coefficient-space proof; it is not a claim about the condition number in an arbitrarily chosen norm or about finite-data task learning.

### 7.4 Width scaling and what it does not imply

With d=N−2,

$$
\frac{d(d+3)}2=\frac{N^2-N-2}{2},\qquad
\frac{d(d+3)}{2N^2}\longrightarrow\frac12.
$$

| N | d | Independent terminal linear+quadratic coefficients | Dense parameters |
|---:|---:|---:|---:|
| 14 | 12 | 90 | 196 |
| 28 | 26 | 377 | 784 |
| 56 | 54 | 1539 | 3136 |
| 112 | 110 | 6215 | 12544 |
| 224 | 222 | 24975 | 50176 |

This is quadratic scaling in width and linear scaling in parameter count. At fixed d the quadratic coefficient capacity is already saturated once N≥d+2; widening cannot increase this particular dimension further. A fixed-two-input task cannot use this theorem to claim that wider models have a larger terminal quadratic coefficient space. Observed improvements there must involve optimization, conditioning, dynamics, higher-order terms, or other mechanisms.

The witness also exposes a useful caution: at A=I,b=1 the output preactivation is a sum over d inputs. The radius of a guaranteed central box can shrink with d. Full algebraic rank on a shrinking input neighborhood is not a finite-precision, fixed-domain capacity guarantee. A normalized data domain, output scale, singular values, and acquisition budget must be reported separately.

## 8. Pure quadratic lower-bound family with one additional internal coordinate

For experiments that require zero linear terms, a simple sufficient construction uses m=d+1 internal coordinates and the two output coordinates. Thus it fits whenever N≥d+3. Let S have orthonormal columns spanning the subspace orthogonal to 1_m, and set the first-step internal input matrix to SL. Use output coefficients b=1_m and opposite output rows. Then

$$
o_2(x)=\sqrt2\,1_m^{\top}\phi(SLx)
=\frac1{\sqrt2}x^{\top}L^{\top}Lx,
$$

because 1_mᵀS=0 and SᵀS=I. For any positive-definite target Hessian H, choose a Cholesky factor with LᵀL=H/√2. The output is exactly xᵀHx/2. The positive-definite matrices form an open set in Sym_d, so this is a full d(d+1)/2-dimensional pure nonlinear family, not a low-rank family. This paragraph asserts a sufficient construction, not minimum width or universal representability of every indefinite Hessian at this width. Indefinite forms can always be represented by signed-pair spectral constructions at N≥2d+2.

## 9. Independent arithmetic checks performed in the algebraic audit

Environment available for the algebraic audit: NumPy 2.3.5, CPU FP64. PyTorch was not installed in the default `python` environment. No training was performed. The following are algebraic numerical checks, not benchmarks. CPU model, BLAS thread count, and clock were not measured for these tiny checks.

### 9.1 Explicit differential right inverse

Using NumPy seed 20261215, generate a random u and symmetric V independently at each dimension, form the explicit Δb,ΔA above, then substitute them into the two differential formulas.

| d | Max absolute linear residual | Max absolute Hessian residual |
|---:|---:|---:|
| 12 | 1.0547118733938987e−15 | 4.440892098500626e−16 |
| 26 | 1.5543122344752192e−15 | 8.881784197001252e−16 |
| 54 | 2.9837243786801082e−15 | 8.881784197001252e−16 |
| 110 | 5.329070518200751e−15 | 1.582067810090848e−15 |
| 222 | 1.3988810110276972e−14 | 1.7763568394002505e−15 |

### 9.2 Hessian closed form versus full polynomial multiplication

Reproduced by check_coefficients.py: use a random dense 14×14 W with independent Gaussian entries of standard deviation .07, seed 20261215; two input coordinates 0,1; readout ports 12,13. Independently propagate full bivariate polynomials by coefficient convolution under z+z²/2, without using the Hessian recurrence, then extract their second-order coefficients. Compare with the boxed matrix closed form.

| T | Full nonconstant monomial count retained | Max absolute Hessian difference |
|---:|---:|---:|
| 1 | 5 | 1.734723475976807e−18 |
| 2 | 14 | 2.168404344971009e−19 |
| 3 | 44 | 3.7947076036992655e−19 |
| 4 | 152 | 4.0657581468206416e−20 |

These residuals are compatible with FP64 rounding. They do not replace any proof, and a finite probe cannot establish a general theorem by itself.

## 10. H/T/D/C/U and implications for the learning study

- **H (proved expressivity statement):** Two steps permit locally independent variation of every terminal linear and quadratic coefficient under the stated coordinate count, even though one step has linked coefficients. The proof settles mathematical existence.
- **H (open empirical statement):** Wider dense random students acquire matched quadratic families in fewer updates and/or preserve existing functions better. This is separate and needs at least three exploratory seeds, then fresh confirmation seeds with criteria fixed in advance.
- **T:** Train all dense weights from random initialization, with the actual fixed activation and fixed readout. Use the analytic matrix only to generate feasible teachers. Include the same-input fixed-capacity condition and the expanding-input condition separately. Preserve initial/final weights, data, history, and uncensored failures.
- **D:** PASS for algebraic identities is proof plus a numerical implementation check; learning PASS must use a prespecified held-out quality threshold and budget. A nonzero numerical rank alone is not learning success. These algebraic checks alone imply no training conclusion.
- **C:** Greater width may only improve conditioning or optimization after coefficient dimension saturates. Shared teachers may be easier because of lower intrinsic target dimension rather than actual learned reuse. A smaller number of updates can still cost more dense MACs.
- **U:** Central-domain shrinkage, target amplitude, input distribution, Jacobian normalization, numerical rank threshold, seed variability, and right-censored acquisition times require explicit treatment. Empirical uncertainty was not estimated here because no stochastic learning ensemble was run.

## ERROR CHECK

The first-order and pure-power proofs in the source withstand inspection. The new second-order dimension theorem has an explicit differential inverse, correct √2 factors, and a matching ambient upper bound. The Hessian formula was checked against independently propagated full polynomial coefficients. The construction uses a shared W and the fixed output port, and only input coordinates are initialized. Sparse witness structure is not proposed as a trainable mask. The results establish local existence and independent coefficients; they do not establish learned sharing, transfer benefit, or Transformer efficiency.

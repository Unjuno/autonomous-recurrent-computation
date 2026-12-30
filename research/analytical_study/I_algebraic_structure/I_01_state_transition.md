# ARC-AN-I-01: State transition algebra
Status: PASS (analytic self-review, not independent review). Baseline: [architecture](../../../docs/architecture.md), snapshot 71e5a83c479715837c5d16877e846bfe01cb9b36; current main specification agrees. Existing expressivity theory inspected partially; no novelty claim.

## Definitions
All quantities dimensionless. N>=14 integer width, t>=0 integer time, h,x,a,b,v real N-vectors, W finite real N-by-N matrix, S=(-1,1)^N, z,y scalar pre/postactivation, i,j coordinate indices, Phi elementwise phi, F(h)=Phi(Wh), J its Jacobian, M_i=sum_j |W_ij|. F^t is t-fold composition.
phi(z)=-1+0.625/[1+0.8(-0.5-z)] for z<-0.5; z+z^2/2 for |z|<=0.5; 1-0.375/[1+4(z-0.5)] otherwise.
Derivatives respectively 0.5/[1+0.8(-0.5-z)]^2, 1+z, 1.5/[1+4(z-0.5)]^2. Values and derivatives agree at joins (-0.375,0.5) and (0.625,1.5). Hence phi is C1, strictly increasing, bijective R -> (-1,1) by endpoint limits and continuity.

## T1 Boundedness
Every coordinate lies strictly between -1 and 1 after one update; summing squares yields ||h_t||_2<sqrt(N) for t>=1. This excludes unbounded state amplitude, not gradient explosion or finite precision overflow.

## T2 Injectivity
F is injective iff W is nonsingular. F(a)=F(b) implies Wa=Wb by injectivity of Phi; invertibility implies a=b. Conversely singular W has nonzero v with Wv=0, so F(a+v)=F(a) although a+v != a. On S choose a=0 and scale v into S.

## T3 Surjectivity and inverse
Image F=Phi(im W); since Phi is bijective R^N -> S, F is onto S iff W is nonsingular. Never onto R^N. For nonsingular W, inverse is W^{-1} Phi^{-1}. Scalar inverse:
- -1<y<-0.375: 0.75-0.78125/(1+y)
- -0.375<=y<=0.625: -1+sqrt(1+2y)
- 0.625<y<1: 0.25+0.09375/(1-y).
Solve each rational branch for z; middle gives (z+1)^2=1+2y with z+1>0. Substitution gives y and joins give -0.5 and 0.5. Inverse function theorem gives C1 inverse since phi'>0. Thus nonsingular F is a C1 diffeomorphism R^N -> S.
For h in S, |(Wh)_i|<=M_i, hence phi(-M_i)<=F(h)_i<=phi(M_i). Bounds strictly inside (-1,1) for finite W, so F(S) is a proper subset of S even for nonsingular W. This alone does not imply per-step volume contraction or fixed-point convergence.

## T4 Jacobian rank
Chain rule gives J(h)=diag(phi'((Wh)_i)) W. Diagonal factor is invertible since all derivatives positive at finite inputs. Left multiplication by invertible matrix preserves rank, so rank J(h)=rank W everywhere. Determinant equals det W times product of positive derivatives, so orientation fixed by sign(det W) for nonsingular W.

## T5 Finite iteration
For t>=1, F^t injective iff W nonsingular. Composition of injective maps is injective by successive application; in singular case T2 collision persists under deterministic updates. Chain-rule product rank <=rank W, not necessarily equal; nonsingular case all factors invertible. Iterated inverse defined only on image, not arbitrary S.

## Interpretation and ablation
Exact state injectivity differs from finite-precision memory and fixed-readout observability. Singular W destroys kernel-direction information but may preserve task-relevant information on restricted input manifold. Full rank does not guarantee useful memory. No architecture change justified yet.
H: rank deficiency creates exact kernel-direction collisions; ill conditioning may impair practical recovery.
T: compare full-rank, rank-deficient and ill-conditioned matrices at matched width and controlled norm; construct kernel pairs; float64/float32; log singular values, collision distance, inverse recovery error and task loss. Five seeds proposed pilot, not power calculation.
D: exact collision is theorem; numerical agreement needs precision-dependent tolerance. Practical memory hypothesis uncertain until measured.
C: task manifold avoids kernel; saturation or conditioning dominates rank.
U: rounding, conditioning, saturation, input manifold, observability; no empirical uncertainty estimate without data.

## ERROR CHECK
Derivative signs, joins and inverse checked algebraically; dimensions consistent; singular and zero matrix cases covered; restricted-domain surjectivity distinguished. No numerical experiment or independent review. Architecture unchanged. Next I-02 activation function properties.

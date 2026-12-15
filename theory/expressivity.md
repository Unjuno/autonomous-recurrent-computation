# Expressivity: constructive results and bounds

**Assumptions:** the fixed architecture in [architecture.md](../docs/architecture.md); no constant input or bias unless explicitly indicated; all selected inputs start in separate coordinates from the readout. Polynomial statements apply to trajectories in the central activation interval, or locally around zero for a finite horizon.

## Notation

All numeric quantities below are dimensionless. $a,b\in[-1,1]$ are scalar inputs; $c=1/8$ is a construction scale; $D_t=\sqrt2\,o_t$ is the unnormalized difference of the readout states. $q_t,s_t$ are scalar preactivations of the positive output and internal pair. $P$ is an integer budget of independently adjustable weights (each nonzero entry counted separately), $T$ is a positive integer update budget, and $d$ is a positive integer input dimension. $K$ is a positive integer number of time-multiplexed series, $m$ a nonnegative integer exponent stage, and $j$ an integer index. The functions $\phi,W,h_t$ have the definitions in the architecture specification.

## 1. Sparse existence constructions

The reference implementation includes three exactly specified matrices, with all omitted weights zero. These are hand-constructed weights, not learned weights.

### Six edges: repeated squaring

Use the input coordinate 0 and output pair 12,13. The first two edges initialize the output pair with preactivations $a/2,-a/2$. Four recurrent edges send twice the sum of the pair to the positive output and its negative to the negative output. The input coordinate vanishes after the first update.

For every update, the paired preactivations are $q_t,-q_t$. Therefore

$$
D_t=2q_t,\quad q_1=a/2,\quad q_{t+1}=2q_t^2,
$$
$$
D_1=a,\qquad D_{t+1}=D_t^2,\qquad D_t=a^{2^{t-1}}.
$$

The induction is exact: the first difference equals $a$ and squaring the claimed expression produces the next expression. Since $|q_1|\le1/2$ and $2q_t^2\le1/2$ whenever $|q_t|\le1/2$, every preactivation in this pair stays in the central interval.

### Eight edges: two distinct arithmetic responses

Use the coordinate order (input A, input B, positive output, negative output). The active block of the matrix is

$$
W=c\begin{pmatrix}
1&0&0&0\\
0&1&0&0\\
1&1&-1&0\\
-1&-1&1&0
\end{pmatrix}.
$$

At time one the output preactivations are $\pm c(a+b)$ and $D_1=2c(a+b)$. At time two the positive preactivation is

$$
q_2=c[\phi(ca)+\phi(cb)-\phi(c(a+b))]
=-c^3ab.
$$

Expanding the central quadratic cancels the linear terms and the individual squares. The negative preactivation is $-q_2$, so $D_2=-2c^3ab$. The preactivations at these two steps have absolute values at most 1/2 for the stated input domain and scale. No external input or switching is required.

### Ten edges: two independent recurring series

Use coordinate order (A, U, positive output, negative output, B), with initial state $(a,0,0,0,b)^\top$. The active block is

$$
W=\begin{pmatrix}
0&0&2&2&1/2\\
0&0&-2&-2&-1/2\\
1/2&-1/2&0&0&0\\
-1/2&1/2&0&0&0\\
0&0&0&0&0
\end{pmatrix}.
$$

The first output preactivation is $q_1=a/2$ and the first internal pair preactivations are $\pm b/2$. Consequently $q_2=b/2$. After the first step the B coordinate vanishes. The output pair sends $s_{t+1}=2q_t^2$ to the internal pair, and the latter sends $q_{t+2}=s_{t+1}$ to the output pair. Hence $D_{t+2}=D_t^2$, and induction on each parity gives

$$
D_{2m+1}=a^{2^m},\qquad D_{2m+2}=b^{2^m}\quad(m\ge0).
$$

The same invariant bound on the preactivations as in the six-edge construction applies to both pairs. This is exact temporal multiplexing using the same shared weights and output port.

## 2. Degree and function count

Starting with linear input coordinates, the linear part of each update does not increase polynomial degree and the central activation at most doubles it. Induction gives $\deg(o_t)\le 2^t$. With separate input/output coordinates, one edge supports a nonzero output only at the first step. Two edges (input-to-output and output self-loop) achieve degree $2^T$ with small positive weights: the nonzero highest coefficient is squared at every update. Thus the maximum degree attained somewhere in the horizon is 2 for one edge and $2^T$ for a budget of at least two edges.

For $d$ input variables, at most $\binom{2^T+d}{d}-1$ nonconstant monomials can occur. This follows by counting nonnegative integer exponents with total degree at most $2^T$ and excluding the zero exponent vector. With $d+1$ edges, connect every input to the positive output and use a positive self-loop, with sufficiently small positive weights. The first output has all positive coefficients in degrees 1 and 2 of the input sum; a linear term plus its square gives positive coefficients of every degree from 1 to twice the prior degree. Multinomial expansion of the input sum proves the monomial bound is attained. For fixed $d$ it grows asymptotically as $2^{dT}/d!$.

The two-edge example also yields $T$ linearly independent output functions, since their highest degrees differ. The upper bound is $T$ because there are only $T$ scalar output times. These functions are linked by the same recurrence and do not constitute $T$ freely adjustable functions.

## 3. Independent adjustment is constrained

For $S$ fixed input examples, the map from the $P$ adjustable weights to the vector of $ST$ outputs has Jacobian of size $ST\times P$. Its rank is at most $\min(ST,P)$. The parameter-space dimension cannot grow merely by unfolding the same matrix in time. High degree, many monomials, and independent adjustability are different notions.

The rank bound is attained for sufficiently many input examples, state coordinates and updates by a chain of $P$ distinct nonzero edge weights: let $F_0(a)=a$ and $F_j(a)=\phi(w_jF_{j-1}(a))$ for $1\le j\le P$. In the central region, $Q_j=1+w_jF_{j-1}$ satisfies $F_j=(Q_j^2-1)/2$. Every derivative $\partial F_j/\partial w_i$ is divisible by the nonconstant polynomial $Q_j$, but $F_j$ is not. A linear relation among $F_j$ and these derivatives forces the coefficient of $F_j$ to vanish. Dividing the remaining relation by $Q_j$ gives a relation among $F_{j-1}$ and its derivatives. Repeating to the nonzero $F_0$ proves independence. A finite set of input evaluations with full rank exists (otherwise the function evaluation vectors would lie in a proper linear subspace).

This construction requires enough distinct coordinates and a horizon of at least $P$; the rank statement is not a claim for arbitrary fixed width and time budgets.

## 4. Generalizing temporal multiplexing

A sign-pair can transmit its difference unchanged with four edges (weights $\pm1/2$), or square the difference with four edges (weights $\pm2$ applied to the sum). Form a ring of $K$ pairs with one squaring transfer and $K-1$ identity transfers. For $K-1$ raw inputs initially located at distinct pair coordinates, place them before the identity transfers in output arrival order; a separate initial input coordinate supplies the remaining pair via two edges so that it reaches the output last in the first lap. Orient the squaring transfer out of the output pair, which is initially zero. Initial differences arriving in the first lap equal their raw inputs. Each subsequent lap squares the difference once, preserving the invariant bound for paired states.

This generalizes the six- and ten-edge examples and gives a sufficient construction with $4K+2$ edges and $2K+1$ coordinates, for $K$ independent input variables and the corresponding placement. For $K=1$, use the six-edge construction. With $T$ updates, the responses satisfy $D_{j+mK}=a_j^{2^m}$ for $1\le j\le K$ whenever the index is in the horizon. Thus $\lfloor(P-2)/4\rfloor$ is an achievable series count for $P\ge6$ when sufficient input dimensions and coordinates are available, not an optimal upper bound. For a fixed two-variable input this construction provides at most two independently initialized raw-input series. The experimental absolute IO indices may require zero padding up to width 14.

## 5. Effective numerical capacity and learning

The squaring examples make a critical limitation visible: when $|a|\le\rho<1$ (a positive scalar bound), a stage $m$ has magnitude at most $\rho^{2^m}$. If the positive usable difference threshold is $\varepsilon\le\rho$, the largest stage that could exceed or equal the threshold is

$$
\left\lfloor\log_2\frac{\ln\varepsilon}{\ln\rho}\right\rfloor .
$$

The threshold is a modeling tolerance, not a floating-point error guarantee. Bounded state magnitude also does not guarantee bounded sensitivity, information retention, or learnability.

## Status

The exact sparse constructions and the above conditional bounds are mathematical results. The reference tests numerically verify the 6/8/10-edge examples. They do not prove that random initialization and reward optimization recover these weights. A complete classification of every topology and arbitrary computation, and comparative superiority over untied or other recurrent models, are open. The historical 38-edge construction and general quadratic-map compiler are documented in the earlier archive inventory.

## Subsequent exact results (2026-12-15)

The [analytic-difficulty study](../research/analytic_difficulty/README.md) proves a stronger minimal-horizon result for a pure power with the fixed differential readout: a target of degree $d=2^j$ with no lower-order terms requires and can attain $T=j+1$ (no bias, linear initial input, exact equality near the origin). This is not the maximum-degree bound for arbitrary targets. The [scaling supplement](scaling.md) gives the exact local first-order coefficient dimension for $T\le N$, path-candidate counts and conditional no-interference and sharing formulas. These results do not establish global trainability or learned sharing efficiency.

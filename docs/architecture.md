# Architecture specification

## Research baseline

The model is an autonomous, discrete-time recurrent network with a fixed state space. Inputs are encoded and placed in that space only at initialization. A single learned real matrix is shared across every internal update.

| Symbol | Meaning / definition | Domain / type | SI unit |
|---|---|---|---|
| $N$ | State dimension | integer, at least 14 for the experimental port | 1 |
| $t,T$ | Internal update index and finite horizon | integers, $0\le t\le T$ | 1 |
| $x,h_t$ | Encoded input and state | real $N$-vectors | 1 |
| $W$ | Shared connection matrix, entry $(i,j)$ connects $j$ to $i$ | real $N\times N$ matrix | 1 |
| $P$ | Number of independently adjustable entries; dense case $N^2$ | nonnegative integer | 1 |
| $z$ | Scalar preactivation | real | 1 |
| $\phi$ | Fixed activation | real scalar function | 1 |
| $o_t$ | Experimental scalar output | real | 1 |
| $r$ | Fixed readout vector with entries $+1/\sqrt2,-1/\sqrt2$ at coordinates 12,13 (zero-based) | real $N$-vector | 1 |

$$
h_0=x,\qquad h_{t+1}=\phi(Wh_t),\qquad o_t=r^\top h_t.
$$

Activation acts elementwise. The exact bounded C1 activation used in the late experiments is

$$
\phi(z)=
\begin{cases}
-1+\dfrac{0.625}{1+0.8(-0.5-z)}, & z<-0.5,\\
z+\tfrac12z^2,& |z|\le0.5,\\
1-\dfrac{0.375}{1+4(z-0.5)},& z>0.5.
\end{cases}
$$

At the join points the values are -0.375 and 0.625; the derivatives are 0.5 and 1.5, respectively, on both sides. The activation is strictly increasing, vanishes at zero, and has range (-1,1). In the central interval it satisfies

$$
\phi(z)-\phi(-z)=2z,\qquad
\phi(z)+\phi(-z)=z^2.
$$

The identities are used in the constructive proofs, not assumed for trajectories outside the central interval.

## Architectural constraints

- Dense, directed, potentially asymmetric weights; self-connections allowed. Sparse masks in theory experiments isolate a small number of independent connection weights.
- Synchronous updates; no growing sequence, extra input stream, target injection, or state reset within one trajectory.
- Input coordinates and readout coordinates may be reused for internal computation.
- Fixed IO encoding and readout. No learned readout head, explicit attention, router, halt gate, prescribed specialized circuits or external clock.
- A finite maximum number of updates is provided externally. The mechanism for reliable input-dependent output extraction and termination remains open.
- Training and reward selection are outside inference dynamics. BPTT is one training method, not part of the network architecture.

## Scaling and comparisons

Dense storage is $N^2$ weights; one forward trajectory costs $TN^2$ scalar multiply-accumulates per sample, excluding other operations. Weight sharing saves parameters relative to a same-width untied feedforward unrolling, not automatically runtime. An unrolled untied network includes the shared-weight model as a special case.

If width is expanded with old coordinates, input encoding and readout preserved and the added weights set to zero, the previous trajectories are embedded exactly because $\phi(0)=0$. This proves nondecreasing representable sets under that embedding, not monotone learning success. Increasing input size is a different scaling axis from increasing width with a fixed two-variable input.

All state and weight quantities here are dimensionless. Matrix-vector and readout dimensions match. The architecture is a fixed research baseline rather than a claim of a mathematically optimal or novel model class.

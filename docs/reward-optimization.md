# Reward provision and meta-optimization

The network is not modified by the reward mechanism during forward evolution. The learning algorithm chooses teachers, times, and training schedules using the output trajectory.

All scalar quantities and vectors below are dimensionless. $K,T$ are the integer teacher count and horizon, with $1\le K\le T$. $k,t$ are teacher and time indices; $x$ is the initial input; $y_k(x)$ is a scalar teacher value; $v_k>0$ is the training target variance; $E_{kt}$ is nonnegative normalized squared error. $B$ is a positive integer batch size. $\pi$ is an injective teacher-to-time assignment. $L_\pi$ is scalar training loss. $w$ denotes the vector of adjustable weights, $\eta>0$ is learning rate, and $J$ is a scalar probe evaluation objective.

$$
E_{kt}(x;w)=\frac{(o_t(x;w)-y_k(x))^2}{v_k},\quad
L_\pi(w)=\frac1{BK}\sum_{x\ {\rm in\ batch}}\sum_{k=1}^K E_{k,\pi(k)}(x;w).
$$

Each active teacher directly supervises exactly one time, not every time in a search window. BPTT propagates the corresponding gradients through earlier shared updates. An assignment may be chosen per example (oracle risk), or shared across a batch by solving a minimum-sum linear assignment of batch-mean errors. The latter is an experimentally useful baseline. Neither implies input-dependent teacher-free identification of response times.

## Known failure mechanism

For one input-to-output edge $w$ and no other edges, choose a nonzero positive teacher coefficient as in the previous sparse experiments. The first-time output has the sign of $wa$, later outputs are identically zero. If the desired output has the sign of $a$, a negative weight makes the first-time error larger than the zero-output error. A strict minimum-over-time loss therefore selects a zero-gradient time. The failure is not fixed by a different learning rate alone.

If exploration chooses a uniformly random time with probability $\epsilon>0$ and otherwise the minimizing time, the expected gradient in this region is $\epsilon/T$ times the fixed-first-time gradient, which is nonzero for the constructed task. This is a local mechanism, not a guarantee of global convergence. Continued exploration can itself prevent precise learning.

## Historical versions

- Fixed-time baseline: known evaluation times.
- Free assignment: minimize over distinct times; optionally impose an order only when the task requires it.
- Window annealing: broad initial search followed by narrowed windows; per-teacher point losses.
- Stochastic point exploration and adaptive locking: tested in the 1–10-edge fixed-topology study, not uniformly successful.
- v1: clone weights and Adam moments for candidate reward assignments, run identical training minibatches for a block, and evaluate all teachers using a separate probe split. Compare one-teacher and joint assignments; tested block horizons 1–256.
- v2: restrict candidates to (1) current batch-common minimum-sum assignment, (2) a reassignment forbidding the worst teacher's current time, (3) worst-teacher-only training followed by joint training. Choose by mean plus maximum teacher NMSE after the candidate update; the score uses a minimum-sum assignment, not a direct minimax solver.
- v3: maintain an incumbent assignment and compare alternatives that change the worst teacher's time (or swap occupied slots), scoring each candidate with its own assignment.

These are exploratory policies, not a solved outer optimization problem. The readable implementation under arc/ demonstrates v2's principles; the archived training scripts used more specific settings.

## Outer objective and compute

A simple one-step candidate score is the improvement $J(w)-J(w-\eta\nabla E_{kt}(w))$. In a smooth region the first-order term is $\eta\nabla J(w)^\top\nabla E_{kt}(w)$. Candidate blocks must account for Adam moments, discarded candidate updates, probe evaluation and data separation. Short-term improvement can miss longer-term formation of computation; a policy that greedily minimizes it is not guaranteed to discover useful circuits.

Separate training, policy-selection probe, output-time calibration, and final testing. Never select test output times using test labels when claiming teacher-free extraction; use a fixed calibrated schedule or an independently specified inference rule. Oracle minima may be reported separately.

The next research problem is optimizing the full reward-provision process (teacher, time, order, strength, frequency, and duration), under a common total compute budget and a final task-based objective. No hidden circuit assignments or specialized internal modules are required.

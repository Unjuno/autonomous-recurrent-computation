# ARC-AOS implementation plan — 2026-12-15

## Authority and scope
The user's explicitly approved 12-week ARC-AOS plan is authoritative. This is a new research series; original ARC and previous evidence remain unchanged. Start at Phase 0, preregister Phase 1 before training, execute 180 exploratory runs, independently verify, then use fresh 8-seed confirmation. Later phases are conditional on evidence. Never turn a failed gate into a success by changing thresholds. 2,000 learning-run cap. Negative results are research outcomes, not reasons to conceal failure.

## Global Constraints
- Dense asymmetric self-connected N by N recurrent W, shared over all internal time.
- One initial input only; synchronous updates; output is (h[12]-h[13])/sqrt(2).
- No attention, routers, gates, learned readout, forced hidden roles, hidden-state targets, or forced W sparsity.
- Adaptive activation is authorized ONLY in this new ARC-AOS comparison series; original arc/core.py is immutable.
- Activation correction is a fixed compact-support spline basis with B(0)=0, zero coefficient initialization for A1/A2. All inputs, states, coefficients and losses dimensionless.
- A0 fixed original; A1 one learned shared correction; A2 per-neuron learned correction; A3 per-neuron fixed random correction; A4 original with near-matched total parameters.
- FP64 numerical validation, BPTT and Adam, batch32, lr0.001, joint gradient clipping1, training2048/validation512/test2048, gate each active output validation NMSE<=0.01. Test is not a scheduler input.
- Exploration 3 seeds, intermediate confirmation8, major final confirmation20. Keep initial/final/checkpoint weights, data, RNG, environment, logs, runs, summary, verification, SHA256.
- Diagnostics and optimizer costs count; frozen spline still has evaluation cost. Physical distance is absent in the dense model.
- Implementer changes only assigned files. Parent handles publication. No nested agents from implementers.

## Task 1: Activation and BPTT engine
Implement src/model.py, src/__init__.py and focused numerical self-checks in src/model_selfcheck.py. Existing reference is ../../arc/core.py relative to this study. Do not modify it. The independent verifier is a later separate task.
Use 9 cardinal cubic B-splines centered at [-2,-1.5,-1,-.5,0,.5,1,1.5,2], spacing .5. Remove central raw basis index4 and anchor the remaining8 by B_j(z)=psi_j(z)-psi_j(0)/psi_4(0)*psi_4(z). Thus exactly8 independent compact C2 correction functions vanish at0 and all support lies inside[-3,3]. psi_j(z)=beta((z-center_j)/.5), beta(q)=((2-|q|)_+^3-4(1-|q|)_+^3)/6. Provide analytic first derivatives. No coefficient projection/extra regularization initially.
Required public API: basis(z)->(values,derivatives), both shaped z.shape+(8,); forward(x,w,c,steps,kind,return_cache=False), outputs(batch,steps) and optional cache; loss_grad(x,y,w,c,steps,times,invvar,kind)->(loss,grad_w,grad_c). times is a 0-based output-time array. y is(batch,len(times)); loss is mean squared residual normalized by supplied training inverse variances and number of active outputs. kind in A0/A1/A2/A3/A4; c shape(0,8) for A0/A4, (1,8) forA1, (N,8) for A2/A3. A3's gradient_c can be computed but optimizer must not update it. Cache must expose states, preactivations and basis for later diagnostics without forcing them into training targets.
Use NumPy and the existing exact piecewise phi0. Scalar/derivative finite-difference selfchecks at interior and piecewise joins; baseline agreement at c=0; gradient checks for W and shared/per-neuron coefficients. Report actual checks and operation cost model. Do not start task-learning runs or choose hyperparameters from outcomes.

## Task 2: Independent Phase 0 verification
After Task1 review, implement independent scipy BSpline/scalar reference, finite differences of complete BPTT loss, original-core agreement, permutation symmetry, input-once/readout compliance, frozen-parameter behavior. All pass gates must precede learning. Retain failing results if fixed.

## Task 3: Preregister and execute Phase 1
Precisely freeze four task families, three widths14/28/56, matched A4 widths, seeds, data, check times, budgets, cost gates, performance thresholds, and selection rule. Run 5*3*4*3=180 cells. Save complete reproducibility artifacts. Select at most one width for independent eight-seed confirmation based solely on exploration using preregistered deterministic rules. No extrapolating failures as successes.

## Task 4: Analysis, reproduction and continuation
Independently replay every saved checkpoint; compute censored success rates, paired costs, complete negative results. Advance only if the gate passes; otherwise issue an explicit diagnostic experiment with predeclared budget and retain the failed method. Publish append-only research records and Library complete archive. Maintain STATUS.json and RESUME.md for continuation.

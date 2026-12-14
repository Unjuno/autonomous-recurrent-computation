# Autonomous Recurrent Computation (ARC)

**A research project on extracting useful computation from a simple, shared recurrent network through automated reward provision.**

[日本語](docs/README_JA.md) · [Architecture](docs/architecture.md) · [Theory](theory/expressivity.md) · [Reward optimization](docs/reward-optimization.md) · [Results](experiments/README.md) · [Roadmap](docs/roadmap.md)

> Research snapshot: 2026-12-14. The architecture is fixed as a research baseline. The reward optimizer and empirical scaling laws are not yet established.

## Core idea

Initialize the whole network with the input **once**, then let a single, potentially dense, asymmetric weight matrix drive its autonomous evolution. Read multiple results from the same fixed output port at different internal steps. Computation time and the internal division, reuse, and composition of functions are not prescribed in advance.

$$
h_0=x,\qquad h_{t+1}=\phi(Wh_t),\qquad o_t=(h_{t,12}-h_{t,13})/\sqrt{2}.
$$

The indexed scalar readout is the experimental baseline (zero-based coordinates; width at least 14). The readout never changes the internal state. Inputs are not reinjected. All state coordinates may participate in later computation. No learned output head, attention operator, router, dedicated memory module, or halt gate is added. The bounded piecewise-quadratic activation and precise assumptions are specified in [architecture.md](docs/architecture.md).

**The aim is not to replicate a Transformer or to require next-token prediction.** The model belongs mathematically to autonomous recurrent neural networks. We investigate how far a fixed, minimal structure can be taken by learning and reward design.

## Evidence and open problems

| Result | Status |
|---|---|
| Exact arithmetic, recurrence, and temporal multiplexing with sparse shared weights | Constructive existence proofs |
| Multiple different outputs from one initial state | Demonstrated on restricted arithmetic tasks |
| Automatic selection of teachers and reward times | Implemented in exploratory experiments |
| Robust acquisition of all functions as the number of parameters and teachers increases | Not established |
| Causal functional circuit reuse in learned dense models | Not established |
| Input-dependent output identification without target access | Open |
| Natural-language processing and scaling input information | Not yet tested |

The analytic constructions show what certain weights **can** express, not what a learning algorithm is guaranteed to discover. Maximum polynomial degree, monomial count, independent adjustable degrees of freedom, and usable computation are distinct quantities.

## Repository guide

- `arc/`: small readable reference implementation of the fixed dynamics, BPTT, and reward selection.
- `tests/`: numerical and constructive smoke tests for the reference implementation.
- `theory/`: analytic results and assumptions.
- `docs/`: specifications, research history and next steps.
- `experiments/`: archived experimental summaries and their limitations.
- `reproducibility/`: historical artifact inventory and reproduction notes.

Historical experiment scripts and large checkpoints are being curated separately; the clean reference is not a claim of byte-for-byte reproduction of every historical run.

## Quick start

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m arc.demo
```

## Research priorities

1. Automatically optimize the provision of rewards (teacher, internal time, ordering, frequency, and training budget).
2. Determine empirical scaling under controlled parameter, input-size, recurrence, task-count, and compute budgets.

We retain negative results and do not assume superiority over conventional recurrent networks, feedforward networks, or Transformers. This project is exploratory; results are not peer-reviewed.

## License

No license has been selected yet. Public visibility does not by itself grant an open-source license.

## Latest reward-control research

See [research/](research/README.md) for finite-horizon optimization, conflict-aware reward weighting, shared-tangent assignment and the latest scaling pilot. No new architecture is introduced, and the current reward optimizer is not yet scaling-ready.

# R11 source check — arXiv:2610.39302

Date: 2026-12-16 (Asia/Tokyo). Zero-learning source verification. No new
learning attempts (ledger remains 1,244/2000).

## Citation as supplied

The re-shared documents cite: “Proving and Improving the Platonic
Representation Hypothesis with JEPAs”, `https://arxiv.org/pdf/2610.39302`, and
ask (R11) to obtain the paper, independently check its content and
mathematical premises, and study whether JEPA / Platonic Representation
Hypothesis ideas transfer to discovering common computation structures behind
different computational requirements, distinguishing internal-state agreement
from computation-rule agreement.

## What was checked

Fetched the official arXiv abstract and HTML (v1) pages on 2026-12-16:

- URL: https://arxiv.org/abs/2610.39302 ; https://arxiv.org/html/2610.39302v1
- arXiv ID: `2610.39302v1 [cs.AI]`
- Title: **Proving and Improving the Platonic Representation Hypothesis with
  JEPAs** (matches the supplied citation)
- Authors: Randall Balestriero (Brown University; AMI Labs), Yann LeCun (New
  York University; AMI Labs)
- Submitted: 29 Oct 2026, 03:49:53 UTC; v1, 3,665 KB; license CC BY 4.0;
  DOI https://doi.org/10.48550/arXiv.2610.39302
- Subject: Artificial Intelligence (cs.AI), with cs.CV, stat.ML

## Content summary (from the official abstract / introduction)

- Claims a **Platonic Representation Theorem**: separately trained
  Joint-Embedding Predictive Architectures (JEPAs) on different modalities
  learn the same representation up to one rotation when their positive pairs
  are two observations of one scene (“good views”) and their misalignment is
  bounded otherwise.
- Recosts **next-token prediction as a JEPA with “bad views”** (prefix and
  continuation of one document) and reports experiments from 145k captions to
  the texts of 940M web images, claiming good views need 42x fewer training
  samples for the same alignment, a 109M-parameter text JEPA aligns better
  than evaluated language models up to 72B parameters, captioner CIDEr .838 on
  COCO, and 64% vs at most 56% top-5 on a pair-free ImageNet-100 benchmark.

## Mathematical premises visible in the HTML (Theorem 1 / Proposition 1)

- **Theorem 1** assumes `M >= 2` modalities, a finite world of states with
  positive probabilities, **injective renderings** of world states, a
  **shared positive-pair distribution** (`pi_1 = ... = pi_M = pi`), **population
  optima**, and minimizers **unique up to rotation**.
- **Proposition 1 (spectral JEPAs)** uses a squared-distance prediction loss,
  second-order whitening anti-collapse, and a **spectral gap** `mu_k > mu_{k+1}`;
  the minimizers are then spectral embeddings unique up to rotation.
- The paper explicitly notes that its analysis uses the **identity predictor**
  and does **not** cover JEPAs as world models with a learned predictor.
- Later results relax equal positives via kernel-mismatch bounds, nuisance
  costs for bad views, and data-dependent kernels; the next-token-prediction
  connection (Proposition 4) is structural, while applying it to language
  alignment is described as heuristic/prediction.
- The paper states the theory is for an idealized finite-world spectral
  setting; it does not establish that matching representations imply matching
  computation mechanisms.

## Verification status and limits

- **Verified:** the paper exists at the supplied arXiv ID, its title and
  authors match the citation, and the claim/mathematical assumptions above are
  present in the official arXiv HTML.
- **Not done:** independent re-proof of the paper's theorems, full numerical
  replication of its experiments, or checking every appendix proof. This is a
  source metadata/assumption check, not a certification of all proofs.
- **ARC relevance (H10/R11):** the paper is about cross-modal representation
  alignment under ideal spectral-JEPA conditions, not about ARC discovering
  shared computational operations. The re-shared document itself warns that
  representation agreement and computation-function agreement are not the
  same. No ARC JEPA experiment, no shared-computation-structure learning test
  and no computation-rule transfer test has been run. **H10/R11 adaptation
  remains NOT_VERIFIED.** Any such experiment requires a new separately
  preregistered version with fresh seeds, bounded budget (remaining ledger
  756/2000) and independent verification.

## Provenance

- arXiv abstract page: https://arxiv.org/abs/2610.39302 (fetched 2026-12-16).
- arXiv HTML v1: https://arxiv.org/html/2610.39302v1 (fetched 2026-12-16).
- Source request: re-shared document 「ARC — Autonomous Continuous Research
  Goal」, R11; related H10 in 「ARC研究：未検証アイデアの総整理」 and H10/H13–H15
  in 「〈本論〉ARCの構造的優位性と報酬設計」.

# AUDIT-01G — reproducibility baseline
Run from repository root: python3 research/analytical_study/verification/verify_core.py
Standard library only. JSON output and nonzero exit on failed check. Source commit 79df8265484ce60fb0ca37806ac7448644e44a57, local executed Git blob 903ddff3cbd3044048d68f691e7a2a73e6a20db8, remote blob 903ddff3cbd3044048d68f691e7a2a73e6a20db8.
Executed CPython 3.13.5 GCC 14.2.0 Linux 6.18.64 x86_64 glibc2.41, 53-bit mantissa, no GPU or timing claim.
| Check | Cases | Error / outcome |
|---|---:|---|
| II-01 critical alpha | 1 | 0 |
| I-02 central pair | 201 | 1.1102230246251565e-16 |
| IV-06 quantized memory | 300 | 0 violations |
| LP-03 dense directional BPTT | 64 | 3.817640648051679e-13 |
| LP-04 zero absorption | 3 | 0 |
| LP-12 curriculum | 3 | T2 733, T4 18114, T8 2000000 cap |
LP-12 losses respectively 9.61105507172967e-11, 6.391600745170626e-11, .16934322092576506. T8 target NOT met; regression passes by reproducing failure. All six test groups passed. 572 total conditions, not 572 theorems.
Reconstructed checks, not original JS scripts or independent third-party replication. Six IDs of 87 have selected executable checks; remaining 81 IDs and additional claims within these six pending. No CI configured yet; no production code changes. Do not label all research reproducible. Next extend verification coverage, archive raw outputs, configure CI only after checking permissions and existing workflows.

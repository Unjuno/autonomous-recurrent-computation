# Reference implementation checks

The clean NumPy reference was tested during preparation of this snapshot:

- activation identities on 129 points in the central interval;
- 6-, 8-, and 10-edge arithmetic on 257 independently sampled input pairs;
- directional finite-difference check of BPTT;
- injective assignment, candidate selection, and non-mutation of the original Adam state and weights.

All four unit tests passed locally. These are smoke tests, not a reproduction of the historical training trials. The original benchmark code used additional Numba-accelerated kernels and different configurations.

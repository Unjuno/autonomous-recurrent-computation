# AUDIT-01E: Robustness, resources, comparative architectures
Pinned source 033e6d511bef3b372c1c2156ae2db5c61f3d48e7. Main theorem sections of 18 documents retrieved and reviewed by same assistant, not independent certification.
| ID | Main claim review |
|---|---|
| X-01 | Lipschitz and nonlinear remainder consistent. |
| X-02 | Transverse repair and bounded corruption fraction; clarify not majority guarantee. |
| X-03 | Exact trajectory-preserving perturbation and quantization bounds consistent. |
| X-04 | Full-state identification and extrapolation conditional. |
| X-05 | Coverage, Wasserstein and polynomial identification conditional. |
| X-06 | Hamming bounds and binary recovery conditional on intact decoder. |
| XI-01 | Parameter, rank and CSR accounting consistent. |
| XI-02 | Direct MAC and terminal pruning not universal lower bounds. |
| XI-03 | Tape, checkpoint and reduced-state payload conditional. |
| XI-04 | Roofline schedules not hardware measurements. |
| XI-05 | Work/span and parallel sweeps; zero initial error clarified. |
| XI-06 | Precision and energy model consistent with corrected arithmetic. |
| XII-01 | Exact restricted RNN inclusion; scaled delayed linear readout clarified. |
| XII-02 | Supplied gate interpolation, not full LSTM; cross-parameter magnitude clarified. |
| XII-03 | Retrieval lower bound and softmax obstruction conditional on interface. |
| XII-04 | SSM and linear attention macrosteps conditional on bounded domains. |
| XII-05 | Delta update and query interference consistent. |
| XII-06 | Periodic compilation and resource-aware inclusion conditional. |
Corrections verified by exact readback: cd055ecc4f77c5252d73085916735f1191dc8517, 3aaa1314d19054eb0704868ecf6534593db962ec, 7ca8d4a00f6d288e88097998c6f79de2b4f657e7, 3ace4bd0711a74e3bcd18060952e7e8c83157cad.
Additional binary64 scalar fixed-point check: a+=0.9426726581436387, a-=-0.5989109809347399, maximum residual 1.1102230246251565e-16, worst-case replacement fraction threshold 0.3745743121887939; strict inequality required. This is arithmetic verification, not a fault injection experiment. No archived script, hardware measurements, training, independent review or literature novelty audit. Original architecture unchanged. Next AUDIT-01F LP-01–15.

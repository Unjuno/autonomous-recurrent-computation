# AUDIT-01 — inventory and targeted corrections
Snapshot commit 0a59ec712d4c718a764fb32f79ad6a2aea6cc064; tree 2847e1896a4aac96d6bb65505ea9d49678cc4e85, recursive tree not truncated. 88 analytical Markdown files, 87 distinct IDs. Duplicate I-05 retained pending semantic merge. A=inventory verified; B/C/D/E not globally audited. Targeted review of six files only; four corrections below. No independent review, no training. Original architecture unchanged.

## Correction receipts
- II_dynamical_systems/II_02_periodic_orbits.md: {"p":"II_dynamical_systems/II_02_periodic_orbits.md","commit":"aa88a6e2fc2480ddb23658f01d693187b127291a","match":true}
- III_information_propagation/III_05_information_mixing_separation.md: {"p":"III_information_propagation/III_05_information_mixing_separation.md","commit":"aa553297548614c00b26896a3b1838dd93c001c4","match":true}
- XI_computational_resources/XI_06_precision_speed_energy_tradeoff.md: {"p":"XI_computational_resources/XI_06_precision_speed_energy_tradeoff.md","commit":"0aa5f4068e9f4329b22aa4b28d20b4ea17ebffc2","match":true}
- III_information_propagation/III_04_effective_propagation_paths.md: {"p":"III_information_propagation/III_04_effective_propagation_paths.md","commit":"173a1f99d11bcdb7ecc71722fd9d7a2914f4124a","match":true}

Alpha recomputed 0.7965351654086268; energy in microjoules: 88.735744, 44.367872. III-04 union example retained; intersection assertion removed, no claim intersection closure. I-05 duplicate requires comparison before merge/delete.

## Snapshot inventory
| ID | File | Blob SHA | A | B/C/D/E |
|---|---|---|---|---|
| III_01 | [III_01_temporal_information_propagation.md](III_information_propagation/III_01_temporal_information_propagation.md) | f3a59d6b52ff57fbaf0510c7dffab53451009f8e | PASS | pending |
| III_02 | [III_02_coordinate_information_transfer.md](III_information_propagation/III_02_coordinate_information_transfer.md) | bad3ca50494348b29b4acc5479af68788350a04f | PASS | pending |
| III_03 | [III_03_amplification_attenuation_loss.md](III_information_propagation/III_03_amplification_attenuation_loss.md) | 6632403b3be93be43b9dac8b9467ed3236e12885 | PASS | pending |
| III_04 | [III_04_effective_propagation_paths.md](III_information_propagation/III_04_effective_propagation_paths.md) | 5a86f0dcd70a326d5fae0ac0e3b5eba67bd69f99 | PASS | pending |
| III_05 | [III_05_information_mixing_separation.md](III_information_propagation/III_05_information_mixing_separation.md) | a301640e909b66dfcacdbf91aea84d6fa6944b7d | PASS | pending |
| III_06 | [III_06_fixed_output_aggregation.md](III_information_propagation/III_06_fixed_output_aggregation.md) | 685d7d4580975489bfd433dc0bf8b36ccb66d561 | PASS | pending |
| II_01 | [II_01_fixed_points.md](II_dynamical_systems/II_01_fixed_points.md) | 7ec606e03bbfb3eda06e1d49e7d4ef31a4a8c8f0 | PASS | pending |
| II_02 | [II_02_periodic_orbits.md](II_dynamical_systems/II_02_periodic_orbits.md) | 68b8c2369d9af3e2a6a972aee9e99e9f9249b844 | PASS | pending |
| II_03 | [II_03_stability.md](II_dynamical_systems/II_03_stability.md) | 3aba2b289517da07b1677b41ba9cfe461481ec50 | PASS | pending |
| II_04 | [II_04_attractors_basins.md](II_dynamical_systems/II_04_attractors_basins.md) | 69e33c3afe390717d152510003ab488c46a5da3f | PASS | pending |
| II_05 | [II_05_bifurcation_chaos_lyapunov.md](II_dynamical_systems/II_05_bifurcation_chaos_lyapunov.md) | 9e864dc2647ee5519456849cfc0fb9bc0fef6e82 | PASS | pending |
| II_06 | [II_06_nonnormal_transient_amplification.md](II_dynamical_systems/II_06_nonnormal_transient_amplification.md) | 34dfcc31abba58c111a01d6c7588d3354207df32 | PASS | pending |
| IV_01 | [IV_01_memory_capacity_bounds.md](IV_memory_theory/IV_01_memory_capacity_bounds.md) | 4f2f1a2a52ab3559b4713b73f786e9dcc3b2c6da | PASS | pending |
| IV_02 | [IV_02_memory_lifetime_forgetting.md](IV_memory_theory/IV_02_memory_lifetime_forgetting.md) | b4df5fa17ced2697c0a4fed1daca1737b3a9cf0b | PASS | pending |
| IV_03 | [IV_03_short_long_term_memory.md](IV_memory_theory/IV_03_short_long_term_memory.md) | e8105f6e4e5167d0bbe857c18ba791679ffc1290 | PASS | pending |
| IV_04 | [IV_04_memory_write_hold_read.md](IV_memory_theory/IV_04_memory_write_hold_read.md) | 0938a963c0a0f1d352386b7d0e77270ca3bfb21b | PASS | pending |
| IV_05 | [IV_05_memory_interference_independence.md](IV_memory_theory/IV_05_memory_interference_independence.md) | 541a0d548ac92af27011bc88e977300bdd8785a7 | PASS | pending |
| IV_06 | [IV_06_finite_precision_noise_capacity.md](IV_memory_theory/IV_06_finite_precision_noise_capacity.md) | da441eba00854e60a840e13d4b44b062f60a4cfa | PASS | pending |
| IX_01 | [IX_01_width_expressivity.md](IX_scaling_optimization/IX_01_width_expressivity.md) | b9125b37809ab861be84a303c11d2c14974959ff | PASS | pending |
| IX_02 | [IX_02_horizon_performance.md](IX_scaling_optimization/IX_02_horizon_performance.md) | 2455194a1c36ab047d81b28e9a672c96a20677f1 | PASS | pending |
| IX_03 | [IX_03_shared_matrix_count.md](IX_scaling_optimization/IX_03_shared_matrix_count.md) | 1ab485fc62d694b6a68946499d858fc1b66144de | PASS | pending |
| IX_04 | [IX_04_fixed_budget_optimal_structure.md](IX_scaling_optimization/IX_04_fixed_budget_optimal_structure.md) | f7528aadff69a79ff6fa7b3c5fd9ff9fb3fa47e7 | PASS | pending |
| IX_05 | [IX_05_data_compute_tradeoff.md](IX_scaling_optimization/IX_05_data_compute_tradeoff.md) | 12a5543d0eb6686549938b574b280069f9fe4a8c | PASS | pending |
| IX_06 | [IX_06_diminishing_returns_saturation.md](IX_scaling_optimization/IX_06_diminishing_returns_saturation.md) | 49fe500ea02aa49c7629419152a7b112833648a3 | PASS | pending |
| I_01 | [I_01_state_transition.md](I_algebraic_structure/I_01_state_transition.md) | 84efff74c7c9a0cb1d10c35c86bb1b415134a159 | PASS | pending |
| I_02 | [I_02_activation_function.md](I_algebraic_structure/I_02_activation_function.md) | c80a3736ef87dba7a83d8e036643d852044e6206 | PASS | pending |
| I_03 | [I_03_shared_matrix_constraints.md](I_algebraic_structure/I_03_shared_matrix_constraints.md) | 2b2681ede466080421abf98b7fa5c8c5eca6339c | PASS | pending |
| I_04 | [I_04_symmetry_invariance_equivariance.md](I_algebraic_structure/I_04_symmetry_invariance_equivariance.md) | 5891085eca283d96c8a17f6aabd9a3dfc4476c41 | PASS | pending |
| I_05 | [I_05_rank_effective_degrees.md](I_algebraic_structure/I_05_rank_effective_degrees.md) | afc3c17ec80f3668beaa142284f0db27c8707ac1 | PASS | pending |
| I_05 | [I_05_rank_effective_dof.md](I_algebraic_structure/I_05_rank_effective_dof.md) | 86c9e2bcc42297978d1eee7174dc78be56e7fdf8 | PASS | pending |
| I_06 | [I_06_equivalent_architectures.md](I_algebraic_structure/I_06_equivalent_architectures.md) | 68bbb83201ebfba4ca9b152bed092f93c08adc73 | PASS | pending |
| VIII_01 | [VIII_01_loss_geometry.md](VIII_learning_theory/VIII_01_loss_geometry.md) | 10eabf82ea916292e7ca0456d885a8c726ecbc40 | PASS | pending |
| VIII_02 | [VIII_02_temporal_gradient_propagation.md](VIII_learning_theory/VIII_02_temporal_gradient_propagation.md) | 563556607ef4164fc466a2dfb8c74e42ed0e31f0 | PASS | pending |
| VIII_03 | [VIII_03_vanishing_exploding_gradients.md](VIII_learning_theory/VIII_03_vanishing_exploding_gradients.md) | 0bb2659c84b8e23045da87627e26fa3f7659ac92 | PASS | pending |
| VIII_04 | [VIII_04_shared_gradient_interference.md](VIII_learning_theory/VIII_04_shared_gradient_interference.md) | fce1001476ad79cd4fa20d71fa2fb315c3552bc5 | PASS | pending |
| VIII_05 | [VIII_05_reward_timing_allocation.md](VIII_learning_theory/VIII_05_reward_timing_allocation.md) | d0a4cd3b5d9facdf6db1559a142ed22a1140ba2f | PASS | pending |
| VIII_06 | [VIII_06_expressivity_learnability_gap.md](VIII_learning_theory/VIII_06_expressivity_learnability_gap.md) | 6b6658571f4f3057b2ed0384b2bf6fbac431521a | PASS | pending |
| VII_01 | [VII_01_functional_differentiation.md](VII_autonomous_function_formation/VII_01_functional_differentiation.md) | 7de52647c54b8ccbc36a629b554976024ccf10e8 | PASS | pending |
| VII_02 | [VII_02_subcircuit_formation_conditions.md](VII_autonomous_function_formation/VII_02_subcircuit_formation_conditions.md) | 713ede9e2c8a0219cd624b80ed12086d7c5f63a1 | PASS | pending |
| VII_03 | [VII_03_subcircuit_independence_coupling.md](VII_autonomous_function_formation/VII_03_subcircuit_independence_coupling.md) | 11dc947f4e5b2fc2c8e57c7dc7f3694167071983 | PASS | pending |
| VII_04 | [VII_04_temporal_functional_reuse.md](VII_autonomous_function_formation/VII_04_temporal_functional_reuse.md) | ae7600f9a0e020aad7d69b305e749f9c53c0af3a | PASS | pending |
| VII_05 | [VII_05_functional_composition_hierarchy.md](VII_autonomous_function_formation/VII_05_functional_composition_hierarchy.md) | 543d08574eb61ac00730b0c8d2fd92d683c09f28 | PASS | pending |
| VII_06 | [VII_06_autonomous_function_selection.md](VII_autonomous_function_formation/VII_06_autonomous_function_selection.md) | 4f787055f3cd573207a53e0f2f73cf2fba320850 | PASS | pending |
| VI_01 | [VI_01_representable_function_classes.md](VI_computational_expressivity/VI_01_representable_function_classes.md) | f07a57b4900453ce8677eba2a125dcdf5f58e36b | PASS | pending |
| VI_02 | [VI_02_polynomial_degree_coefficient_freedom.md](VI_computational_expressivity/VI_02_polynomial_degree_coefficient_freedom.md) | 489310d27b42ce4f27a46a8446ada9f4ae83c07a | PASS | pending |
| VI_03 | [VI_03_universal_approximation.md](VI_computational_expressivity/VI_03_universal_approximation.md) | eb7554babecb638915700fb5f8fba3b8509bb2e0 | PASS | pending |
| VI_04 | [VI_04_arithmetic_logic_branching.md](VI_computational_expressivity/VI_04_arithmetic_logic_branching.md) | df7bd03f1d4c7b6c49949f16eb9afb48414ece1a | PASS | pending |
| VI_05 | [VI_05_sequential_algorithms.md](VI_computational_expressivity/VI_05_sequential_algorithms.md) | dd41d8c3d239e5a060ef0bece95e1282dca39369 | PASS | pending |
| VI_06 | [VI_06_computational_resource_bounds.md](VI_computational_expressivity/VI_06_computational_resource_bounds.md) | 66cdb16d06210ca539d3659151c27b86dcef99df | PASS | pending |
| V_01 | [V_01_cyclic_memory.md](V_cycle_phase_synchronization/V_01_cyclic_memory.md) | 3dbe445dd0eb2c401dea8e583e6162090a33d677 | PASS | pending |
| V_02 | [V_02_periodic_orbit_robustness.md](V_cycle_phase_synchronization/V_02_periodic_orbit_robustness.md) | 2ce0c9528bc35f49b6f660bcb0f002920f9d9ce2 | PASS | pending |
| V_03 | [V_03_phase_information_encoding.md](V_cycle_phase_synchronization/V_03_phase_information_encoding.md) | 4e179fded75a35dea2b6aa63607a636ec5744d06 | PASS | pending |
| V_04 | [V_04_period_phase_multiplexing.md](V_cycle_phase_synchronization/V_04_period_phase_multiplexing.md) | e6cdc9e0d425f5cfa22ff8f703f7ca2f630d0bfd | PASS | pending |
| V_05 | [V_05_autonomous_synchronization.md](V_cycle_phase_synchronization/V_05_autonomous_synchronization.md) | 931e83c62164812af652c9435c0dfaf1637fec65 | PASS | pending |
| V_06 | [V_06_synchronization_independence.md](V_cycle_phase_synchronization/V_06_synchronization_independence.md) | 1b183a22966565b79145385ed61e00fe0342259a | PASS | pending |
| XII_01 | [XII_01_general_RNN_inclusion_equivalence.md](XII_comparative_architecture/XII_01_general_RNN_inclusion_equivalence.md) | f947a5c96a6d2a14a269f4dff951e373afd420b9 | PASS | pending |
| XII_02 | [XII_02_GRU_LSTM_memory_mechanisms.md](XII_comparative_architecture/XII_02_GRU_LSTM_memory_mechanisms.md) | 0f0162a055ed06fbea27868f3dc93e5e91bf9157 | PASS | pending |
| XII_03 | [XII_03_Transformer_expressivity_resources.md](XII_comparative_architecture/XII_03_Transformer_expressivity_resources.md) | 704e9f359151a3b6882aa3f492ca803d24ca73ab | PASS | pending |
| XII_04 | [XII_04_SSM_linear_attention.md](XII_comparative_architecture/XII_04_SSM_linear_attention.md) | 8eeedabcc095986e93f428b7113b0690e1733921 | PASS | pending |
| XII_05 | [XII_05_fast_weight_memory.md](XII_comparative_architecture/XII_05_fast_weight_memory.md) | 27b5ea96b2208f6daac49d9da9956c119cfe28be | PASS | pending |
| XII_06 | [XII_06_original_derived_inclusion.md](XII_comparative_architecture/XII_06_original_derived_inclusion.md) | 6bf8bf7e0635a722e5aad25169ddd062a1a2ad44 | PASS | pending |
| XI_01 | [XI_01_exact_parameter_accounting.md](XI_computational_resources/XI_01_exact_parameter_accounting.md) | 73cda30621892de49bd8fdd42dc7b780a881571d | PASS | pending |
| XI_02 | [XI_02_operation_count_bounds.md](XI_computational_resources/XI_02_operation_count_bounds.md) | 98bbf4bee5b18d389f258881ab79b7c08567cea4 | PASS | pending |
| XI_03 | [XI_03_persistent_temporary_memory.md](XI_computational_resources/XI_03_persistent_temporary_memory.md) | 891446fcc2336774e6f126a989046d42e8021f89 | PASS | pending |
| XI_04 | [XI_04_bandwidth_arithmetic_intensity.md](XI_computational_resources/XI_04_bandwidth_arithmetic_intensity.md) | ed24151748b71974a556c0d837c22e8c713b97ef | PASS | pending |
| XI_05 | [XI_05_sequential_dependency_parallelism.md](XI_computational_resources/XI_05_sequential_dependency_parallelism.md) | 9606cfe7b9b827b0e72e6afc158c25fa783f098e | PASS | pending |
| XI_06 | [XI_06_precision_speed_energy_tradeoff.md](XI_computational_resources/XI_06_precision_speed_energy_tradeoff.md) | d993a44740a796df7cbb5a1a77e581ebde3a9f8c | PASS | pending |
| X_01 | [X_01_input_perturbation_robustness.md](X_robustness_generalization/X_01_input_perturbation_robustness.md) | d6c3814680e27a5a3d7c8152f33f457cb8b98105 | PASS | pending |
| X_02 | [X_02_internal_state_robustness.md](X_robustness_generalization/X_02_internal_state_robustness.md) | 1e5464867768d3e2c59c0da5f8e487c37f57eb46 | PASS | pending |
| X_03 | [X_03_weight_quantization_robustness.md](X_robustness_generalization/X_03_weight_quantization_robustness.md) | 0f9bc2ff4ee1b96e92cf69f3f288aa82272bca32 | PASS | pending |
| X_04 | [X_04_temporal_extrapolation.md](X_robustness_generalization/X_04_temporal_extrapolation.md) | 53981f68782cc396c177b6e33f489e9c4d3b33be | PASS | pending |
| X_05 | [X_05_unseen_input_distribution_generalization.md](X_robustness_generalization/X_05_unseen_input_distribution_generalization.md) | 017501831190cbe6bca6d60a54001782caf04ceb | PASS | pending |
| X_06 | [X_06_functional_destruction_recovery.md](X_robustness_generalization/X_06_functional_destruction_recovery.md) | e33e4654fa4ba45e715d5e916bd0f522a6e1f6b8 | PASS | pending |
| LP_01 | [LP_01_solution_set_geometry.md](learning_potential/LP_01_solution_set_geometry.md) | 07e8a76bcb7daaaf7f4c78aa7630fd557d771c1d | PASS | pending |
| LP_02 | [LP_02_solution_volume_initialization.md](learning_potential/LP_02_solution_volume_initialization.md) | c9057155e0f256d4ff5732dc29ee703cd661db78 | PASS | pending |
| LP_03 | [LP_03_gradient_reachability.md](learning_potential/LP_03_gradient_reachability.md) | e5890acf2f4be36a9af5c8aa0b216d430f8f1300 | PASS | pending |
| LP_04 | [LP_04_unlearnable_initial_states.md](learning_potential/LP_04_unlearnable_initial_states.md) | b3959f122344cb591650e2dd8b203826c7d8eb43 | PASS | pending |
| LP_05 | [LP_05_reward_information_identifiability.md](learning_potential/LP_05_reward_information_identifiability.md) | 03a728511010aa5454cee8a2dcd202ec27ba8275 | PASS | pending |
| LP_06 | [LP_06_temporal_credit_assignment.md](learning_potential/LP_06_temporal_credit_assignment.md) | 4eb4938d9b5064c1801a8e696a57a21002e45823 | PASS | pending |
| LP_07 | [LP_07_exploration_cost_bounds.md](learning_potential/LP_07_exploration_cost_bounds.md) | 5793e09e118c7344fe73c55f0a4221d101ef7437 | PASS | pending |
| LP_08 | [LP_08_learning_dynamical_transitions.md](learning_potential/LP_08_learning_dynamical_transitions.md) | 2a43b9885067e9a4de44dc4434776740f44ded86 | PASS | pending |
| LP_09 | [LP_09_functional_subcircuit_formation.md](learning_potential/LP_09_functional_subcircuit_formation.md) | b86bf288b0d59106f381efe5059dcc4f50046195 | PASS | pending |
| LP_10 | [LP_10_function_preservation_destruction.md](learning_potential/LP_10_function_preservation_destruction.md) | f74dffdd9f736936c882e13b8a7aa0cd4f755e75 | PASS | pending |
| LP_11 | [LP_11_function_reuse_learning_cost.md](learning_potential/LP_11_function_reuse_learning_cost.md) | ab8dd47f822d8ecf78ed3f1674d8699836484bbe | PASS | pending |
| LP_12 | [LP_12_curriculum_learnability.md](learning_potential/LP_12_curriculum_learnability.md) | 89a8c11dfbe30468c2c71236d1b486ff70ddbd6f | PASS | pending |
| LP_13 | [LP_13_rl_algorithm_comparison.md](learning_potential/LP_13_rl_algorithm_comparison.md) | 4fff970ee44b16d9529f67af77bc768c689dbcf3 | PASS | pending |
| LP_14 | [LP_14_width_depth_learnability.md](learning_potential/LP_14_width_depth_learnability.md) | 0851ec9d30af69f21bd6768674f0d7dc1578fdf3 | PASS | pending |
| LP_15 | [LP_15_autonomous_function_formation.md](learning_potential/LP_15_autonomous_function_formation.md) | 39f519ab655ac04ab9f3ec310fa0557e864e1980 | PASS | pending |

## Next
Audit I–III proofs claim by claim; archive runnable verification scripts and raw results; classify exact proof vs conditional model vs empirical result. Audit LP-08 numerical values and LP-14 budget tables against formulas, not chat displays. Preserve failed results. No claim 87/87 mathematical verification.

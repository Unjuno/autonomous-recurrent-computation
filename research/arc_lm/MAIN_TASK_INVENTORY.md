# origin/main タスク完全インベントリ（監査出力）

`main_task_audit.py` が origin/main の文書から抽出した全項目。件数: P 18, A 12, PS 8, H 16, R 17, final targets 6, roadmap 5, research list 10, root open table 9.

## P01–P18: 実現したい能力（docs/research-purpose-ja.md）

| ID | 目的 | 内容 |
|---|---|---|
| P01 | 一入力・多出力 | 一度の入力から時間発展によって複数の答えを生成する |
| P02 | 並列計算 | 将来の複数の出力に必要な計算を同時に進める |
| P03 | 共通計算の共有 | 重複する演算や中間結果を共有する |
| P04 | 独立計算 | 共有する利得のない計算や干渉する計算を独立させる |
| P05 | 部分的な回路共有 | 必要な部分だけを重複・共有させる |
| P06 | 時間方向の再利用 | 同じ結合・演算回路を異なる時刻に利用する |
| P07 | 相互参照 | 異なる回路が互いの中間結果を利用する |
| P08 | 計算の合成 | 獲得済み演算を組み合わせ、新しい演算を形成する |
| P09 | 局所循環 | IOへ毎回戻らず内部で計算を継続する |
| P10 | IO帰還 | 出力に対応する内部状態を後続計算にも利用する |
| P11 | IO配置の最適化 | 情報の配送・回収だけに必要な冗長計算を削減する |
| P12 | 計算時間の最適化 | 必要な演算時間を確保し不要な更新を削減する |
| P13 | 自律的な回路形成 | 共有・独立・合成・循環を事前指定せず学習させる |
| P14 | 累積的な能力獲得 | 既存機能を保存し新規機能の獲得に活用する |
| P15 | 計算資源の効率化 | 同等品質に必要なパラメータ数・演算量・推論時間を削減する |
| P16 | 固定状態による系列生成 | KVキャッシュに依存せず状態発展で長い系列を生成する |
| P17 | 構造の簡素化 | 上記の利得を失わず専用機構を可能な限り減らす |
| P18 | 学習原理の解析 | 数学的等価変換と構成条件から学習アルゴリズムを導出する |

## A01–A12: 解明すべき数学的原理・学習技術（docs/research-purpose-ja.md）

| ID | 研究目的 | 解明すべき問題 |
|---|---|---|
| A01 | 表現可能性 | 指定幅・時間・精度での実現条件と下界 |
| A02 | 計算構造解析 | 並列・共有・独立・循環・非線形合成の記述と等価変換 |
| A03 | パラメータ寄与同定 | 結合・状態・時刻の出力への寄与と因果的同定の限界 |
| A04 | 効率的なパラメータ調整 | 出力ヤコビアン、制約付き調整、行列フリー近似、総学習費用 |
| A05 | 学習干渉制御 | 複数時刻・課題の調整要求の両立と既存機能の保存 |
| A06 | 自律的回路形成 | 回路・マスク・内部教師を事前指定しない獲得 |
| A07 | 共有・独立の最適配分 | 機能的等価性、共有利得、干渉、統合・分離 |
| A08 | 適応的IOマッピング | 計算に適した状態座標・時刻への最小費用の入出力対応 |
| A09 | 時間配置最適化 | 並列性、必要深度、出力時刻、不要な更新の削減 |
| A10 | 状態発展制御 | 情報保持、安定性、過渡応答と非線形計算の両立 |
| A11 | 累積的能力獲得 | 既存機能の保持と再利用による追加獲得費用の削減 |
| A12 | 計算資源最適化 | 同等品質での幅・パラメータ・MAC・実測推論時間の削減 |

docs の現状記述（line 97）: A01–A05 に部分的な解析・小規模実証があるが、一般的な効率的調整や A06–A12 の統合的達成は未確立。

## PS01–PS08: 全結合同時作用の検証計画（research/parallel_superposition/PLAN.md）

| ID | 問い | 方法 |
|---|---|---|
| PS01 | 同時伝播と交差作用は正しく実装されるか | 列分解・交差項・有限差分勾配を独立検算。中央区間と飽和領域を区別 |
| PS02 | 複数計算を一軌道で獲得できるか | 独立入力u,v,wを一度配置し、異なる時刻に複数の教師を要求。単独学習、同時学習、再始動、非共有DNNと比較 |
| PS03 | 同一結合が複数機能に寄与するか | 時刻別・出力別の結合感度、同一時刻の介入、複数結合介入、状態交換とランダム対照 |
| PS04 | 共有と独立が適切に形成されるか | 独立変数上の同種演算、異種演算、共通中間結果を持つ合成、交差相互作用を比較。共有率を強制しない |
| PS05 | 回路が入力・文脈・時刻に汎化するか | 未知入力値、前段変換、同時進行する別計算、未学習の合成を分離評価。課題指定は初期入力または固定出力順で与える |
| PS06 | 既存機能を保ち新規機能を追加できるか | Adam、減衰GN、制約付きGN、行列フリー近似。関連・無関連事前学習、scratch、同時学習、replayを比較 |
| PS07 | IO対応の調整で費用が下がるか | 凍結Wで座標対・時刻を検証データで選択し、固定IOと比較。再学習・吸収は別条件。診断器の計算費用を計上 |
| PS08 | 幅・同時機能数・時間に対する資源利得 | 同等品質の最小幅、総MAC、実時間、保持、追加取得費用を比較。強い重み共有・非共有基準も含める |

main 上のファイル: PLAN.md -> **未実施（計画のみ）**。

## H01–H16: hypothesis ledger の状態（research/adaptive_self_organization/HYPOTHESIS_LEDGER.md）

| ID | 状態 | 主張（要約） |
|---|---|---|
| H01 | PARTIAL — exact narrow core verified | Activation-function suitability changes which computations are easy/hard and the required internal length. Known result: adaptive activation realizes pure `u^2` exactly near the origin in one step, whereas original ARC needed at least two steps. |
| H02 | PARTIAL — implementation-specific | KAN-type adaptive activation: learn per-neuron activation functions so each neuron acquires needed operation properties; current implementation is a node-wise learnable spline correction, not KAN itself. |
| H03 | TESTED — NEGATIVE for simple time-scheduled freezing; broader plasticity NOT_VERIFIED | Intermittent structural plasticity: free exploration early, freeze when stable, re-optimize only on new tasks/degradation; initial exploration, fixation, anomaly detection, re-adaptation. |
| H04 | NARROW PROXY SUPPORTED; circuit-level causal aggregation NOT_VERIFIED | Functional aggregation reward: reward reducing duplicated same-function computation; activation-shape similarity alone is not sufficient; evaluate actual computational dependency and causal function. |
| H05 | TESTED — NEGATIVE output-specialization probe; autonomous formation NOT_VERIFIED | Specialist circuits form autonomously according to computational demand; no explicit MoE router or predefined experts; conditions for formation/non-formation. |
| H06 | NARROW WIRING PROXY TESTED; full movement-cost/sharing hypothesis NOT_VERIFIED | Information-movement cost with shared specialist circuits: compare duplication vs transport cost; share circuits when total cost is lower; operational definition of movement cost in fully connected ARC is the key unresolved problem. |
| H07 | TESTED — NEGATIVE for distinct specialist overlap; functional intermediate regions NOT_VERIFIED | Overlapping/intermediate specialist regions: multiple operations can share intermediate or partially overlapping regions; full exclusivity is not required. |
| H08 | NARROW MULTI-TASK TRANSFER PROBE SUPPORTED; broad autonomous formation NOT_VERIFIED | Autonomous formation of a computational basis: frequently used operation primitives emerge; number, type, scale unspecified; may be unnamed by known math functions; study definition, generative capacity, independence, equivalence, resource cost. |
| H09 | NARROW TRANSFER SUPPORTED; composite-circuit specialization NOT_VERIFIED | Composite-operation specialist circuits: combine acquired basis functions into new computations and specialize frequently reused composites; computation capability accumulates. |
| H10 | MINIMAL JEPA PROXY NEGATIVE; ARC adaptation NOT_VERIFIED | JEPA-type common computational-structure learning: use JEPA/Platonic Representation Hypothesis ideas to discover common operations behind different computational demands; distinguish representation agreement from computation-function agreement. |
| H11 | MINIMAL TOKEN-I/O PROTOTYPE NEGATIVE; language NOT_VERIFIED | Apply ARC to next-token prediction: combine temporal state updates and repeated reuse of specialist circuits; test first on artificial grammar, long-range dependencies, symbol manipulation, variable retention, then natural language; current ARC one-shot input/fixed scalar output needs a separate token-input/vocabulary-output design. |
| H12 | TESTED — NEGATIVE for frozen K1 inference; TARGETS NOT_ACHIEVED | Tolerate training cost to maximize inference efficiency; recover training search cost through inference reuse; optional conversion of learned splines to low-degree polynomials; long-term targets vs equal-quality Transformer: parameters <=1/10, inference MACs <=1/10, measured inference speed >=3x (targets explicitly not achieved). |
| H13 | PARTIAL — arithmetic verified, capability not verified | KV-cache-free context processing: store past information in a fixed-size recurrent state; memory formula `M_KV = 2 L S D_KV b`, `M_ARC = N b`; Transformer `O(S)` vs ARC `O(1)` for fixed dimensions; example `4.00 GiB` vs `8.0 KiB`; measure memory and inference-time change with context; compare Transformer, Looped Transformer, Mamba, RWKV, prior ARC; preserve long-range dependency, exact retrieval, memory retention, context understanding. |
| H14 | NARROW PROXY SUPPORTED; required-width/internal-time reduction NOT_VERIFIED | Reward-driven autonomous optimization of computation paths: with reward shaping, reduce required width/internal time at equal accuracy. |
| H15 | MINIMAL PILOTS ONLY; full superiority NOT_VERIFIED | Resource-efficiency superiority over Looped Transformer at equal quality on identical hardware. |
| H16 | BOUNDED V1 MIXED; broad H16/R18 NOT_VERIFIED | Independent synchronization mechanism with its own state/parameters learning ARC temporal/frequency/spectral/phase relations, coordinating the computational circuit as a coupled dynamical system (not in-ARC spectrum regularization); test information transfer, functional separation, computation order, retention, circuit reuse, composite operations; compare always-on / when-needed / train-only modes and same-capacity/phase-broken/sync-cut controls. |

## R01–R17: research goal ledger の状態（同ファイル）

| ID | 状態 | 目的（要約） |
|---|---|---|
| R01 | PARTIAL | Explain why simple computations can be hard and complex ones easy; relations among activation, state transition, circuit structure, expressivity, optimization. |
| R02 | PARTIAL — implementation-specific | Autonomous acquisition of operation elements beyond fixed activations; KAN/splines as a start only; suitable function representation for expressivity, learnability, inference efficiency. |
| R03 | NEGATIVE narrow probe; NOT_VERIFIED | Autonomous specialist-circuit formation without human-specified type/count; conditions for formation vs non-formation; no explicit router/predefined experts. |
| R04 | PARTIAL — narrow analogue | Aggregate duplicate same-function computations without functional loss; study functional equivalence, redundancy, shareability rather than activation-shape similarity. |
| R05 | NARROW WIRING PROXY ONLY; full goal NOT_VERIFIED | Operationalize information-movement cost in a fully connected network; compare new-circuit build, duplication, movement, result transport, sharing benefit, contention; when centralize vs decentralize. |
| R06 | NEGATIVE narrow probe; NOT_VERIFIED | Overlapping and intermediate specialist regions; optimal relation between full and partial specialization. |
| R07 | NARROW MULTI-TASK TRANSFER PROBE SUPPORTED; broad autonomous basis NOT_VERIFIED | Autonomous formation of reusable computational basis with unspecified type, count, location, scale; unnamed operations; mathematical definition, generative capacity, independence, equivalence, resource. |
| R08 | NARROW TRANSFER ONLY; hierarchical/specialist growth NOT_VERIFIED | Hierarchical growth: composites become new specialist circuits recursively; accumulated reusable computation capability. |
| R09 | NEGATIVE narrow test; NOT_VERIFIED for autonomous/anomaly-triggered plasticity | Intermittent structural plasticity: exploration, stabilization, fixation, anomaly detection, re-adaptation; decide what/when/how much to reorganize. |
| R10 | PARTIAL narrow reward evidence; full goal NOT_VERIFIED | Reward design for computation-system formation, not only correct output; explore reward, loss, optimizer, curriculum, restructuring; architecture expressivity may not be the bottleneck. |
| R11 | SOURCE CHECK + NEGATIVE MINIMAL PROXY; adaptation NOT_VERIFIED | Retrieve arXiv:2610.39302, independently inspect content/mathematical premises, and test transfer of JEPA/Platonic Representation Hypothesis to discovering common computational structure; distinguish state agreement from rule agreement. |
| R12 | NARROW TRANSFER WITH FORGETTING; circuit-level cumulative reuse NOT_VERIFIED | Cumulative computation capability: reuse existing functions to reduce cost of acquiring new ones; distinguish pretraining/optimization/capacity effects from actual circuit reuse; forgetting, interference, integration, unknown composition. |
| R13 | PARTIAL — inference negative on frozen K1; compilation targets open | Separate training and inference cost: allow large training search; fix/compress/simplify learned activations, circuits and paths; treat learning as building/compiling a computer and inference as execution. |
| R14 | NOT_VERIFIED | Recursive language processing: apply ARC to next-token and latent-state prediction; separate external token time from internal computation steps; reuse mechanism across tokens/contexts; emergent grammar, semantics, memory, reasoning, counting. |
| R15 | NARROW ACCOUNTING + NEGATIVE PARITY PROTOTYPE; capability/limits NOT_VERIFIED | KV-cache-free context processing with fixed-size recurrent state; reduce context-length memory while achieving long-range dependency, exact retrieval, memory retention, context understanding; establish information-theoretic limits of fixed-capacity finite-precision state. |
| R16 | MINIMAL PILOTS ONLY; NOT_VERIFIED | Structural advantage of ARC's free recursive computation space vs Transformer, Looped Transformer, RNN, Mamba, RWKV; identify conditions where it is favorable; distinguish block iteration from learned operation-element/specialist/path formation; account for existing models' compute reuse. |
| R17 | DESCRIPTIVE 3-POINT PILOT ONLY; NOT_VERIFIED | Scaling relations among number of computation functions, parameters, state width, internal horizon, specialist count, sharing rate, movement cost; theoretical bounds and measured resource scaling, especially when shareable functions grow. |

## 最終性能目標（同ファイル section 3）

| 目標 | 状態 |
|---|---|
| Parameters <= 1/10 | NOT_ACHIEVED / NOT_MEASURED. No equal-quality Transformer comparison. Phase 2's 50% shape-coefficient reduction is 6.25% total W+shape reduction at width 56; far from 1/10 and not a Transformer comparison. |
| Inference MACs <= 1/10 | NOT_ACHIEVED / NOT_MEASURED. No MAC accounting or inference benchmark in any completed ARC-AOS study. |
| Measured inference speed >= 3x | NOT_ACHIEVED / NOT_MEASURED. No inference speed benchmark. Kernel-v1 CPU ratios are training-acquisition measurements against ARC baselines, not Transformer inference speed. |
| No Transformer-style KV cache | STRUCTURALLY POSSIBLE; ACCOUNTING VERIFIED; MODEL NOT BUILT. H13 accounting confirms the formula and conditional `O(1)` persistent-state claim under stated assumptions; no language model or context-capability result exists. |
| Cumulative computation acquisition and reuse | NOT_VERIFIED. No experiment demonstrates reuse reducing new-function acquisition cost or actual circuit sharing. |
| Autonomous formation/development of the computation system | NOT_VERIFIED. No specialist-circuit, basis, composite or intermittent-plasticity experiment has been completed. |

## docs/roadmap.md の研究方針: R1, R2, R3, R4, R5

## ルート README の証拠・未解決表

| 項目 | 状態 |
|---|---|
| Exact arithmetic, recurrence, and temporal multiplexing with sparse shared weights | Constructive existence proofs |
| Multiple different outputs from one initial state | Demonstrated on restricted arithmetic and ordered synthetic tasks |
| Automatic selection of teachers and reward times | Implemented in exploratory experiments |
| Robust acquisition of all functions as the number of parameters and teachers increases | Not established |
| Causal functional circuit reuse in learned dense models | Not established |
| Input-dependent output identification without target access | Open |
| Small natural-language imitation experiments | Tested; current results are insufficient for a language-model replacement |
| Width and acquisition speed | Fewer updates in controlled tasks; no general compute-efficiency law |
| Depth and independent first-order expressivity | Exact pure-power depth bounds and a local coefficient construction; not a trainability guarantee |

## ARC-AOS（adaptive_self_organization）の未実行フェーズ

- learning runs: 3451 started / 3451 completed
- phase_3..phase_7: NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN
- next_action (excerpt): User-authorized no-fixed-cap phase active; cumulative learning3343. Latest H06 rank-one init intervention v1: NO DIRECTION IDENTIFIED exploratory - no single one of the four gradient-subspace directions was causal in both order streams (some causal in one order only), so the robust rank-4 alignment effect from v2 requires the combined subspace or per-order directions. 2 W seeds, single alpha - exp

## 研究リスト 01–10 の状態（research/arc_lm/RESEARCH_LIST_VERIFICATION.md）

| # | 項目 | 状態 |
|---|---|---|
| 01 | Numerical-computation foundation | PARTIAL: correction helps numerically, total-cost verdict FAIL |
| 02 | Initial-condition optimization | PARTIAL (exploratory) |
| 03 | High-dimensional verification 14..896 | PARTIAL (multi-seed K<=64 to w256; K=8 seed0 to w896; step-loop to w2048) |
| 04 | Learning-method optimization | PARTIAL: GN strongly favored on its small task |
| 05 | Automatic function extraction | NOT_VERIFIED (proxy) |
| 06 | Specialized-model generation | PARTIAL: compression works for discrete accuracy, likelihood degrades |
| 07 | Self-correction mechanism | NOT_VERIFIED |
| 08 | Separation-threshold optimization | PARTIAL (negative) |
| 09 | Circuit reuse/generalization | PARTIAL |
| 10 | Physical-computing expansion | BLOCKED: requires physical analog/optical/mixed-precision hardware that only the user can provide |

## ローカルデータ・ベースライン在庫

- data files: enwik8.txt=10000000, enwik8_20m.txt=20000000, tinyshakespeare.txt=1115394
- teacher results: teacher_d128.json, teacher_smoke.json; enwik8 teacher results: []
- all-work verification recorded: {'pass': True, 'checks_passed': 658, 'checks_total': 658, 'generated_utc': '2026-12-22T02:12:15.152790+00:00'}


# Historical aggregate tables

These CSV files are exports of the supplied historical summary tables, not new experiments or raw per-run datasets. The ingestion service inserted a row-index column, which was removed here; decimal serialization can differ from the original CSV bytes. Original archives are listed in the [inventory](../../reproducibility/archive-inventory.md) and [SHA-256 manifest](../../reproducibility/SHA256SUMS.txt).

| Table | Data rows |
|---|---:|
| [time_reward_pilot.csv](time_reward_pilot.csv) | 18 |
| [time_reward_followup.csv](time_reward_followup.csv) | 16 |
| [annealing.csv](annealing.csv) | 8 |
| [annealing_timing.csv](annealing_timing.csv) | 7 |
| [point_reward.csv](point_reward.csv) | 6 |
| [point_scaling.csv](point_scaling.csv) | 20 |
| [minimal_response.csv](minimal_response.csv) | 32 |
| [micro_reward.csv](micro_reward.csv) | 60 |
| [optimizer_v1.csv](optimizer_v1.csv) | 110 |
| [optimizer_v1_extended.csv](optimizer_v1_extended.csv) | 18 |
| [scaling_v2_v3_full.csv](scaling_v2_v3_full.csv) | 124 |

Do not combine the rows across studies as if they were independent trials. Cohorts, checkpoints, aggregate views, metrics, targets, and settings differ. Consult the historical reports and experimental record for interpretation. The complete original archives remain the authoritative data sources.

# H06/R05/R12 four-task extension v2

Status: **COMPLETE under frozen criteria: `H06_PA_FOURTASK_V1_NOT_SUPPORTED` (inherited label; per-arm `H06G11_*`). Both ratio arms passed ALL FOUR task gates on ALL SIX seeds (A/B/C/D 6/6; all-four 6/6 vs reference 0/6; combined RATIO_2_1_W28 .00047122, RATIO_2_1_W56 .00029615 vs reference .24777), while the fixed-replay reference learned only A and D (B 0/6, C 0/6). They were still marked NOT_SUPPORTED because the frozen acquisition rule requires TaskD median <= reference and the reference's D median (.0002426) is exceptionally low while its B/C are unlearned (.0005178/.00038417 for the ratio arms though D passes 6/6 in all). Old-task retention and primary improved criteria were true. Replay-based verifier v2 PASS 6/6 max diff 4.4e-16.**

Four tasks A->B->C->D, 2,000 updates each (10 blocks x200); ratio 2:1 draws the oldest task twice then the others once (Phase4: A,A,B,C). Widths 28/56. Six seeds. Frozen criteria: old tasks (A,B,C pass >= ref and medians < ref), acquisition (D pass >= ref and median <= ref), primary (all-four pass >= ref and combined < ref); supported iff all three.

Result: the 2:1 schedule keeps every task at gate on every seed for four tasks, and width56 is again better; only the TaskD-median acquisition technicality blocks support (same pattern as the three-task v4/v5). Honest dual reading: 4/4 gates 6/6 is the strongest cumulative acquisition evidence in the series; the frozen median rule says NOT_SUPPORTED.

Limits: synthetic four-task quadratic proxy, width28/56, six seeds each arm, replay-based verifier (imports the frozen implementation), stored-data replay assumed free; no broad H06/R05/R12/H16/final-target claim.

# Width 387 experiment log

Pilot seed 0 uses validation only. Raw models, no EMA. Select the scale and
injection by lowest third-exit bits for uniform supervision among the tested
pairs. The original peak (.001) is included as a failed control.

After screening, compare short (cost control), sample (vary the horizon),
mix (CE on all three exits), late (more CE weight later), orbit (state return)
and ramp (new, untested combination of late emphasis, guard and delayed state
return). Freeze width 387, K6, beta 7, peak .0001, batch 32. Use seeds 1–6
and the first 8,192 windows of the new 80,000-byte test section. Do not
select seeds or checkpoints. No tuning on test. Training depth budgets per
batch sum to 24,192 steps for 384 long or 896 short updates, and 24,192 for
538 cyclic updates (179 cycles and one short update). The orbit methods
recompute one final matrix product when the state penalty is active.

Primary comparisons, defined before the multi-seed runs, on the first three
exits only. Use the same inputs throughout. A strong pass requires all of

- increasing accuracy and decreasing bits at both transitions
- increasing independent linear probe R2 at both transitions
- at least 90% retention of initially right answers at exit 2 and positive
  net repair (wrong-to-right count exceeds right-to-wrong count).

Call this replicated only for at least 5 of 6 seeds. Report each condition
and the full trajectories even on failure. A cost advantage separately needs
higher third-exit accuracy AND lower bits than short at its trained exit.
Do not count the artificially low early scores of a long-only model as
evidence of autonomous correction. Exit 3 (prep 58) is extrapolation only.
The threshold is an engineering target, not a test of statistical significance.

## Post-screen exploration and second held-out section

After inspecting the first confirmation seeds, it looked possible to improve
the output without preserving 90% of the initially correct answers. Try 96
additional updates from the exact mix checkpoint, fresh AdamW moments and a
new sample stream. Compare plain continuation to three training-time
consistency terms at strengths 4 and 16. Select only on seed 0 validation.
Among the six new candidates with retention at least .90, positive net repair
and last accuracy at least .3989 (the starting mix first-exit accuracy),
choose the smallest exit-2 bits. If none qualifies, maximize retention among
those with positive net repair, breaking ties by lower bits. If all have
nonpositive net repair, report the highest retention as a negative result.

Re-evaluate start, plain and the selected rule on exactly the same fresh 8,192
windows starting at byte 260,000, seeds 1–6. These are the same six starting
models and independent new text, not six additional independent seeds.
Use the original strong-pass criterion, and separately report differences
from plain in early accuracy, late accuracy, loss, retention and net repair.
The short-model cost comparison from the main study does not apply to this
extra-training comparison.

## Sensitivity analyses

After the main results, check mix, late and orbit with 16,384 calibration
windows instead of 2,048. Compare a separate fit for each depth and a frozen
decoder fitted at prep 40. Keep the ridge scale fixed. These supplementary
results cannot change the pass rule. Include a matched continuation with
the same late weights as protect, strength zero, to isolate its regularizer.

## Retention-first stress test

The validation choice above favors exit-2 loss after clearing a retention
floor. Also check the other extreme, highest validation retention among
candidates improving accuracy from first to last (logit 16). Compare to
the same weighted CE without consistency and the loss-selected protect 4,
on a third set of 8,192 windows from byte 280,000. Reuse the checkpoints
for the two controls. Report all three methods on this section only,
including initial accuracy and loss, the original strong test, and any
cost in final accuracy relative to weighted. This is an exploratory
follow-up using the same seeds. No further winner selection.

## Readout control

After observing poor transfer of the frozen decoder to prep 58, compare
raw readout with an external running mean of all logits so far. Evaluate
the same mix, late, orbit, protect 4 checkpoints and the trained short
baseline on 8,192 windows starting at byte 300,000. Use the same diagnostic
thresholds. This changes only the readout and cannot count as an autonomous
pass. No future exits or labels enter the mean. Do not tune weights or
pick a stopping point on this section.

## Final test of transferring the running average into training

After the readout control, try one rule only. On each batch freeze a
copy of the current model's prefix-mean logits for each trained exit.
Add KL from this target distribution to that exit with weight 8 (between
the two consistency strengths above), using the same weighted CE, 96
updates and sample order as weighted. Evaluate its unaveraged output
alongside weighted, original mix and externally averaged mix on the
last unused 8,192 windows starting at byte 310,000. Keep the exact same
strong criterion, six seeds, no retuning and no further search.

# Contributing

## The merge bar for changes to play strength

A change that alters how the bot plays (a rule, a mask, a search setting, a new network) merges when it measurably
improves Heart kills:

- **Measure** win rate (Heart kills from Neow at Ascension 20) with the change and without it, on the **same seeds**
  (paired), in the same mode (greedy or `--search full`) the change is meant for.
- **Bar:** the **95 % confidence interval** of the paired difference in win rate (change minus baseline) has a
  **lower bound above 0**. A difference that cannot be told from zero does not merge yet.
- **Report** in the pull request: the seeds, n, both win rates, the difference and its 95 % CI, and how the interval was
  computed (for example the mean of the per-seed differences ± 1.96 standard errors).
- **Revert:** a merged change is reverted if a larger paired evaluation no longer clears the bar (its 95 % CI lower
  bound is 0 or below). Anyone may run that evaluation; post it on the change's pull request or a new issue.

Changes that do not alter play (bug fixes that keep every decision the same, tooling, docs) need no evaluation. A bug
fix that does change decisions needs it, like any other play change.

A pull request may be opened before it clears the bar, to invite others to measure it; say so in its description and
report honestly what has been measured so far.

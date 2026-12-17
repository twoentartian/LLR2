#!/usr/bin/env bash
# anti_ratio + train_pct sweeps for x+y mod 297, 3 seeds each.
# Batch size and epochs follow the paper's Appendix A rule for n=297 (Table 2):
#   batch = min(len(D), 65536) = 65536 > every train partition (<= 44105), so S = 1 and
#   E = max(2000, ceil(150000 / 1^1.5)) = 150000 epochs (full batch, 150k updates).
# Runs stop early once train and val accuracy both reach 0.95.
# Options (groups, DRY_RUN, JOBS, OUT_ROOT, ...): see tool/run_grokking_sweep.sh
MOD=297 BS=${BS:-65536} EPOCHS=${EPOCHS:-150000} EARLY_STOP_VAL=${EARLY_STOP_VAL:-0.95} \
    exec bash "$(dirname "${BASH_SOURCE[0]}")/run_grokking_sweep.sh" "$@"

#!/usr/bin/env bash
# K2 window, stage B: BetterBench decode, 2 starts, for the best candidate. Usage: BEST=bcq8 gw run 3000 .../w7.sh
R=/root/ink-gptq/calib/run; . $R/common.sh
arm_def "${BEST:?BEST=<arm> (the candidate that won stage A)}" || exit 1
BB_ON=1 $R/arm.sh "$BEST" "$ENVS" "$EXTRA" "1 2" 0
echo "W7DONE"

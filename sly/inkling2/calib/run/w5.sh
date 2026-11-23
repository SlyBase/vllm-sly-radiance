#!/usr/bin/env bash
# Window 5: GPTQ dense + 4-bit experts, start 2 (BetterBench only).
R=/root/ink-gptq/calib/run; . $R/common.sh
$R/arm.sh gptq-e4 "$E_E4" "$X_E4" "2" 0

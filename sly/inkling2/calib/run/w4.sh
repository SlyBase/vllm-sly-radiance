#!/usr/bin/env bash
# Window 4: GPTQ dense + 4-bit experts (start 1: KLD + BetterBench) + GPTQ dense start 2 (BetterBench only).
R=/root/ink-gptq/calib/run; . $R/common.sh
$R/arm.sh gptq-e4 "$E_E4" "$X_E4" "1" 1
$R/arm.sh gptq "$E_GPTQ" "$X_GPTQ" "2" 0

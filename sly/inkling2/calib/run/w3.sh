#!/usr/bin/env bash
# Window 3: GPTQ dense (start 1: KLD + BetterBench) + RTN control start 2 (BetterBench only).
R=/root/ink-gptq/calib/run; . $R/common.sh
$R/arm.sh gptq "$E_GPTQ" "$X_GPTQ" "1" 1
$R/arm.sh rtn "$E_RTN" "" "2" 0

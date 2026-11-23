#!/usr/bin/env bash
# Window 2: bf16 reference (KLD sets only) + RTN control (start 1: KLD + BetterBench).
R=/root/ink-gptq/calib/run; BB_ON=0 $R/arm.sh ref "" "" "1" 1
. $R/common.sh; $R/arm.sh rtn "$E_RTN" "" "1" 1

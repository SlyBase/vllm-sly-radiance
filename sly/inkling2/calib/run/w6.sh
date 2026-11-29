#!/usr/bin/env bash
# K2 window, stage A (one gw window, prod stopped): 1 start per arm, held-out KLD (120 prompts) + the 8-prompt set.
#   ref     bf16 dense (knob off)            start 1 + 2: KLD + BetterBench decode (the speed reference)
#   mx4g    MX4-GPTQ, W4A16 gemv             the prod candidate before
#   bcq8    BCQ-GPTQ, w4a8 (PSW readers)
#   bcq8e4  bcq8 + 4-bit experts (RADIANCE_INKLING2_EXPERTS4)
#   bcq16   BCQ-GPTQ, w4a16 (weight-only)    only with BCQ16=1 (K2 decides)
# Stage B (w7.sh): BetterBench decode, 2 starts, for the best candidate. Usage: gw run 5400 .../w6.sh
R=/root/ink-gptq/calib/run; . $R/common.sh
BB_ON=1 $R/arm.sh ref "$E_REF" "" "1 2" 1
for a in mx4g bcq8 bcq8e4 $([ "${BCQ16:-0}" = 1 ] && echo bcq16); do
  arm_def $a; BB_ON=0 $R/arm.sh $a "$ENVS" "$EXTRA" "1" 1
done
echo "W6DONE"

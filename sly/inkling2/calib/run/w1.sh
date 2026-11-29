#!/usr/bin/env bash
# Window 1: smoke (20k tokens, 1 clip) then the full calibration + GPTQ. Writes $D/calib/{rtn,mse,codes,report.json,
# hessians.safetensors}. Usage: gw run 2400 /root/ink-gptq/calib/run/w1.sh
. /root/ink-gptq/calib/run/common.sh
TOK=${TOK:-1000000}
check_overlay || exit 1
mkdir -p $D/calib $D/smoke
cal() { # OUTDIR EXTRA_ARGS
  run docker run --rm --name ink-gptq-calib "${BASE[@]}" "${OVERLAY[@]}" -v /root/dspark-train/runs/ink/data:/data:ro \
    -v $W:/w -v $D:/out --entrypoint python3 $IMG /w/calib/calibrate.py --model /model --data /data --util 0.85 "$@"
}
cal --out /out/smoke --tokens 20000 --clips rtn --max-minutes 5 > $D/smoke.log 2>&1; rc=$?
echo "smoke rc=$rc"; tail -5 $D/smoke.log
[ "$DRY" = 1 ] || { [ $rc = 0 ] && [ -e $D/smoke/report.json ]; } || { echo "ABORT smoke failed"; exit 1; }
cal --out /out/calib --tokens $TOK --clips rtn,mse --max-minutes 18 > $D/calib.log 2>&1; echo "calib rc=$?"; tail -8 $D/calib.log
ls -la $D/calib
echo W1DONE

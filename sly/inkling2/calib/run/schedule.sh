#!/usr/bin/env bash
# Create the detached window units on host 2408 (units ink-gptq-<n>, logs /root/ink-gptq/gw-<n>.log). A window whose
# input artifact is missing exits before `gw` takes the GPU (a prod stop costs ~5 min for nothing).
# Usage: schedule.sh N "YYYY-MM-DD HH:MM:SS UTC" [precheck-file ...]   (run scripts w<N>.sh)
N=$1; WHEN=$2; shift 2
CHECK=""; for f in "$@"; do CHECK="$CHECK test -s $f || { echo SKIP missing $f; exit 0; };"; done
LOG=/root/ink-gptq/gw-$N.log
systemd-run --unit=ink-gptq-$N --on-calendar="$WHEN" --setenv=GW_OWNER=ink-gptq-$N --setenv=GPU_WINDOW_GUESTS=1 \
  --property=StandardOutput=append:$LOG --property=StandardError=append:$LOG \
  /bin/bash -c "$CHECK exec /usr/local/bin/gw run 2400 /root/ink-gptq/calib/run/w$N.sh"

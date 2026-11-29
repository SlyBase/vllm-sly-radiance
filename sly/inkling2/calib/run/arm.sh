#!/usr/bin/env bash
# One arm, N container starts. Usage (inside a gw window):
#   arm.sh LABEL "ENV ARGS" "EXTRA DOCKER ARGS" "STARTS" "KLD_ON_START"   e.g.  arm.sh rtn "-e RADIANCE_INKLING2_MXFP4_DENSE=1" "" "1 2" 1
# Per start: server (graphs + DSpark k=7), [KLD on the KLD start], BetterBench decode (speed + tokens/update by category).
. /root/ink-gptq/calib/run/common.sh
LABEL=$1; ENVS=$2; EXTRA=$3; STARTS=${4:-1}; KLD_ON=${5:-1}; BB_ON=${BB_ON:-1}
check_overlay || exit 1
for s in $STARTS; do
  if serve_start $LABEL $s "$ENVS" "$EXTRA"; then
    grep -E "radiance.inkling2.mxfp4dense|experts4" <(docker logs $NAME 2>&1) | head -5 | cut -c1-200
    [ "$s" = "$KLD_ON" ] && kld $LABEL
    [ "$BB_ON" = 1 ] && bb $LABEL $s
  fi
  stop_server $LABEL $s
done
echo "ARM_DONE $LABEL"

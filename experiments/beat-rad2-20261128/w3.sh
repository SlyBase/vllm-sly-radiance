#!/bin/bash
# Window 3: candidate gate. Cg1 = control (1.15.2), K = candidate (overlay: only radiance_entrypoint.sh differs, no env, prod flags),
# Cg2 = control again (noise floor), PROFD = rocprofv3 decode phases c1..c8 on the control. Interleaved: Cg1 K Cg2.
W=${W:-/root/beat-rad2-20261128}; . "$W/lib.sh"
DEADLINE=${DEADLINE:-$(date -d "2026-11-29 02:30 UTC" +%s)}
IMGK=${IMGK:-vllm-sly-radiance:1.15.3-rc1-beat}
ARMS=${ARMS:-"Cg1 K Cg2 PROFD"}
trap restore EXIT
echo $$ > "$W/w3.pid"
docker image inspect "$IMGK" >/dev/null 2>&1 || { log "ABORT: image $IMGK missing"; exit 1; }
[ -n "$(ls -A $W/g1kcache/torch_compile 2>/dev/null)" ] || cp -a "$W/g1cache" "$W/g1kcache"
log "W3 START arms=[$ARMS] deadline=$DEADLINE cap=$(cat $CAP)"
for a in $ARMS; do
  [ "$(time_left)" -gt 1500 ] || { log "SKIP $a: not enough time"; continue; }
  case $a in
    Cg1)  arm_vllm Cg1 "$IMGC" "$W/g0cache" "" "" gsm660,lc64,lc150,ctxm,pfx:8000+64000+150000,mia ;;
    K)    arm_vllm K "$IMGK" "$W/g1kcache" "" "" gsm660,lc64,lc150,ctxm,pfx:8000+64000+150000,mia ;;
    Cg2)  arm_vllm Cg2 "$IMGC" "$W/g0cache" "" "" gsm660,ctxm,mia ;;
    PROFD) arm_prof PROFD "$IMGC" "$W/g0cache" decode ;;
  esac
done
log "W3 ALL DONE"

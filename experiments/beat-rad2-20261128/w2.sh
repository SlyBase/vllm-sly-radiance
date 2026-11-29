#!/bin/bash
# Window 2: paired, warm protocol. C = control 1.15.2; H1 = chunk 4096; H8 = chunk 8192 (does it start, what does it buy?);
# H13 = chunk 4096 + native batch-keyed k; C2 = control again (drift); PROFD = rocprofv3 decode phases c1..c8 on the control.
W=${W:-/root/beat-rad2-20261128}; . "$W/lib.sh"
DEADLINE=${DEADLINE:-$(date -d "2026-11-29 02:30 UTC" +%s)}
ARMS=${ARMS:-"C H1 H8 H13 C2 PROFD"}
trap restore EXIT
echo $$ > "$W/w2.pid"
mkdir -p "$W/out" "$W/g8cache"
[ -n "$(ls -A $W/g13cache/torch_compile 2>/dev/null)" ] || cp -a "$W/g1cache" "$W/g13cache"
SPEC13='{"method":"dflash","model":"/models/inkling-2-mini-dflash2","num_speculative_tokens":7,"draft_sample_method":"probabilistic","attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,2,7],[3,4,4],[5,8,3]]}'
log "W2 START arms=[$ARMS] deadline=$DEADLINE cap=$(cat $CAP)"
for a in $ARMS; do
  [ "$(time_left)" -gt 1500 ] || { log "SKIP $a: not enough time"; continue; }
  case $a in
    C)    arm_vllm C "$IMGC" "$W/g0cache" "" "" pfx,conc,ctx,mia ;;
    H1)   arm_vllm H1 "$IMGC" "$W/g1cache" "RADIANCE_INKLING2_CHUNK=4096" "" pfx,conc,ctx,mia ;;
    H8)   arm_vllm H8 "$IMGC" "$W/g8cache" "RADIANCE_INKLING2_CHUNK=8192" "" pfx,conc,ctx "$SPEC_DEFAULT" 1 ;;
    H13)  arm_vllm H13 "$IMGC" "$W/g13cache" "RADIANCE_INKLING2_CHUNK=4096" "" conc,mia "$SPEC13" ;;
    C2)   arm_vllm C2 "$IMGC" "$W/g0cache" "" "" pfx:8000+64000,conc,mia ;;
    PROFD) arm_prof PROFD "$IMGC" "$W/g0cache" decode ;;
  esac
done
log "W2 ALL DONE"

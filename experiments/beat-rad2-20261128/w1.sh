#!/bin/bash
# Window 1: baseline + attribution. rad = reference engine cold prefill + conc; C = control 1.15.2; H1 = chunk 4096;
# H3 = native batch-keyed verify width; PROF = rocprofv3 cold 64k prefill on the control config.
W=${W:-/root/beat-rad2-20261128}; . "$W/lib.sh"
DEADLINE=${DEADLINE:-$(date -d "2026-11-29 02:30 UTC" +%s)}
ARMS=${ARMS:-"rad C H1 H3 PROF"}
trap restore EXIT
echo $$ > "$W/w1.pid"
mkdir -p "$W/out" "$W/g0cache" "$W/g1cache" "$W/g3cache"
[ -d "$W/g0cache/torch_compile" ] && [ -n "$(ls -A $W/g0cache/torch_compile 2>/dev/null)" ] || for d in triton torch_compile aiter; do cp -a /root/vllm7-cache/$d "$W/g0cache/"; done
[ -n "$(ls -A $W/g3cache/torch_compile 2>/dev/null)" ] || for d in triton torch_compile aiter; do cp -a /root/vllm7-cache/$d "$W/g3cache/"; done
log "W1 START arms=[$ARMS] deadline=$DEADLINE cap=$(cat $CAP)"
for a in $ARMS; do
  [ "$(time_left)" -gt 1500 ] || { log "SKIP $a: not enough time"; continue; }
  case $a in
    rad)  arm_rad rad pfx,conc ;;
    C)    arm_vllm C "$IMGC" "$W/g0cache" "" "" pfx,conc,ctx ;;
    H1)   arm_vllm H1 "$IMGC" "$W/g1cache" "RADIANCE_INKLING2_CHUNK=4096" "" pfx,conc,ctx "$SPEC_DEFAULT" 1 ;;
    H3)   arm_vllm H3 "$IMGC" "$W/g3cache" "" "" conc '{"method":"dflash","model":"/models/inkling-2-mini-dflash2","num_speculative_tokens":7,"draft_sample_method":"probabilistic","attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,1,7],[2,2,6],[3,4,4],[5,8,3]]}' ;;
    PROF) arm_prof PROF "$IMGC" "$W/g0cache" 64000 ;;
  esac
done
log "W1 ALL DONE"

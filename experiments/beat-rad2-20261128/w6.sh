#!/bin/bash
# Quality window for the tile-only candidate T (PR 273 MoE tile 64, breakable graphs off): lc150, GSM8K-660 greedy c8 and c1; control K gsm c8.
W=${W:-/root/beat-rad2-20261128}; . "$W/lib.sh"; OWNER=daidalos-h5
DEADLINE=${DEADLINE:-$(date -d "2026-11-29 02:30 UTC" +%s)}
IMGK=vllm-sly-radiance:1.15.3-rc1-beat; IMG5=vllm-sly-radiance:1.15.3-h5
trap restore EXIT
echo $$ > "$W/w6.pid"
for i in $IMGK $IMG5; do docker image inspect $i >/dev/null 2>&1 || { log "ABORT: image $i missing"; exit 1; }; done
gsmc(){ local n=$1 c=$2 o=$W/out/$1/gsm$2; mkdir -p $o
  ( cd $o && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 run_py "$n gsm660c$c" "$o/lm" /root/lmeval-venv/bin/lm_eval --model local-chat-completions \
    --model_args "model=inkling2-mini,base_url=http://127.0.0.1:8001/v1/chat/completions,num_concurrent=$c,max_retries=3,timeout=600" \
    --tasks gsm8k_cot_zeroshot --limit 660 --apply_chat_template --gen_kwargs temperature=0,max_gen_toks=4096 --output_path $o --log_samples )
  tail -n 5 $o/lm.txt | cut -c1-200 | sed "s/^/$n gsmc$c: /" >> $W/progress.log; }
q_arm(){ local n=$1 img=$2 cache=$3 env=$4; shift 4
  [ "$(time_left)" -gt 2400 ] || { log "SKIP $n: not enough time"; return; }
  acquire || return 1
  log "=== ARM $n START img=$img env=[$env] left=$(time_left)s ==="
  boot_vllm $n $img $cache "$env" "" "$SPEC_DEFAULT" || { ledger $n 1 boot-failed; stop_vllm $n; return 1; }
  vllm_proof $n
  for s in "$@"; do case $s in lc150) suite_vllm $n lc150 ;; gsm8) gsmc $n 8 ;; gsm1) gsmc $n 1 ;; esac; done
  stop_vllm $n; ledger $n 0 done; log "=== ARM $n DONE ==="; }
log "W6 START cap=$(cat $CAP) deadline=$DEADLINE"
q_arm QT $IMG5 $W/g5tcache "VLLM_USE_BREAKABLE_CUDAGRAPH=0" gsm8 gsm1 lc150
q_arm QK $IMGK $W/g1kcache "" gsm8
log "W6 ALL DONE"

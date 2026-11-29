#!/bin/bash
# H5 window: K (1.15.3 candidate) vs H5 (K + PR 273 breakable graphs + MoE tile 64), interleaved K H5 K2 H5b.
# Quality (lc150, GSM8K-660 c8 + c1) runs on H5b only if the pre-set rule passes.
W=${W:-/root/beat-rad2-20261128}; . "$W/lib.sh"; OWNER=daidalos-h5
DEADLINE=${DEADLINE:-$(date -d "2026-11-29 02:30 UTC" +%s)}
IMGK=vllm-sly-radiance:1.15.3-rc1-beat; IMG5=vllm-sly-radiance:1.15.3-h5
ARMS=${ARMS:-"K H5 K2 H5b"}
trap restore EXIT
echo $$ > "$W/w5.pid"
for i in $IMGK $IMG5; do docker image inspect $i >/dev/null 2>&1 || { log "ABORT: image $i missing"; exit 1; }; done
mkdir -p $W/g5cache
PERF="conc,mia,pfx:8000+64000"
rule(){ python3 -I $W/rule.py $W/out; }
gsmc(){ local n=$1 c=$2 o=$W/out/$1/gsm$2; mkdir -p $o
  ( cd $o && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 run_py "$n gsm660c$c" "$o/lm" /root/lmeval-venv/bin/lm_eval --model local-chat-completions \
    --model_args "model=inkling2-mini,base_url=http://127.0.0.1:8001/v1/chat/completions,num_concurrent=$c,max_retries=3,timeout=600" \
    --tasks gsm8k_cot_zeroshot --limit 660 --apply_chat_template --gen_kwargs temperature=0,max_gen_toks=4096 --output_path $o --log_samples )
  tail -n 5 $o/lm.txt | cut -c1-200 | sed "s/^/$n gsmc$c: /" >> $W/progress.log; }
log "W5 START arms=[$ARMS] deadline=$DEADLINE cap=$(cat $CAP)"
for a in $ARMS; do
  [ "$(time_left)" -gt 1500 ] || { log "SKIP $a: not enough time"; continue; }
  case $a in
    K|K2) arm_vllm $a $IMGK $W/g1kcache "" "" "$PERF,gg" ;;
    T)    arm_vllm T $IMG5 $W/g5tcache "VLLM_USE_BREAKABLE_CUDAGRAPH=0" "" "$PERF,gg" "$SPEC_DEFAULT" 1 ;;
    T2)   arm_vllm T2 $IMG5 $W/g5tcache "VLLM_USE_BREAKABLE_CUDAGRAPH=0" "" "$PERF,gg" ;;
    K3)   arm_vllm K3 $IMGK $W/g1kcache "" "" "$PERF,gg" ;;
    H5)   arm_vllm H5 $IMG5 $W/g5cache "" "" "$PERF,gg" "$SPEC_DEFAULT" 1 ;;
    H5b)  acquire || continue
          log "=== ARM H5b START img=$IMG5 left=$(time_left)s ==="
          boot_vllm H5b $IMG5 $W/g5cache "" "" "$SPEC_DEFAULT" || { ledger H5b 1 boot-failed; stop_vllm H5b; continue; }
          vllm_proof H5b; suite_vllm H5b "$PERF,gg"
          rule > $W/out/RULE.txt 2>&1; log "RULE: $(tr '\n' '|' < $W/out/RULE.txt)"
          if grep -q "RULE PASS" $W/out/RULE.txt && [ "$(time_left)" -gt 4500 ]; then
            suite_vllm H5b "lc150"; gsmc H5b 8; gsmc H5b 1
          fi
          stop_vllm H5b; ledger H5b 0 done; log "=== ARM H5b DONE ===" ;;
  esac
done
log "W5 ALL DONE"

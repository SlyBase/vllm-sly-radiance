#!/bin/bash
# Shared window helpers (sourced). One arm = one question. Prod restore + release on EVERY exit path.
W=${W:-/root/beat-rad2-20261128}; GW=${GW:-/usr/local/sbin/gpu-window}; OWNER=daidalos-beatrad2; C=vllm-opt
CAP=${CAP:-/sys/class/drm/card0/device/hwmon/hwmon6/power1_cap}; VRAM=${VRAM:-/sys/class/drm/card0/device/mem_info_vram_used}
# Reference engine host and its bench container: host-specific, set REF_HOST / REFC / REF_START for another setup.
REFC=${REFC:-refbench}; REF_START=${REF_START:-/root/ref-bench/start.sh}
RAD=root@${REF_HOST:-192.168.178.54}; RSSH="${RSSH_CMD:-ssh} -i /root/.ssh/ai1 -o BatchMode=yes -o ConnectTimeout=10 $RAD"
IMGC=${IMGC:-ghcr.io/slybase/vllm-sly-radiance:1.15.2-rocm10.1}
SPEC_DEFAULT='{"method":"dflash","model":"/models/inkling-2-mini-dflash2","num_speculative_tokens":7,"draft_sample_method":"probabilistic","attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto"}'
ACQUIRED=0
log(){ echo "$(date -u +%H:%M:%S) $*" >> "$W/progress.log"; }
ledger(){ echo "{\"arm\":\"$1\",\"rc\":$2,\"ts\":\"$(date -u +%FT%TZ)\",\"note\":\"$3\"}" >> "$W/ledger.jsonl"; }
health(){ curl -s -m 3 -o /dev/null -w "%{http_code}" "$1/health" 2>/dev/null || true; }
wait_vram(){ local i v; for i in $(seq 1 36); do v=$(cat "$VRAM" 2>/dev/null || echo 999999999999); [ "$v" -le 1073741824 ] && return 0; sleep 5; done; log "WARN vram still $v"; return 1; }
check_210w(){ [ "$(cat $CAP)" = "210000000" ] || { log "FATAL cap $(cat $CAP)"; return 1; }; }
kill_children(){ local p; for p in $(jobs -p); do kill "$p" 2>/dev/null; done; }
restore(){
  local rc=$? h i
  kill_children
  if docker inspect "$C" >/dev/null 2>&1; then docker logs "$C" > "$W/out/last-$C.log" 2>&1; docker rm -f "$C" >/dev/null 2>&1; fi
  $RSSH "docker inspect $REFC >/dev/null 2>&1 && { docker logs $REFC > /root/ref-bench/last.log 2>&1; docker rm -f $REFC >/dev/null 2>&1; }" >/dev/null 2>&1
  if [ "$ACQUIRED" = "1" ]; then
    wait_vram
    systemctl start docker-vllm7.service >/dev/null 2>&1
    for i in $(seq 1 120); do h=$(health http://127.0.0.1:8000); [ "$h" = "200" ] && break; sleep 5; done
    systemctl start gpu-window-guard.timer >/dev/null 2>&1
    "$GW" release >> "$W/progress.log" 2>&1
    log "RESTORE rc=$rc prod health=$h cap=$(cat $CAP 2>/dev/null)"
  fi
}
acquire(){  # first call acquires and frees the card, later calls refresh (same-owner)
  local st
  "$GW" acquire "$OWNER" 14400 > "$W/out/acquire.last" 2>&1
  st=$("$GW" status); case "$st" in *"\"owner\": \"$OWNER\""*) ;; *) log "ABORT not owner: $st"; return 1;; esac
  if [ "$ACQUIRED" = "0" ]; then
    ACQUIRED=1; systemctl stop gpu-window-guard.timer; systemctl stop docker-vllm7.service; docker rm -f "$C" >/dev/null 2>&1
    wait_vram || return 1
  fi
  check_210w
}
time_left(){ echo $(( DEADLINE - $(date +%s) )); }
# boot_vllm NAME IMG CACHE_DIR "ENV1 ENV2" "EXTRA ARGS" [SPEC_JSON]   -> 0 healthy, 1 dead/timeout
boot_vllm(){
  local name=$1 img=$2 cd=$3 envs=$4 extra=$5 spec=${6:-$SPEC_DEFAULT} e=() i h kv
  mkdir -p "$cd/triton" "$cd/torch_compile" "$cd/aiter"
  for kv in $envs; do e+=(-e "$kv"); done
  docker rm -f "$C" >/dev/null 2>&1
  # shellcheck disable=SC2086
  docker run -d --name "$C" --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 993 --security-opt seccomp=unconfined --ipc=host \
    -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 -e GPU_MAX_HW_QUEUES=1 "${e[@]}" -p 8001:8000 \
    -v /root/hf-cache:/root/.cache/huggingface -v /root/inkling2-mini:/model:ro -v /root/dflash2-ink/model:/models/inkling-2-mini-dflash2:ro \
    -v "$cd/triton":/root/.triton -v "$cd/torch_compile":/root/.cache/vllm/torch_compile_cache -v "$cd/aiter":/root/.aiter \
    "$img" --model /model --served-model-name inkling2-mini --max-model-len 307200 --gpu-memory-utilization 0.92 --kv-cache-dtype fp8 --port 8000 \
    --max-num-seqs 8 --no-async-scheduling --enable-prefix-caching --limit-mm-per-prompt '{"image":0}' --reasoning-parser inkling \
    --enable-auto-tool-choice --tool-call-parser inkling --default-chat-template-kwargs '{"reasoning_effort":"medium"}' \
    --speculative-config "$spec" $extra >/dev/null || return 1
  for i in $(seq 1 120); do
    [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = "true" ] || { log "$name container died during startup"; docker logs "$C" > "$W/out/$name.dead.log" 2>&1; return 1; }
    h=$(health http://127.0.0.1:8001); [ "$h" = "200" ] && return 0
    sleep 5
  done
  log "$name startup timeout"; return 1
}
stop_vllm(){ docker logs "$C" > "$W/out/$1.server.log" 2>&1; docker rm -f "$C" >/dev/null 2>&1; wait_vram; }
vllm_proof(){  # NAME: env + KV + chunk proof lines
  local o=$W/out/$1; mkdir -p "$o"
  docker exec "$C" sh -c 'tr "\0" "\n" < /proc/1/environ' | grep -E '^(RADIANCE_INKLING2|GPU_|VLLM)' | sort > "$o/env-proof.txt"
  docker logs "$C" 2>&1 | grep -a -E "GPU KV cache size|Maximum concurrency|max_num_scheduled_tokens|Memory after warmup|kv-cache-memory|dynamic" | head -12 > "$o/hooks.txt"
  log "$1 proof: $(tr '\n' '|' < "$o/hooks.txt" | cut -c1-400)"
}
# run_py NAME OUTFILE cmd...  (timeout 40 min)
run_py(){ local n=$1 o=$2; shift 2; timeout 2400 "$@" > "$o.txt" 2>&1; local rc=$?; log "$n rc=$rc"; return $rc; }
suite_vllm(){  # NAME SUITES(comma: pfx,conc,ctx,mia)
  local n=$1 s=$2 o=$W/out/$1 u=http://127.0.0.1:8001 st; mkdir -p "$o"
  for st in ${s//,/ }; do
    local k=${st%%:*} v=${st#*:}  # suite or suite:arg (pfx:2000+8000 = depths)
    case "$k" in
      pfx) local d=${v//+/,}; [ "$v" = "$st" ] && d=2000,8000,32000,64000,150000
           run_py "$n pfx" "$o/pfx" python3 -I $W/pfx.py $u "$o/pfx.json" inkling2-mini --prompts $W/prompts.json --vllm-metrics --runs 3 --depths "$d" ;;
      conc) run_py "$n conc" "$o/conc" python3 -I $W/conc2.py $u "$o/conc.json" inkling2-mini ;;
      concx) run_py "$n concx" "$o/concx" python3 -I $W/conc2.py $u "$o/concx.json" inkling2-mini --levels ${v//+/,} --reps ${CONCX_REPS:-8} ;;  # concx:2+4+8
      ctx) run_py "$n ctx" "$o/ctx" python3 -I /root/defaults/ctxbench.py $u "$o/ctx.json" ;;
      mia) run_py "$n mia" "$o/mia" python3 -I /root/ink-200/ttft/mia_decode.py $u inkling2-mini "$o/mia.json" --tokens 400 --reps 3 ;;
      ctxm) run_py "$n ctxm" "$o/ctxm" python3 -I $W/ctxm.py $u "$o/ctxm.json" inkling2-mini $W/prompts.json ;;
      lc64) run_py "$n lc64" "$o/lc64" python3 -I /root/mbt3/lc.py $u "$o/lc64.json" 64000 100 ;;
      lc150) run_py "$n lc150" "$o/lc150" python3 -I /root/mbt3/lc.py $u "$o/lc150.json" 150000 100 ;;
      gsm660) mkdir -p "$o/gsm"; ( cd "$o" && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 run_py "$n gsm660" "$o/gsm660" /root/lmeval-venv/bin/lm_eval --model local-chat-completions \
                --model_args "model=inkling2-mini,base_url=$u/v1/chat/completions,num_concurrent=16,max_retries=3,timeout=600" \
                --tasks gsm8k_cot_zeroshot --limit 660 --apply_chat_template --gen_kwargs temperature=0,max_gen_toks=4096 --output_path "$o/gsm" --log_samples ) ;;
    esac
    tail -n 6 "$o/$k.txt" | cut -c1-300 | sed "s/^/$n $k: /" >> "$W/progress.log"
  done
}
# arm_vllm NAME IMG CACHE "ENV" "ARGS" SUITES [SPEC] [DOUBLE=0]
arm_vllm(){
  local name=$1 img=$2 cd=$3 envs=$4 extra=$5 suites=$6 spec=${7:-$SPEC_DEFAULT} dbl=${8:-0}
  acquire || return 1
  log "=== ARM $name START img=$img env=[$envs] args=[$extra] left=$(time_left)s ==="
  boot_vllm "$name" "$img" "$cd" "$envs" "$extra" "$spec" || { ledger "$name" 1 boot-failed; stop_vllm "$name"; return 1; }
  if [ "$dbl" = "1" ]; then log "$name first boot done (fresh compile), rebooting for stable KV"; vllm_proof "$name-boot1"; stop_vllm "$name-boot1"; acquire || return 1
    boot_vllm "$name" "$img" "$cd" "$envs" "$extra" "$spec" || { ledger "$name" 1 boot2-failed; stop_vllm "$name"; return 1; }; fi
  vllm_proof "$name"
  suite_vllm "$name" "$suites"
  echo "T=$(cat /sys/class/drm/card0/device/hwmon/hwmon*/temp2_input 2>/dev/null | head -1) fan=$(cat /sys/class/drm/card0/device/hwmon/hwmon*/fan1_input 2>/dev/null | head -1) power=$(cat $CAP)" > "$W/out/$name/hw.txt"
  stop_vllm "$name"; ledger "$name" 0 "$suites"; log "=== ARM $name DONE ==="
}
arm_rad(){  # NAME SUITES(pfx,conc)
  local name=$1 s=$2 o=$W/out/$1 u=http://192.168.178.54:8000 i h st
  mkdir -p "$o"; acquire || return 1
  log "=== ARM $name START (reference engine on 2413) left=$(time_left)s ==="
  $RSSH "sh $REF_START" >/dev/null 2>&1 || { ledger "$name" 1 start-failed; return 1; }
  for i in $(seq 1 120); do
    $RSSH "docker inspect -f '{{.State.Running}}' $REFC" 2>/dev/null | grep -Fx true >/dev/null || { log "$name container died"; $RSSH "docker logs $REFC" > "$o/dead.log" 2>&1; ledger "$name" 1 died; return 1; }
    h=$(health $u); [ "$h" = "200" ] && break; sleep 5
  done
  [ "$h" = "200" ] || { ledger "$name" 1 health-timeout; return 1; }
  for i in $(seq 1 30); do   # health 200 is not ready: wait for one real completion
    curl -s -m 60 $u/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"inkling2-mini","messages":[{"role":"user","content":"hi"}],"max_tokens":8}' | grep -F '"choices"' >/dev/null && break; sleep 5
  done
  for st in ${s//,/ }; do
    case "$st" in
      pfx) run_py "$name pfx" "$o/pfx" python3 -I $W/pfx.py $u "$o/pfx.json" inkling2-mini --prompts $W/prompts.json ;;
      conc) run_py "$name conc" "$o/conc" python3 -I $W/conc2.py $u "$o/conc.json" inkling2-mini ;;
    esac
    tail -n 6 "$o/$st.txt" | cut -c1-300 | sed "s/^/$name $st: /" >> "$W/progress.log"
  done
  $RSSH "docker logs $REFC" > "$o/server.log" 2>&1; $RSSH "docker rm -f $REFC" >/dev/null 2>&1; wait_vram
  ledger "$name" 0 "$s"; log "=== ARM $name DONE ==="
}
# arm_prof NAME IMG CACHE DEPTH : rocprofv3 kernel trace of two cold prefills at DEPTH
arm_prof(){  # NAME IMG CACHE DEPTH|decode
  local name=$1 img=$2 cd=$3 depth=$4 o=$W/out/$1 i; mkdir -p "$o/prof"; acquire || return 1
  log "=== ARM $name START (rocprofv3, depth $depth) left=$(time_left)s ==="
  docker rm -f "$C" >/dev/null 2>&1
  docker run -d --name "$C" --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 993 --security-opt seccomp=unconfined --ipc=host \
    -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 -e GPU_MAX_HW_QUEUES=1 -p 8001:8000 \
    -v /root/hf-cache:/root/.cache/huggingface -v /root/inkling2-mini:/model:ro -v /root/dflash2-ink/model:/models/inkling-2-mini-dflash2:ro \
    -v "$cd/triton":/root/.triton -v "$cd/torch_compile":/root/.cache/vllm/torch_compile_cache -v "$cd/aiter":/root/.aiter -v "$o/prof":/prof \
    --entrypoint rocprofv3 "$img" --kernel-trace --stats --output-format csv -d /prof -o p -- /opt/radiance_entrypoint.sh \
    --model /model --served-model-name inkling2-mini --max-model-len 307200 --gpu-memory-utilization 0.92 --kv-cache-dtype fp8 --port 8000 \
    --max-num-seqs 8 --no-async-scheduling --enable-prefix-caching --limit-mm-per-prompt '{"image":0}' --reasoning-parser inkling \
    --enable-auto-tool-choice --tool-call-parser inkling --default-chat-template-kwargs '{"reasoning_effort":"medium"}' \
    --speculative-config "$SPEC_DEFAULT" >/dev/null || return 1
  for i in $(seq 1 180); do
    [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = "true" ] || { log "$name died"; docker logs "$C" > "$o/dead.log" 2>&1; ledger "$name" 1 died; return 1; }
    [ "$(health http://127.0.0.1:8001)" = "200" ] && break; sleep 5
  done
  if [ "$depth" = decode ]; then timeout 2400 python3 -I $W/profdec.py http://127.0.0.1:8001 inkling2-mini "$o/marks.json" > "$o/probe.txt" 2>&1 & wait $!
  else timeout 2400 python3 -I $W/profmark.py http://127.0.0.1:8001 inkling2-mini $W/prompts.json "$o/marks.json" "$depth" > "$o/probe.txt" 2>&1 & wait $!; fi; log "$name probe rc=$?"
  docker kill -s INT "$C" >/dev/null; sleep 90
  docker logs "$C" > "$o/server.log" 2>&1; docker rm -f "$C" >/dev/null 2>&1; wait_vram
  if [ "$depth" = decode ]; then python3 -I $W/decphases.py "$o/prof/p_kernel_trace.csv" "$o/marks.json" > "$o/analysis.md" 2>&1
  else python3 /root/ink-prefill/analyze_prefill_trace.py "$o/prof" "$o/marks.json" > "$o/analysis.md" 2>&1; fi; log "$name analysis rc=$? $(head -3 "$o/analysis.md" | tr '\n' '|' | cut -c1-200)"
  local prc=0; [ -s "$o/marks.json" ] && [ -s "$o/analysis.md" ] && ! grep -q Traceback "$o/analysis.md" || prc=1
  ledger "$name" $prc "prof $depth"; log "=== ARM $name DONE rc=$prc ==="
}

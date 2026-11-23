#!/usr/bin/env bash
# Shared pieces of the ink-gptq window scripts (host 2408, run INSIDE an open `gw` window; never touches prod,
# the power cap or other agents' containers: own container name, port 8001).
#   IMG   image under test (default vllm-sly-radiance:ink-k7); the overlay below puts this branch's files over it
#   W     /root/ink-gptq (scripts + overlay), D /root/ink-gptq/data (artifacts, on the ext4 volume)
set -u
IMG=${IMG:-vllm-sly-radiance:ink-k7}
W=/root/ink-gptq; D=/root/hf-cache/ink-gptq   # D: artifacts on the ext4 volume ($W/data is a symlink to it)
SP=/opt/vllm/lib/python3.12/site-packages
DRY=${DRY:-0}
NAME=ink-gptq-test
OVERLAY=(-v $W/radiance_inkling2_mxfp4dense.py:$SP/radiance_inkling2_mxfp4dense.py:ro
         -v $W/radiance_inkling2_experts4.py:$SP/radiance_inkling2_experts4.py:ro
         -v $W/ovr/vllm/models/inkling2/quant_config.py:$SP/vllm/models/inkling2/quant_config.py:ro
         -v $W/ovr/vllm/models/inkling2/nvidia/model.py:$SP/vllm/models/inkling2/nvidia/model.py:ro)
BASE=(--device /dev/kfd --device /dev/dri --group-add video --ipc=host --shm-size 16g -e GPU_MAX_HW_QUEUES=1
      -v /root/inkling2-mini:/model:ro -v /root/ink/cache/triton:/root/.triton)

run() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }

# md5 of the overlay files must equal the repo's (set by the deploy step in $W/overlay.md5)
check_overlay() {
  (cd $W && md5sum -c overlay.md5 >/dev/null) || { echo "ABORT overlay md5 differs"; return 1; }
  python3 -m py_compile $W/radiance_inkling2_mxfp4dense.py $W/radiance_inkling2_experts4.py \
    $W/ovr/vllm/models/inkling2/quant_config.py $W/ovr/vllm/models/inkling2/nvidia/model.py || return 1
}

# serve_start LABEL START "ENV ARGS..." "EXTRA DOCKER ARGS..." : graphs + DSpark k=7, prod-comparison config
serve_start() {
  local label=$1 start=$2 envs=$3 extra=$4 o=$D/$1
  mkdir -p $o
  run docker rm -f $NAME >/dev/null 2>&1
  # shellcheck disable=SC2086
  run docker run -d --name $NAME "${BASE[@]}" "${OVERLAY[@]}" $envs $extra -p 8001:8000 \
    --entrypoint vllm $IMG serve /model --served-model-name inkling --max-model-len 65536 \
    --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"image":0}' --no-enable-prefix-caching \
    --no-async-scheduling --reasoning-parser inkling \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
    > $o/cid-$start.txt
  echo "$IMG | $envs | $extra" > $o/cmd-$start.txt
  [ "$DRY" = 1 ] && return 0
  local i s c
  for i in $(seq 1 150); do sleep 10
    s=$(docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null); c=$(curl -s -o /dev/null -w '%{http_code}' localhost:8001/health)
    [ "$s" != running ] && { echo "$label start$start DEAD $((i*10))s"; docker logs $NAME > $o/server-$start.log 2>&1; tail -25 $o/server-$start.log; return 1; }
    [ "$c" = 200 ] && { echo "$label start$start healthy $((i*10))s"; return 0; }
  done
  echo "$label start$start TIMEOUT"; return 1
}

# bb LABEL START : BetterBench decode (the prod-comparison config of win_bb6.sh), then the per-category summary
bb() {
  local o=$D/$1
  [ "$DRY" = 1 ] && { echo "DRY: bb $1 $2"; return 0; }
  cat /sys/class/drm/card0/device/hwmon/hwmon*/power1_cap > $o/power-$2.txt 2>/dev/null
  curl -s localhost:8001/metrics > $o/metrics-pre-$2.txt
  (cd /root/betterbench && timeout 1500 python3 -u -c "
import sys
from betterbench.cli import main
sys.argv=['bb','run','--endpoint','http://127.0.0.1:8001/v1','--model','inkling','--config','config/default.json','--decode','--seed','42','--no-html','--note','arm=$1-s$2','--note','image=$IMG','--out','$o/bb-$2.json']
main()" > $o/bb-$2.log 2>&1; echo "bb rc=$?")
  curl -s localhost:8001/metrics > $o/metrics-post-$2.txt
  python3 $W/calib/run/bb_summary.py $o/bb-$2.json | tee $o/bb-$2.summary
}

kld() { # LABEL: the 8-prompt decode_kld set and the held-out set
  local o=$D/$1
  [ "$DRY" = 1 ] && { echo "DRY: kld $1"; return 0; }
  python3 /root/ink/decode_kld.py collect $o/kld8.json http://127.0.0.1:8001 > $o/kld8.log 2>&1; echo "kld8 rc=$?"
  python3 $W/calib/kld_decode.py collect $o/kld-held.json --url http://127.0.0.1:8001 \
    --data /root/dspark-train/runs/ink/data/heldout-eval.jsonl > $o/kld-held.log 2>&1; echo "kld-held rc=$?"
}

stop_server() { run docker logs $NAME > $D/$1/server-$2.log 2>&1; run docker rm -f $NAME >/dev/null 2>&1; }

# arm definitions: env flags and extra docker args
E_RTN="-e RADIANCE_INKLING2_MXFP4_DENSE=1"
E_GPTQ="$E_RTN -e RADIANCE_INKLING2_MXFP4_DENSE_CODES=/calib/codes"; X_GPTQ="-v $D/calib:/calib:ro"
E_E4="$E_GPTQ -e RADIANCE_INKLING2_EXPERTS4=/e4"; X_E4="$X_GPTQ -v $D/experts4:/e4:ro"

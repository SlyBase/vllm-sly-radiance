#!/usr/bin/env bash
# Shared pieces of the ink-gptq window scripts (host 2408, run INSIDE an open `gw` window; never touches prod,
# the power cap or other agents' containers: own container name, port 8001).
#   IMG   image under test (default = the prod image 1.15.3); the overlay below puts this branch's files over it
#   W     /root/ink-gptq (scripts + overlay), D /root/ink-gptq/data (artifacts, on the ext4 volume)
set -u
IMG=${IMG:-vllm-sly-radiance:1.15.3-rocm10.1}
W=/root/ink-gptq; D=/root/hf-cache/ink-gptq   # D: artifacts on the ext4 volume ($W/data is a symlink to it)
SP=/opt/vllm/lib/python3.12/site-packages
DRY=${DRY:-0}
RES=${RES:-$D}; [ "$DRY" = 1 ] && RES=${RES_DRY:-/root/hf-cache/ink-gptq-dry}   # per-arm results; DRY writes elsewhere
NAME=ink-gptq-test
OVERLAY=(-v $W/radiance_inkling2_mxfp4dense.py:$SP/radiance_inkling2_mxfp4dense.py:ro
         -v $W/radiance_inkling2_experts4.py:$SP/radiance_inkling2_experts4.py:ro
         -v $W/ovr/vllm/models/inkling2/quant_config.py:$SP/vllm/models/inkling2/quant_config.py:ro
         -v $W/ovr/vllm/models/inkling2/nvidia/model.py:$SP/vllm/models/inkling2/nvidia/model.py:ro)
BASE=(--device /dev/kfd --device /dev/dri --group-add video --ipc=host --shm-size 16g -e GPU_MAX_HW_QUEUES=1
      -v /root/inkling2-mini:/model:ro -v /root/ink/cache/triton:/root/.triton
      -v /root/dflash2-ink/model:/models/inkling-2-mini-dflash2:ro -e HF_HUB_OFFLINE=1)

run() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }

# ram_headroom: drop the pve3 host page cache before a model load. The Inkling engine mmap's the
# 18 GiB model -> ~18 GiB reclaimable page cache; pve3 is overbucht (Betriebsregel Nr. 2), so a load
# on top of the running guests can host-OOM (rc137). Freeing the cache gives the load headroom.
# Non-destructive (cache regenerates); best-effort over the pve3 root key, never fatal to the window.
PVE3_KEY=${PVE3_KEY:-/root/.ssh/pve3key}
PVE3_HOST=${PVE3_HOST:-192.168.178.13}
ram_headroom() {
  [ "$DRY" = 1 ] && { echo "DRY: ram_headroom (pve3 drop_caches)"; return 0; }
  local before after
  before=$(ssh -F /dev/null -i "$PVE3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes \
    -o StrictHostKeyChecking=no -o ConnectTimeout=8 root@"$PVE3_HOST" \
    'grep MemAvailable /proc/meminfo | tr -s " " | cut -d" " -f2' 2>/dev/null)
  ssh -F /dev/null -i "$PVE3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes \
    -o StrictHostKeyChecking=no -o ConnectTimeout=8 root@"$PVE3_HOST" \
    'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null
  after=$(ssh -F /dev/null -i "$PVE3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes \
    -o StrictHostKeyChecking=no -o ConnectTimeout=8 root@"$PVE3_HOST" \
    'grep MemAvailable /proc/meminfo | tr -s " " | cut -d" " -f2' 2>/dev/null)
  echo "ram_headroom: pve3 MemAvailable ${before:-?} -> ${after:-?} kB"
}

# md5 of the overlay files must equal the repo's (set by the deploy step in $W/overlay.md5)
check_overlay() {
  (cd $W && md5sum -c overlay.md5 >/dev/null) || { echo "ABORT overlay md5 differs"; return 1; }
  python3 -m py_compile $W/radiance_inkling2_mxfp4dense.py $W/radiance_inkling2_experts4.py \
    $W/ovr/vllm/models/inkling2/quant_config.py $W/ovr/vllm/models/inkling2/nvidia/model.py || return 1
  ram_headroom
}

# serve_start LABEL START "ENV ARGS..." "EXTRA DOCKER ARGS..." : graphs + the prod DFlash2 drafter k=7 (prod flags except
# context 65536 and prefix cache off, as in every earlier ink-gptq window)
serve_start() {
  local label=$1 start=$2 envs=$3 extra=$4 o=$RES/$1
  mkdir -p $o
  run docker rm -f $NAME >/dev/null 2>&1
  # shellcheck disable=SC2086
  run docker run -d --name $NAME "${BASE[@]}" "${OVERLAY[@]}" $envs $extra -p 8001:8000 \
    --entrypoint vllm $IMG serve /model --served-model-name inkling --max-model-len 65536 \
    --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"image":0}' --no-enable-prefix-caching \
    --kv-cache-dtype fp8 --max-num-seqs 8 --no-async-scheduling --reasoning-parser inkling \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]}' \
    --speculative-config '{"method":"dflash","model":"/models/inkling-2-mini-dflash2","num_speculative_tokens":7,"draft_sample_method":"probabilistic","attention_backend":"TRITON_ATTN","kv_cache_dtype":"auto"}' \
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
  local o=$RES/$1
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
  local o=$RES/$1
  [ "$DRY" = 1 ] && { echo "DRY: kld $1"; return 0; }
  python3 /root/ink/decode_kld.py collect $o/kld8.json http://127.0.0.1:8001 > $o/kld8.log 2>&1; echo "kld8 rc=$?"
  python3 $W/calib/kld_decode.py collect $o/kld-held.json --url http://127.0.0.1:8001 \
    --data /root/dspark-train/runs/ink/data/heldout-eval.jsonl > $o/kld-held.log 2>&1; echo "kld-held rc=$?"
}

stop_server() { run docker logs $NAME > $RES/$1/server-$2.log 2>&1; run docker rm -f $NAME >/dev/null 2>&1; }

# arm definitions: env flags and extra docker args
E_RTN="-e RADIANCE_INKLING2_MXFP4_DENSE=1"
E_GPTQ="$E_RTN -e RADIANCE_INKLING2_MXFP4_DENSE_CODES=/calib/codes"; X_GPTQ="-v $D/calib:/calib:ro"
E_E4="$E_GPTQ -e RADIANCE_INKLING2_EXPERTS4=/e4"; X_E4="$X_GPTQ -v $D/experts4:/e4:ro"

# --- K2 arms (bcq4 artifact: calib/gptq_bcq.py + build_bcq.py). The image's entrypoint defaults the dense knob to 1
# (RTN, gemv), so the bf16 reference must say =0 explicitly.
E_REF="-e RADIANCE_INKLING2_MXFP4_DENSE=0"
E_MX4G="$E_GPTQ"; X_MX4G="$X_GPTQ"                       # MX4-GPTQ codes, W4A16 HIP gemv (the prod candidate before)
E_BCQ="$E_RTN -e RADIANCE_INKLING2_MXFP4_DENSE_CODES=/bcq"; X_BCQ="-v $D/bcq:/bcq:ro"
# w4a8 on the PSW readers: fragment-order weights (WPERM), table upload, decode band 16 (docs/INKLING2-MINI.md recipe)
E_BCQ8="$E_BCQ -e RADIANCE_INKLING2_MXFP4_DENSE_MODE=w4a8 -e RADIANCE_MXFP4_WPERM=1 -e RADIANCE_MXFP4_W4A8_MIN_M=0 -e RADIANCE_MXFP4_DECODE_MAX_M=16"
E_BCQ16="$E_BCQ -e RADIANCE_INKLING2_MXFP4_DENSE_MODE=w4a16"   # weight-only quality isolation (dequant, bf16 matmul)
E_BCQ8E4="$E_BCQ8 -e RADIANCE_INKLING2_EXPERTS4=/e4"; X_BCQ8E4="$X_BCQ -v $D/experts4:/e4:ro"
# arm_def LABEL -> sets ENVS EXTRA (used by w6.sh / w7.sh)
arm_def() { case $1 in
  ref) ENVS=$E_REF; EXTRA="";; mx4g) ENVS=$E_MX4G; EXTRA=$X_MX4G;;
  bcq8) ENVS=$E_BCQ8; EXTRA=$X_BCQ;; bcq16) ENVS=$E_BCQ16; EXTRA=$X_BCQ;; bcq8e4) ENVS=$E_BCQ8E4; EXTRA=$X_BCQ8E4;;
  *) echo "unknown arm $1"; return 1;; esac; }

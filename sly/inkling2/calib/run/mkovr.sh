#!/usr/bin/env bash
# CPU only, no GPU: rebuild the experts4 overlay (ovr/ = the image's model.py + quant_config.py with ONLY the experts4
# hooks of sly/patch_inkling2_experts4.py) from the image under test, so the other opt-ins the image ships (CODA_FP4,
# MoE tile) are not reverted by a stale overlay. Usage: IMG=... REPO=<checkout on this host> mkovr.sh
. /root/ink-gptq/calib/run/common.sh
REPO=${REPO:?REPO=<checkout>}
T=$W/ovr; rm -rf $T; mkdir -p $T/vllm/models/inkling2/nvidia
for f in quant_config.py nvidia/model.py; do
  docker run --rm --entrypoint cat $IMG $SP/vllm/models/inkling2/$f > $T/vllm/models/inkling2/$f || exit 1
done
docker run --rm --entrypoint python3 -e RADIANCE_PATCH_TARGET_DIR=$T -v $T:$T -v $REPO:/repo:ro -e PYTHONPATH=/repo:/repo/sly \
  $IMG /repo/sly/patch_inkling2_experts4.py || exit 1

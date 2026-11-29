#!/usr/bin/env bash
# Put this checkout's window files where the windows read them (/root/ink-gptq) and write overlay.md5. CPU only.
# Usage: REPO=<checkout on this host> deploy.sh
REPO=${REPO:?REPO=<checkout>}; W=/root/ink-gptq; S=$REPO/sly/inkling2
mkdir -p $W/calib/run
cp -a $S/radiance_inkling2_mxfp4dense.py $S/radiance_inkling2_experts4.py $W/
cp -a $S/calib/*.py $W/calib/; cp -a $S/calib/run/* $W/calib/run/
. $W/calib/run/common.sh
REPO=$REPO bash $W/calib/run/mkovr.sh || exit 1
(cd $W && md5sum radiance_inkling2_mxfp4dense.py radiance_inkling2_experts4.py ovr/vllm/models/inkling2/quant_config.py \
  ovr/vllm/models/inkling2/nvidia/model.py > overlay.md5)
(cd $W && md5sum -c overlay.md5 >/dev/null && python3 -m py_compile radiance_inkling2_mxfp4dense.py radiance_inkling2_experts4.py \
  ovr/vllm/models/inkling2/quant_config.py ovr/vllm/models/inkling2/nvidia/model.py) && echo "deploy ok"

#!/usr/bin/env python3
"""Opt-in 4-bit experts for Inkling 2 Mini's MXFP8 layers (RADIANCE_INKLING2_EXPERTS4=<dir>).

SEPARATE from patch_inkling2_gfx12.py and patch_inkling2_mxfp4dense.py (it touches none of their hunks; it
anchors on the gfx12-patched model files, like the mxfp4dense patch, and runs after both in the Dockerfile
loop). Two hooks, both inert without the env knob (radiance_inkling2_experts4.py):

  1. quant_config.py Inkling2QuantConfig.is_mxfp8_layer: a layer whose NVFP4 re-encoding the artifact holds is
     built as an NVFP4 layer (the HIP expert kernel of layers 0-19 serves it).
  2. nvidia/model.py Inkling2ForConditionalGeneration.load_weights: the checkpoint's MXFP8 expert tensors of
     those layers are replaced by the artifact's NVFP4 tensors (+ the amax / denominator tensors).

A vLLM without models/inkling2 is a NOOP.
"""
import os
import sysconfig
from pathlib import Path

from _patchlib import apply

SP = Path(os.environ.get("RADIANCE_PATCH_TARGET_DIR") or sysconfig.get_paths()["purelib"])
ROOT = SP / "vllm/models/inkling2"


def main():
    if not ROOT.is_dir():
        print("  NOOP  inkling2 experts4: this vLLM has no models/inkling2")
        return
    apply(
        ROOT / "quant_config.py",
        "    def is_mxfp8_layer(self, layer_id: int) -> bool:\n"
        '        name = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight"\n'
        "        return name in self.mxfp8_weights\n",
        "    def is_mxfp8_layer(self, layer_id: int) -> bool:\n"
        '        name = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight"\n'
        "        if torch.version.hip and name in self.mxfp8_weights:  # opt-in 4-bit experts\n"
        "            from radiance_inkling2_experts4 import covers\n\n"
        "            if covers(name):\n"
        "                return False\n"
        "        return name in self.mxfp8_weights\n",
        "from radiance_inkling2_experts4 import covers",
        "inkling2 experts4: layers the artifact re-encodes are built as NVFP4 (opt-in)",
    )
    apply(
        ROOT / "nvidia/model.py",
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        params = dict(self.named_parameters())\n",
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
        "        if torch.version.hip:  # opt-in 4-bit experts (RADIANCE_INKLING2_EXPERTS4=<dir>)\n"
        "            from radiance_inkling2_experts4 import weights as _experts4_weights\n\n"
        "            weights = _experts4_weights(weights)\n"
        "        params = dict(self.named_parameters())\n",
        "from radiance_inkling2_experts4 import weights as _experts4_weights",
        "inkling2 experts4: swap the MXFP8 expert tensors for the NVFP4 artifact at load (opt-in)",
    )


if __name__ == "__main__":
    main()

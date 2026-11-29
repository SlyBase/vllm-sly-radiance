"""Opt-in 4-bit experts for Inkling-2-Mini's MXFP8 layers (20-23): RADIANCE_INKLING2_EXPERTS4=<dir>.

<dir>/experts4.safetensors (built once by sly/inkling2/calib/experts4.py from the checkpoint) holds those
layers' experts re-encoded in the NVFP4 layout layers 0-19 already use: w{13,2}_weight u8 [E, N, K/2],
w{13,2}_weight_scale e4m3 [E, N, K/16], w{13,2}_weight_amax [E], w{13,2}_weight_outer_scale_denominator [1],
under the checkpoint's own tensor names. Two hooks (sly/patch_inkling2_experts4.py):

  covers(name)   Inkling2QuantConfig.is_mxfp8_layer: a layer whose w13_weight is in the file is built as an
                 NVFP4 layer, so the existing HIP expert kernel (and the NVFP4 activation quantization) serve it.
  weights(it)    Inkling2ForConditionalGeneration.load_weights: the checkpoint's MXFP8 tensors of those layers are
                 replaced by the file's tensors, and the NVFP4-only ones (amax, denominator) are added.

Unset / "" / "0": both hooks are inert (weights() returns its argument). A wrong path or a foreign file fails at
the first call, i.e. at model construction, not at the first request.
"""
import os
from pathlib import Path

FORMAT = "inkling2-experts-nvfp4-v1"
_DIR = os.environ.get("RADIANCE_INKLING2_EXPERTS4", "")
ENABLED = _DIR not in ("", "0")
_file = None


def _open():
    global _file
    if _file is None:
        from safetensors import safe_open
        f = Path(_DIR) / "experts4.safetensors"
        if not f.is_file():
            raise FileNotFoundError(f"RADIANCE_INKLING2_EXPERTS4={_DIR}: {f} does not exist")
        h = safe_open(str(f), framework="pt")
        if (h.metadata() or {}).get("format") != FORMAT:
            raise ValueError(f"{f}: format {(h.metadata() or {}).get('format')!r}, want {FORMAT!r}")
        _file = h
    return _file


def covers(name: str) -> bool:
    return ENABLED and name in _open().keys()


def weights(it):
    """The checkpoint's (name, tensor) stream with the 4-bit experts of the covered layers substituted."""
    if not ENABLED:
        return it
    return _swap(it, _open())


def _swap(it, f):
    keys, seen = set(f.keys()), set()
    for name, t in it:
        if name in keys:
            seen.add(name)
            yield name, f.get_tensor(name)
        else:
            yield name, t
    for name in sorted(keys - seen):  # the NVFP4-only tensors the MXFP8 checkpoint does not have
        yield name, f.get_tensor(name)

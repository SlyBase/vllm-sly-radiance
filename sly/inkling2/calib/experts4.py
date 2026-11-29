"""MXFP8 -> NVFP4 requantization of Inkling-2-Mini's layer 20-23 experts (offline, CPU, one pass).

The checkpoint stores layers 20-23 as MXFP8 (e4m3 values + e8m0 scale per 32) and layers 0-19 as NVFP4 (e2m1 +
e4m3 scale per 16 + a per-expert amax). The hand-written HIP expert kernel streams NVFP4 at ~4 bits a weight, so
re-encoding the four MXFP8 layers into the NVFP4 layout of the other 20 halves their bytes with NO new kernel
(and the layer then also quantizes its activations to NVFP4, as layers 0-19 do).

Weight = e2m1 * scale_e4m3 * amax / 2688 (2688 = 448 * 6), amax = max |w| of the expert, exactly the
convention of the shipped NVFP4 layers (their largest block scale is 448). The scale of a 16-block is chosen
from four candidates by least squared error: the "block max -> 6" scale rounded to e4m3 and its two e4m3
neighbours, and the "block max -> 4" scale (the checkpoint's own NVFP4 weights use the first one only).

Usage: python experts4.py --ckpt /root/inkling2-mini --out /root/ink-gptq/experts4 [--layers 20 21 22 23]
"""
import argparse
import sys
from pathlib import Path

import torch

DENOMINATOR = 2688.0
FORMAT = "inkling2-experts-nvfp4-v1"
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0, 448.0).to(torch.float8_e4m3fn)


def _neighbour(s8: torch.Tensor, d: int) -> torch.Tensor:
    """The e4m3 value `d` codes above `s8` (positive finite values are monotone in their byte)."""
    b = (s8.view(torch.uint8).int() + d).clamp(0, 126)  # 126 = 448, 127 is NaN
    return b.to(torch.uint8).view(torch.float8_e4m3fn)


def _round(x: torch.Tensor, eff: torch.Tensor):
    """RTN of |x| / eff on the e2m1 grid -> (idx, dequantized magnitude)."""
    idx = torch.searchsorted(_BOUNDS, (x / eff.clamp(min=1e-30)).clamp(min=0.0)).clamp(max=7)
    return idx, _E2M1[idx] * eff


def _quantize_expert(w: torch.Tensor, search: bool):
    """fp32 [N, K] -> (packed [N, K/2] u8, scale [N, K/16] e4m3, amax)."""
    n, k = w.shape
    amax = w.abs().max()
    g = (amax / DENOMINATOR).clamp(min=1e-30)
    blocks = w.reshape(n, k // 16, 16)
    x = blocks.abs()
    bmax = x.amax(-1)
    base = _e4m3(bmax / (6.0 * g))
    cands = [base] + ([_neighbour(base, -1), _neighbour(base, 1), _e4m3(bmax / (4.0 * g))] if search else [])
    best_err, best_s, best_idx = None, None, None
    for c in cands:
        eff = (c.float() * g)[..., None]
        idx, dq = _round(x, eff)
        err = (dq - x).square().sum(-1)
        if best_err is None:
            best_err, best_s, best_idx = err, c, idx
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_s = torch.where(take, c.view(torch.uint8), best_s.view(torch.uint8)).view(torch.float8_e4m3fn)
            best_idx = torch.where(take[..., None], idx, best_idx)
    code = (best_idx | ((blocks < 0).long() << 3)).to(torch.uint8).reshape(n, k)
    return code[:, 0::2] | (code[:, 1::2] << 4), best_s, amax


@torch.no_grad()
def convert_experts(q: torch.Tensor, s: torch.Tensor, search: bool = True, experts_per_chunk: int = 8):
    """MXFP8 pool (e4m3 [E, N, K], e8m0 [E, N, K/32]) -> (packed [E, N, K/2], scale e4m3 [E, N, K/16], amax [E])."""
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8 and q.shape[-1] % 32 == 0
    packed, scale, amax = [], [], []
    for a in range(0, q.shape[0], experts_per_chunk):
        for e in range(a, min(a + experts_per_chunk, q.shape[0])):  # one expert at a time: [N, K] fp32 is 21 MB
            w = q[e].float() * torch.exp2(s[e].float() - 127.0).repeat_interleave(32, -1)
            p, sc, am = _quantize_expert(w, search)
            packed.append(p), scale.append(sc), amax.append(am)
    return torch.stack(packed), torch.stack(scale), torch.stack(amax).float()


def convert_checkpoint(ckpt, out, layers=(20, 21, 22, 23), search: bool = True) -> Path:
    """Read the MXFP8 expert tensors of `layers` from the safetensors checkpoint in `ckpt` and write
    <out>/experts4.safetensors with the NVFP4 tensors under the checkpoint's own names."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    files = sorted(Path(ckpt).glob("*.safetensors"))
    handles = {}
    for f in files:
        h = safe_open(str(f), framework="pt")
        handles.update({k: h for k in h.keys()})
    flat = {}
    for layer in layers:
        for proj in ("w13", "w2"):
            base = f"model.llm.layers.{layer}.mlp.experts.{proj}_"
            w = handles[base + "weight"].get_tensor(base + "weight")
            if w.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{base}weight is {w.dtype}, not MXFP8: layer {layer} is already 4 bit")
            p, sc, am = convert_experts(w, handles[base + "weight_scale"].get_tensor(base + "weight_scale"), search)
            flat[base + "weight"], flat[base + "weight_scale"], flat[base + "weight_amax"] = p, sc, am
            flat[base + "weight_outer_scale_denominator"] = torch.full((1,), DENOMINATOR)
            print(f"layer {layer} {proj}: {tuple(p.shape)}", file=sys.stderr, flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    target = Path(out) / "experts4.safetensors"
    save_file(flat, str(target), metadata={"format": FORMAT})
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[20, 21, 22, 23])
    a = ap.parse_args()
    print(convert_checkpoint(a.ckpt, a.out, tuple(a.layers)))


if __name__ == "__main__":
    main()

"""Offline GPTQ for the MXFP4 grid the Inkling-2 dense path reads (E2M1 codes, group-32 E8M0 scales).

Same output as the load-time RTN quantizer (radiance_inkling2_mxfp4dense.quantize_mxfp4): packed [N, K/2]
u8 + scale [K/32, N] u8, so the loader, pack_mx4 and every kernel read it unchanged. The only difference
is HOW the codes are chosen: column by column with the inverse-Hessian error feedback of GPTQ
(Frantar et al., arXiv 2210.17323) instead of independent rounding. The group scale is picked from the
error-updated weights when a group starts (the reference implementation's non-static groups).

Weights are rows (outputs) x K (inputs); H = sum x^T x over calibration tokens, [K, K]. Rows are
independent given H, so the work is chunked over rows (the 201024-row unembed fits a few GB).

Run as a script: `python gptq_mx4.py --ckpt DIR --hessians DIR --out DIR` (see main()).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import radiance_inkling2_mxfp4dense as dense  # noqa: E402  the RTN quantizer = the format's definition

GROUP = 32
# explicit fp32 everywhere: vLLM leaves bf16 as the process default dtype, and this runs in that process
_E2M1 = torch.tensor(dense._E2M1, dtype=torch.float32)


def inverse_cholesky(h: torch.Tensor, damp: float) -> torch.Tensor:
    """Upper Cholesky factor U of H^-1 (H = U^-1 U^-T ... as in GPTQ), plus the dead-column mask.
    Dead inputs (zero diagonal) get a unit diagonal; damping is relative to the mean diagonal and grows
    x10 until the factorization succeeds (few calibration tokens, massive-activation dims)."""
    hh = h.detach().cpu().double().numpy().copy()
    dead = np.diag(hh) == 0
    hh[dead, dead] = 1.0
    mean = float(np.mean(np.diag(hh)))
    for step in range(12):
        d = damp * 10 ** step if damp > 0 else (0.0 if step == 0 else 1e-6 * 10 ** step)
        try:
            lo = np.linalg.cholesky(hh + np.eye(len(hh)) * d * mean)
            break
        except np.linalg.LinAlgError:
            continue
    else:
        raise RuntimeError("Hessian is not positive definite even with 1e5 x damping")
    inv_lo = np.linalg.inv(lo)
    hinv = inv_lo.T @ inv_lo
    return torch.from_numpy(np.linalg.cholesky(hinv).T.copy()).float(), torch.from_numpy(dead)


def _round_col(col: torch.Tensor, e: torch.Tensor):
    """RTN of one column on the E2M1 grid with block exponent e [N] (scale 2^e): code [N] u8, dequant [N]."""
    s = torch.exp2(e)
    idx = torch.searchsorted(dense._BOUNDS.to(col.device), (col.abs() / s).clamp(min=0.0)).clamp(max=7)
    mag = _E2M1.to(col.device)[idx] * s
    return (idx | ((col < 0).long() << 3)).to(torch.uint8), torch.where(col < 0, -mag, mag)


def _gptq_rows(w: torch.Tensor, u: torch.Tensor, clip: str, block: int):
    """GPTQ of the weight rows `w` [n, K] (fp32, already dead-column zeroed) with factor `u` [K, K]."""
    n, k = w.shape
    w = w.clone()
    codes = torch.empty((n, k), dtype=torch.uint8, device=w.device)
    e8 = torch.empty((n, k // GROUP), dtype=torch.uint8, device=w.device)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1, err1, u1 = w[:, i1:i2].clone(), torch.zeros(n, i2 - i1, dtype=torch.float32, device=w.device), u[i1:i2, i1:i2]
        e = None
        for i in range(i2 - i1):
            if (i1 + i) % GROUP == 0:  # a new group: scale from the weights as updated so far
                _, sc, _ = dense.quantize_mxfp4(w1[:, i:i + GROUP], clip=clip)
                e8[:, (i1 + i) // GROUP] = sc[0]
                e = sc[0].float() - 127.0
            code, dq = _round_col(w1[:, i], e)
            codes[:, i1 + i] = code
            err = (w1[:, i] - dq) / u1[i, i]
            w1[:, i:] -= err[:, None] * u1[i, i:][None, :]
            err1[:, i] = err
        w[:, i2:] -= err1 @ u[i1:i2, i2:]
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, e8


@torch.no_grad()
def gptq_mx4(w: torch.Tensor, h: torch.Tensor, damp: float = 0.01, clip: str = "rtn", block: int = 128,
             rows: int = 8192):
    """bf16/fp32 weight [N, K] + Hessian [K, K] -> (packed [N, K/2] u8, scale [K/32, N] u8 E8M0)."""
    n, k = w.shape
    assert k % GROUP == 0 and block % GROUP == 0 and tuple(h.shape) == (k, k), (w.shape, h.shape)
    u, dead = inverse_cholesky(h, damp)
    dev = w.device
    u, dead = u.to(dev), dead.to(dev)
    packed, e8 = [], []
    for a in range(0, n, rows):
        wc = w[a:a + rows].float()
        wc[:, dead] = 0.0
        p, e = _gptq_rows(wc, u, clip, block)
        packed.append(p)
        e8.append(e)
    return torch.cat(packed), torch.cat(e8).T.contiguous()


def segments(n: int, calls):
    """Split rows [0, n) into runs covered by the same set of calls. `calls` = [(first row, rows)] of the
    linear() calls that were recorded on this weight; returns [(first row, rows, indices of the calls
    covering them)]. Inkling's merged qkvr is called once with the whole weight (shared input) and later
    with separate q / k / v slices (separate inputs): each row then sees the sum of its Hessians."""
    cuts = sorted({0, n, *(c for r0, m in calls for c in (r0, r0 + m))})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        cover = tuple(i for i, (r0, m) in enumerate(calls) if r0 <= a and b <= r0 + m)
        if out and out[-1][2] == cover:
            out[-1] = (out[-1][0], out[-1][1] + b - a, cover)
        else:
            out.append((a, b - a, cover))
    return out


def _segment_hessians(n: int, hessians: dict):
    """[(first row, rows, summed H or None when no call covered the rows)] of a weight with n rows."""
    calls = list(hessians)
    for r0, m, cover in segments(n, calls):
        yield r0, m, (sum(hessians[calls[i]].float() for i in cover) if cover else None)


@torch.no_grad()
def gptq_weight(w: torch.Tensor, hessians: dict, **kw):
    """`hessians` = {(first row, rows): H} recorded on weight `w`. Rows no call covered fall back to RTN."""
    packed, scale = [], []
    for r0, m, h in _segment_hessians(w.shape[0], hessians):
        if h is not None:
            p, s = gptq_mx4(w[r0:r0 + m], h.to(w.device), **kw)
        else:
            sys.stderr.write(f"gptq_mx4: rows {r0}..{r0 + m} saw no calibration input, RTN\n")
            p, s, _ = dense.quantize_mxfp4(w[r0:r0 + m], clip=kw.get("clip", "rtn"))
        packed.append(p)
        scale.append(s)
    return torch.cat(packed), torch.cat(scale, dim=1)


@torch.no_grad()
def h_error(w: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, hessians: dict, rows: int = 8192) -> float:
    """Output error of the codes in the calibration metric: sum_r (w_r - q_r) H (w_r - q_r)^T over sum_r w_r H w_r^T."""
    num = den = 0.0
    for r0, m, h in _segment_hessians(w.shape[0], hessians):
        if h is None:
            continue
        h = h.to(w.device)
        for a in range(r0, r0 + m, rows):
            b = min(a + rows, r0 + m)
            wc = w[a:b].float()
            e = wc - dense.dequant_mxfp4(packed[a:b], scale[:, a:b]).float()
            num += ((e @ h) * e).sum().item()
            den += ((wc @ h) * wc).sum().item()
    return num / den


@torch.no_grad()
def quantize_model(model, hessians: dict, out, clip: str = "rtn", damp: float = 0.01) -> dict:
    """GPTQ every target weight of `model` that saw calibration input (`hessians` from
    radiance_inkling2_mxfp4dense.hessians()), write <out>/dense.safetensors, return {name: {relH_gptq, relH_rtn}}
    (relH = output error in the calibration metric, relative to the weight's own output energy)."""
    tensors, report = {}, {}
    for name, p, _, _ in dense.target_weights(model):
        hs = hessians.get(name)
        if not hs:
            sys.stderr.write(f"gptq_mx4: {name} saw no calibration input, left to RTN at load\n")
            continue
        w = p.data
        packed, scale = gptq_weight(w, hs, clip=clip, damp=damp)
        rp, rs, _ = dense.quantize_mxfp4(w, clip="rtn")
        report[name] = {"relH_gptq": h_error(w, packed, scale, hs), "relH_rtn": h_error(w, rp, rs, hs)}
        tensors[name] = (packed.cpu(), scale.cpu())
        sys.stderr.write(f"gptq_mx4: {name} {tuple(w.shape)} relH gptq {report[name]['relH_gptq']:.4f} "
                         f"rtn {report[name]['relH_rtn']:.4f}\n")
    if tensors:
        dense.save_codes(out, tensors)
    return report

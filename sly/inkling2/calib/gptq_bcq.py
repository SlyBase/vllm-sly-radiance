"""Offline GPTQ on the BCQ grid the W4A8 fp8-WMMA kernel can read (block clustered quantization, cf. LO-BCQ
arXiv 2502.05376): a 4-bit code = sign + 3-bit magnitude index, a table of 8 e4m3 magnitudes picked per 32-block
(one of 256), a power-of-two row scale 2^(row_exp - 127).

Rows 0..15 of the 256 tables are the OCP e2m1 rows the kernel ships (e2m1 shifted down d binades): every other
MXFP4 user in the process (the drafter's linears) reads exactly those, so BCQ is a superset of MXFP4. Rows 16..255
are fitted on the weights (`fit_tables`).

Same GPTQ as gptq_mx4.py (column by column, inverse-Hessian error feedback, lazy block updates, rows chunked); only
the grid differs: per 32-block the table is chosen by MSE on the error-updated weights, then the column is rounded
to that table's nearest magnitude. The table choice / nearest rule follow bcq-quant (src/fq.py best_level, src/fq_gptq.py).

Artifact (`save_bcq`): <dir>/dense.safetensors with <name>.packed [N, K/2] u8, <name>.scale [K/32, N] u8 = table id,
<name>.row_exp [N] u8, metadata format=bcq4; <dir>/bcq_tables.pt [256, 8] float (e4m3-exact).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gptq_mx4  # noqa: E402  same dir: Hessian inverse factor + row segments are reused

GROUP, TOP, N_OCP, N_TABLES = 32, 6.0, 16, 256
FORMAT = "bcq4"
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _e4m3(t: torch.Tensor) -> torch.Tensor:
    return t.float().to(torch.float8_e4m3fn).float()


def ocp_rows() -> torch.Tensor:
    """[16, 8] the kernel's default kMag rows 0..15: e2m1 magnitudes shifted down d binades, as e4m3 bytes. Inside the
    e4m3 subnormal range (< 2^-6) the kernel's table rounds ties DOWN (row 9: 1.5 * 2^-9 -> 1), not to even: byte for
    byte is the contract, tests/test_gptq_bcq.py compares against the HIP source."""
    x = torch.tensor(_E2M1, dtype=torch.float32)[None] * torch.exp2(-torch.arange(N_OCP, dtype=torch.float32))[:, None]
    return torch.where(x < 2.0 ** -6, torch.ceil(x * 512 - 0.5) / 512 + 0.0, _e4m3(x))  # + 0.0: no -0


def make_tables(learned: torch.Tensor) -> torch.Tensor:
    """[240, 8] learned magnitudes -> the [256, 8] table: OCP rows 0..15, then the e4m3-rounded learned rows."""
    if tuple(learned.shape) != (N_TABLES - N_OCP, 8):
        raise ValueError(f"want 240 learned tables of 8 magnitudes, got {tuple(learned.shape)}")
    return torch.cat([ocp_rows(), _e4m3(learned)])


def _nearest(x: torch.Tensor, mags: torch.Tensor) -> torch.Tensor:
    """index of the nearest magnitude; x [..., 32], mags [..., 8] (same leading dims, or just [8])."""
    return (x[..., None] - mags[..., None, :]).abs().argmin(-1)


def choose_table(x: torch.Tensor, tables: torch.Tensor, chunk: int = 32):
    """x [..., 32] row-normalised magnitudes -> (table id [...], squared error [...]) by block MSE over all tables
    (bcq-quant fq.best_level)."""
    best = torch.full(x.shape[:-1], float("inf"), device=x.device)
    tid = torch.zeros(x.shape[:-1], dtype=torch.long, device=x.device)
    for s in range(0, tables.shape[0], chunk):
        tc = tables[s:s + chunk].to(x.device)
        e = ((x[..., None, None] - tc) ** 2).amin(-1).sum(-2)  # [..., chunk]
        m, a = e.min(-1)
        take = m < best
        best, tid = torch.where(take, m, best), torch.where(take, a + s, tid)
    return tid, best


def fit_tables(blocks: torch.Tensor, iters: int = 12, J: int = 15, L: int = 16, step: float = 0.25) -> torch.Tensor:
    """Lloyd fit of the 240 learned tables on `blocks` [B, 32] row-normalised magnitudes (bcq-quant fit_bcq.py with
    the OCP rows pinned: they take part in the assignment but are never moved). Init = J shapes x L quarter-binade levels."""
    base = torch.tensor([0.217, 0.670, 1.174, 1.756, 2.448, 3.300, 4.297, 6.0])  # bcq-quant's Lloyd codebook, the shape seed
    shapes = torch.stack([TOP * (base / TOP) ** (0.6 + 0.8 * j / max(J - 1, 1)) for j in range(J)])
    learned = torch.cat([shapes * 2.0 ** (-step * lv) for lv in range(L)])  # [J * L, 8]
    ocp = ocp_rows()
    for _ in range(iters):
        t = torch.cat([ocp, _e4m3(learned)])
        tid, _ = choose_table(blocks, t)
        for r in range(N_OCP, N_TABLES):
            v = blocks[tid == r]
            if v.shape[0] < 64:
                continue
            i = _nearest(v, t[r])
            num = torch.zeros(8).index_add_(0, i.flatten(), v.flatten())
            den = torch.zeros(8).index_add_(0, i.flatten(), torch.ones_like(v).flatten())
            learned[r - N_OCP] = torch.sort(torch.where(den > 0, num / den.clamp(min=1e-30), t[r])).values
    return _e4m3(learned)


def _row_scale(w: torch.Tensor):
    """pow2 row scale 2^(row_exp - 127) with row max <= 6 * scale (the top of table 0), and its biased exponent."""
    rs = torch.exp2(torch.ceil(torch.log2(w.abs().amax(1).clamp(min=1e-30) / TOP)))
    e = torch.log2(rs).round() + 127
    return rs, e.clamp(1, 254).to(torch.uint8)


def _pack(idx: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    c = idx.to(torch.uint8) | (neg.to(torch.uint8) << 3)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def rtn_bcq(w: torch.Tensor, tables: torch.Tensor):
    """w [N, K] -> (packed [N, K/2] u8, table id [K/32, N] u8, row_exp [N] u8): per-block MSE table, nearest magnitude."""
    n, k = w.shape
    w = w.float()
    rs, rexp = _row_scale(w)
    x = (w / rs[:, None]).abs().reshape(n, -1, GROUP)
    tid, _ = choose_table(x, tables)
    idx = _nearest(x, tables.to(w.device)[tid]).reshape(n, k)
    return _pack(idx, w < 0), tid.T.to(torch.uint8).contiguous(), rexp


def _gptq_rows(w: torch.Tensor, u: torch.Tensor, tables: torch.Tensor, block: int):
    n, k = w.shape
    w = w.clone()
    rs, rexp = _row_scale(w)
    idx = torch.empty((n, k), dtype=torch.long, device=w.device)
    neg = torch.empty((n, k), dtype=torch.bool, device=w.device)
    tid = torch.empty((n, k // GROUP), dtype=torch.uint8, device=w.device)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1, err1, u1 = w[:, i1:i2].clone(), torch.zeros(n, i2 - i1, dtype=torch.float32, device=w.device), u[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if (i1 + i) % GROUP == 0:  # a new group: table from the weights as updated so far
                t, _ = choose_table((w1[:, i:i + GROUP] / rs[:, None]).abs(), tables, chunk=max(1, 4096 * 32 // n))
                tid[:, (i1 + i) // GROUP] = t.to(torch.uint8)
                mags = tables.to(w.device)[t]  # [n, 8]
            col = w1[:, i]
            j = ((col / rs).abs()[:, None] - mags).abs().argmin(1)
            q = mags.gather(1, j[:, None])[:, 0] * rs * torch.where(col < 0, -1.0, 1.0)
            idx[:, i1 + i], neg[:, i1 + i] = j, col < 0
            err = (col - q) / u1[i, i]
            w1[:, i:] -= err[:, None] * u1[i, i:][None, :]
            err1[:, i] = err
        w[:, i2:] -= err1 @ u[i1:i2, i2:]
    return _pack(idx, neg), tid.T.contiguous(), rexp


@torch.no_grad()
def gptq_bcq(w: torch.Tensor, h: torch.Tensor, tables: torch.Tensor, damp: float = 0.01, block: int = 128,
             rows: int = 8192):
    """bf16/fp32 weight [N, K] + Hessian [K, K] -> (packed, table id [K/32, N], row_exp [N])."""
    n, k = w.shape
    assert k % GROUP == 0 and block % GROUP == 0 and tuple(h.shape) == (k, k), (w.shape, h.shape)
    u, dead = gptq_mx4.inverse_cholesky(h, damp)
    u, dead, tables = u.to(w.device), dead.to(w.device), tables.float().to(w.device)
    out = []
    for a in range(0, n, rows):
        wc = w[a:a + rows].float()
        wc[:, dead] = 0.0
        out.append(_gptq_rows(wc, u, tables, block))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out], dim=1), torch.cat([o[2] for o in out])


@torch.no_grad()
def gptq_bcq_weight(w: torch.Tensor, hessians: dict, tables: torch.Tensor, **kw):
    """`hessians` = {(first row, rows): H} recorded on weight `w` (see gptq_mx4.segments). Rows no call covered: RTN."""
    parts = []
    for r0, m, h in gptq_mx4._segment_hessians(w.shape[0], hessians):
        if h is None:
            sys.stderr.write(f"gptq_bcq: rows {r0}..{r0 + m} saw no calibration input, RTN\n")
            parts.append(rtn_bcq(w[r0:r0 + m], tables))
        else:
            parts.append(gptq_bcq(w[r0:r0 + m], h.to(w.device), tables, **kw))
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts], dim=1), torch.cat([p[2] for p in parts])


def dequant_bcq(packed: torch.Tensor, tid: torch.Tensor, rexp: torch.Tensor, tables: torch.Tensor) -> torch.Tensor:
    """(packed [N, K/2], table id [K/32, N], row_exp [N]) -> bf16 [N, K]: the kernel's value, exact in bf16."""
    n, kh = packed.shape
    c = torch.stack([packed & 15, packed >> 4], -1).reshape(n, kh * 2).long()
    mag = tables.float().to(packed.device).flatten()[tid.T.long().repeat_interleave(GROUP, 1) * 8 + (c & 7)]
    return (torch.where(c >= 8, -mag, mag) * torch.exp2(rexp.float() - 127.0)[:, None]).to(torch.bfloat16)


@torch.no_grad()
def h_error_bcq(w, packed, tid, rexp, tables, hessians: dict, rows: int = 8192) -> float:
    """sum_r (w_r - q_r) H (w_r - q_r)^T over sum_r w_r H w_r^T (gptq_mx4.h_error's metric) for BCQ codes."""
    num = den = 0.0
    for r0, m, h in gptq_mx4._segment_hessians(w.shape[0], hessians):
        if h is None:
            continue
        h = h.to(w.device)
        for a in range(r0, r0 + m, rows):
            b = min(a + rows, r0 + m)
            wc = w[a:b].float()
            e = wc - dequant_bcq(packed[a:b], tid[:, a:b], rexp[a:b], tables).float()
            num += ((e @ h) * e).sum().item()
            den += ((wc @ h) * wc).sum().item()
    return num / den


def save_bcq(path, tensors: dict, tables: torch.Tensor) -> None:
    """Write {weight name: (packed, table id, row_exp)} + the table as <path>/dense.safetensors + bcq_tables.pt."""
    from safetensors.torch import save_file
    flat = {}
    for name, (p, t, r) in tensors.items():
        flat[f"{name}.packed"], flat[f"{name}.scale"], flat[f"{name}.row_exp"] = p.contiguous(), t.contiguous(), r.contiguous()
    Path(path).mkdir(parents=True, exist_ok=True)
    save_file(flat, str(Path(path) / "dense.safetensors"), metadata={"format": FORMAT})
    torch.save(tables.float().contiguous(), Path(path) / "bcq_tables.pt")

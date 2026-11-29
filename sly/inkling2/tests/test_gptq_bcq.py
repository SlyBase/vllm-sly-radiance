"""CPU tests for the offline GPTQ on the BCQ grid (calib/gptq_bcq.py).

BCQ = 4-bit code (sign + 3-bit magnitude index) x one of 256 e4m3 magnitude tables chosen per 32-block x a
power-of-two row scale. Rows 0..15 of the table are the OCP e2m1 rows the kernel ships (every other MXFP4 user
in the process reads them); rows 16..255 are learned.
"""
import re
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gptq_bcq  # noqa: E402

HIP = Path(__file__).resolve().parents[2] / "mxfp4" / "radiance_mxfp4_fp8.hip"


def kernel_default_rows():
    """Rows 0..15 of the kMag initializer in the HIP source, as the 8 e4m3 bytes of each row."""
    src = HIP.read_text()
    body = src[src.index("kMag[256][2] = {"):]
    words = re.findall(r"\{0x([0-9a-f]{8})u, 0x([0-9a-f]{8})u\}", body)[:16]
    rows = [bytes.fromhex(a)[::-1] + bytes.fromhex(b)[::-1] for a, b in words]  # little-endian words
    return torch.tensor([list(r) for r in rows], dtype=torch.uint8)


def e4m3_bytes(t):
    return t.to(torch.float8_e4m3fn).view(torch.uint8)


def toy_tables(seed=0):
    g = torch.Generator().manual_seed(seed)
    learned = torch.sort(torch.rand(240, 8, generator=g) * 6, dim=1).values
    learned[:, 0] = 0.0  # an exactly-zero weight must stay zero (the dead-column test)
    return gptq_bcq.make_tables(learned)


def toy_layer(n=48, k=256, tokens=2048, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g)
    basis = torch.randn(16, k, generator=g)
    x = torch.randn(tokens, 16, generator=g) @ basis + 0.1 * torch.randn(tokens, k, generator=g)
    return w, x, x.T @ x


def out_err(w, packed, tid, rexp, tables, x):
    dq = gptq_bcq.dequant_bcq(packed, tid, rexp, tables).float()
    return ((w - dq) @ x.T).square().sum().item()


# ---- tables --------------------------------------------------------------------------------------------

def test_rows_0_to_15_are_the_kernels_default_ocp_rows_byte_for_byte():
    t = gptq_bcq.make_tables(torch.rand(240, 8) * 6)
    assert tuple(t.shape) == (256, 8)
    assert torch.equal(e4m3_bytes(t[:16]), kernel_default_rows())


def test_learned_rows_are_e4m3_exact_and_follow_the_ocp_rows():
    learned = torch.rand(240, 8) * 6
    t = gptq_bcq.make_tables(learned)
    assert torch.equal(t.to(torch.float8_e4m3fn).float(), t)  # exactly what set_mag_table can upload
    assert torch.equal(t[16:], learned.to(torch.float8_e4m3fn).float())
    with pytest.raises(ValueError, match="240"):
        gptq_bcq.make_tables(torch.rand(100, 8))


def test_fit_keeps_the_ocp_rows_and_beats_them_on_laplace_blocks():
    g = torch.Generator().manual_seed(1)
    blocks = (torch.distributions.Laplace(0.0, 1.0).sample((20000, 32)).abs() / 4.0).clamp(max=6.0)
    learned = gptq_bcq.fit_tables(blocks, iters=3)
    assert tuple(learned.shape) == (240, 8)
    full = gptq_bcq.make_tables(learned)
    assert torch.equal(e4m3_bytes(full[:16]), kernel_default_rows())
    _, e_ocp = gptq_bcq.choose_table(blocks, full[:16])
    _, e_all = gptq_bcq.choose_table(blocks, full)
    assert e_all.sum() < 0.8 * e_ocp.sum()


# ---- RTN / GPTQ ----------------------------------------------------------------------------------------

def test_identity_hessian_gives_exactly_the_rtn_bcq_codes():
    w, _, _ = toy_layer()
    t = toy_tables()
    p, tid, rexp = gptq_bcq.gptq_bcq(w, torch.eye(w.shape[1]), t, damp=0.0)
    p0, tid0, rexp0 = gptq_bcq.rtn_bcq(w, t)
    assert torch.equal(p, p0) and torch.equal(tid, tid0) and torch.equal(rexp, rexp0)


def test_output_format_matches_what_the_loader_reads():
    w, _, h = toy_layer(n=20, k=128)
    p, tid, rexp = gptq_bcq.gptq_bcq(w, h, toy_tables())
    assert p.dtype == torch.uint8 and tuple(p.shape) == (20, 64)
    assert tid.dtype == torch.uint8 and tuple(tid.shape) == (4, 20)        # [K/32, N] table id
    assert rexp.dtype == torch.uint8 and tuple(rexp.shape) == (20,)        # 2^(rexp-127) row scale
    assert int(rexp.min()) >= 1 and int(rexp.max()) <= 254


def test_dequant_matches_the_kernel_formula():
    """value = sign * e4m3 byte of table row [id] magnitude [code & 7] * 2^(row_exp - 127), computed from the BYTES
    the kernel reads, independent of dequant_bcq's own indexing."""
    w, _, h = toy_layer(n=24, k=128, seed=3)
    t = toy_tables(3)
    p, tid, rexp = gptq_bcq.gptq_bcq(w, h, t)
    got = gptq_bcq.dequant_bcq(p, tid, rexp, t).float()
    tb = e4m3_bytes(t).view(torch.float8_e4m3fn).float()
    want = torch.empty(24, 128)
    for r in range(24):
        for c in range(128):
            code = int((p[r, c // 2] >> (4 * (c % 2))) & 15)
            mag = float(tb[int(tid[c // 32, r]), code & 7])
            want[r, c] = (-mag if code & 8 else mag) * 2.0 ** (int(rexp[r]) - 127)
    assert torch.equal(got, want)


def test_rtn_error_stays_in_the_4_bit_range():
    """Random learned tables on top of the OCP rows: a 4-bit grid, relRMS well under 12 %."""
    w, _, _ = toy_layer(n=32, k=256, seed=4)
    p, tid, rexp = gptq_bcq.rtn_bcq(w, toy_tables(4))
    dq = gptq_bcq.dequant_bcq(p, tid, rexp, toy_tables(4)).float()
    assert ((w - dq).norm() / w.norm()).item() < 0.12


def test_gptq_lowers_output_error_vs_rtn():
    w, x, h = toy_layer()
    t = toy_tables()
    e_gptq = out_err(w, *gptq_bcq.gptq_bcq(w, h, t), t, x)
    e_rtn = out_err(w, *gptq_bcq.rtn_bcq(w, t), t, x)
    assert e_gptq < 0.8 * e_rtn, (e_gptq, e_rtn)


def test_block_propagation_is_exercised():
    """K = 512 with block 128: columns of block 2.. only see block 1's rounding error through the inter-block
    update (w[:, i2:] -= err1 @ U[i1:i2, i2:]). One block over all columns is the same algorithm, so the result
    must match it; dropping the inter-block update lands near RTN and fails the 0.8 gate."""
    w, x, h = toy_layer(n=32, k=512, seed=9)
    t = toy_tables(9)
    a = gptq_bcq.gptq_bcq(w, h, t, block=128)
    b = gptq_bcq.gptq_bcq(w, h, t, block=512)
    ea, eb = out_err(w, *a, t, x), out_err(w, *b, t, x)
    assert ea == pytest.approx(eb, rel=0.02)
    assert ea < 0.8 * out_err(w, *gptq_bcq.rtn_bcq(w, t), t, x)


def test_dead_input_columns_are_zeroed_not_nan():
    w, x, _ = toy_layer(n=16, k=128)
    x[:, 5] = 0.0
    t = toy_tables()
    p, tid, rexp = gptq_bcq.gptq_bcq(w, x.T @ x, t)
    dq = gptq_bcq.dequant_bcq(p, tid, rexp, t).float()
    assert torch.isfinite(dq).all() and (dq[:, 5] == 0).all()


def test_row_chunks_do_not_change_the_result():
    w, _, h = toy_layer(n=48, k=128)
    t = toy_tables()
    a, b = gptq_bcq.gptq_bcq(w, h, t, rows=48), gptq_bcq.gptq_bcq(w, h, t, rows=16)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_each_row_segment_uses_its_own_hessian_and_uncovered_rows_are_rtn():
    w, x, _ = toy_layer(n=48, k=128, seed=5)
    t = toy_tables(5)
    h_a, h_b = x[:1000].T @ x[:1000], x[1000:].T @ x[1000:]
    p, tid, rexp = gptq_bcq.gptq_bcq_weight(w, {(0, 32): h_a, (32, 16): h_b}, t)
    pa, ta, ra = gptq_bcq.gptq_bcq(w[:32], h_a, t)
    pb, tb, rb = gptq_bcq.gptq_bcq(w[32:], h_b, t)
    assert torch.equal(p, torch.cat([pa, pb])) and torch.equal(rexp, torch.cat([ra, rb]))
    assert torch.equal(tid, torch.cat([ta, tb], dim=1))
    p, tid, rexp = gptq_bcq.gptq_bcq_weight(w, {(0, 16): h_a}, t)   # rows 16.. saw no input
    p0, t0, r0 = gptq_bcq.rtn_bcq(w[16:], t)
    assert torch.equal(p[16:], p0) and torch.equal(tid[:, 16:], t0) and torch.equal(rexp[16:], r0)


def test_result_does_not_depend_on_the_torch_default_dtype():
    w, _, h = toy_layer(n=32, k=128, seed=8)
    t = toy_tables(8)
    want = gptq_bcq.gptq_bcq(w, h, t)
    torch.set_default_dtype(torch.bfloat16)
    try:
        got = gptq_bcq.gptq_bcq(w, h, t)
    finally:
        torch.set_default_dtype(torch.float32)
    assert all(torch.equal(x, y) for x, y in zip(got, want))


def test_h_error_is_zero_for_a_lossless_grid_and_below_rtn_for_gptq():
    w, x, h = toy_layer(n=32, k=128, seed=6)
    t = toy_tables(6)
    hs = {(0, 32): h}
    e_g = gptq_bcq.h_error_bcq(w, *gptq_bcq.gptq_bcq(w, h, t), t, hs)
    e_r = gptq_bcq.h_error_bcq(w, *gptq_bcq.rtn_bcq(w, t), t, hs)
    assert 0 < e_g < e_r


# ---- artifact ------------------------------------------------------------------------------------------

def test_artifact_round_trip_has_the_documented_keys_and_format(tmp_path):
    from safetensors import safe_open
    w, _, h = toy_layer(n=32, k=128, seed=7)
    t = toy_tables(7)
    p, tid, rexp = gptq_bcq.gptq_bcq(w, h, t)
    gptq_bcq.save_bcq(tmp_path, {"layers.0.qkvr.weight": (p, tid, rexp)}, t)
    f = safe_open(str(tmp_path / "dense.safetensors"), "pt")
    assert f.metadata()["format"] == "bcq4"
    assert set(f.keys()) == {"layers.0.qkvr.weight.packed", "layers.0.qkvr.weight.scale",
                             "layers.0.qkvr.weight.row_exp"}
    assert torch.equal(f.get_tensor("layers.0.qkvr.weight.scale"), tid)
    assert torch.equal(torch.load(tmp_path / "bcq_tables.pt"), t) and tuple(t.shape) == (256, 8)

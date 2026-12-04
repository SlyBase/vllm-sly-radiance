"""CPU tests for the offline GPTQ-calibrated MXFP4 quantizer (calib/gptq_mx4.py).

The output format is the one the load-time RTN quantizer writes (packed [N, K/2] u8, scale [K/32, N]
E8M0), so everything downstream (pack_mx4, the HIP GEMV, the W4A8 kernel) reads it unchanged.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gptq_mx4  # noqa: E402
import radiance_inkling2_mxfp4dense as dense  # noqa: E402


def toy_layer(n=48, k=256, tokens=2048, seed=0):
    """A weight and a correlated activation sample (low-rank + noise): the regime where output-aware
    rounding beats plain RTN."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g)
    basis = torch.randn(16, k, generator=g)
    x = torch.randn(tokens, 16, generator=g) @ basis + 0.1 * torch.randn(tokens, k, generator=g)
    return w, x, x.T @ x


def out_err(w, packed, scale, x):
    dq = dense.dequant_mxfp4(packed, scale).float()
    return ((w - dq) @ x.T).square().sum().item()


def test_identity_hessian_is_rtn():
    """No input correlation -> nothing to compensate: GPTQ must reproduce RTN bit for bit."""
    w, _, _ = toy_layer()
    packed, scale = gptq_mx4.gptq_mx4(w, torch.eye(w.shape[1]), damp=0.0, clip="rtn")
    p0, s0, _ = dense.quantize_mxfp4(w, clip="rtn")
    assert torch.equal(packed, p0) and torch.equal(scale, s0)


def test_gptq_lowers_output_error_vs_rtn():
    w, x, h = toy_layer()
    packed, scale = gptq_mx4.gptq_mx4(w, h)
    p0, s0, _ = dense.quantize_mxfp4(w, clip="rtn")
    e_gptq, e_rtn = out_err(w, packed, scale, x), out_err(w, p0, s0, x)
    assert e_gptq < 0.8 * e_rtn, (e_gptq, e_rtn)


def test_output_format_matches_the_loader():
    w, _, h = toy_layer(n=20, k=128)  # n not a multiple of 16: the tile padding is pack_mx4's job
    packed, scale = gptq_mx4.gptq_mx4(w, h)
    assert packed.dtype == torch.uint8 and tuple(packed.shape) == (20, 64)
    assert scale.dtype == torch.uint8 and tuple(scale.shape) == (4, 20)
    # every code is a valid E2M1 nibble pair and the dequant is exactly on the format grid
    dq = dense.dequant_mxfp4(packed, scale).float()
    assert torch.isfinite(dq).all()
    dense.pack_mx4(packed, scale)  # accepts the layout


def test_dead_input_columns_are_zeroed_not_nan():
    w, x, _ = toy_layer(n=16, k=128)
    x[:, 5] = 0.0  # a column that never fires: H has a zero diagonal entry
    packed, scale = gptq_mx4.gptq_mx4(w, x.T @ x)
    dq = dense.dequant_mxfp4(packed, scale).float()
    assert torch.isfinite(dq).all()
    assert (dq[:, 5] == 0).all()


def test_row_chunks_do_not_change_the_result():
    w, _, h = toy_layer(n=48, k=128)
    a = gptq_mx4.gptq_mx4(w, h, rows=48)
    b = gptq_mx4.gptq_mx4(w, h, rows=16)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_mse_scale_choice_helps_on_average():
    """Per layer the weight-MSE exponent search can lose a little (seed 3 of the toy does), so judge the
    mean over seeds: that is the claim the offline tool relies on when it offers clip='mse'."""
    e_rtn = e_mse = 0.0
    for seed in range(4):
        w, x, h = toy_layer(seed=seed)
        e_rtn += out_err(w, *gptq_mx4.gptq_mx4(w, h, clip="rtn"), x)
        e_mse += out_err(w, *gptq_mx4.gptq_mx4(w, h, clip="mse"), x)
    assert e_mse < e_rtn, (e_mse, e_rtn)


def test_segments_split_rows_by_the_hessians_that_cover_them():
    """qkvr: one call with the whole weight (shared input) plus separate q / k / v slices (separate inputs)."""
    calls = [(0, 10), (0, 6), (6, 2), (8, 2)]
    assert gptq_mx4.segments(10, calls) == [(0, 6, (0, 1)), (6, 2, (0, 2)), (8, 2, (0, 3))]
    # rows no call covers still form a segment (empty cover): the quantizer falls back to RTN there
    assert gptq_mx4.segments(10, [(0, 4)]) == [(0, 4, (0,)), (4, 6, ())]


def test_weight_uses_each_segments_own_hessian():
    w, x, _ = toy_layer(n=32, k=128, seed=5)
    h_a, h_b = x[:1000].T @ x[:1000], x[1000:].T @ x[1000:]
    packed, scale = gptq_mx4.gptq_weight(w, {(0, 32): h_a * 0, (0, 16): h_a, (16, 16): h_b})
    # rows 0-15 see (0 * h_a + h_a), rows 16-31 see (0 * h_a + h_b): same as quantizing the slices alone
    pa, sa = gptq_mx4.gptq_mx4(w[:16], h_a)
    pb, sb = gptq_mx4.gptq_mx4(w[16:], h_b)
    assert torch.equal(packed, torch.cat([pa, pb])) and torch.equal(scale, torch.cat([sa, sb], dim=1))


def test_rows_without_calibration_fall_back_to_rtn():
    w, x, h = toy_layer(n=32, k=128, seed=6)
    packed, scale = gptq_mx4.gptq_weight(w, {(0, 16): h})
    p0, s0, _ = dense.quantize_mxfp4(w[16:], clip="rtn")
    assert torch.equal(packed[16:], p0) and torch.equal(scale[:, 16:], s0)


# ---- whole-model driver (what calibrate.py runs inside the vLLM process) -----------------------------

def correlated(tokens, k, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(tokens, 8, generator=g) @ torch.randn(8, k, generator=g)
            + 0.1 * torch.randn(tokens, k, generator=g)).to(torch.bfloat16)


def test_quantize_model_writes_the_codes_file_and_beats_rtn(tmp_path):
    import test_mxfp4dense_hessian as lt
    from test_mxfp4dense import K, QROWS, QSIDE, FakeTarget
    m = lt.collecting()
    model = FakeTarget()
    m.process_target(model)
    for i, layer in enumerate(model.layers):
        x = correlated(1500, K, i)
        m.mxfp4_dense_linear(x, layer.qkvr.weight)                     # the shared-input call
        m.mxfp4_dense_linear(x, layer.qkvr.weight[QSIDE:QSIDE + 32])   # a separate k slice
        m.mxfp4_dense_linear(correlated(1500, 192, 10 + i), layer.wo_ud.weight)
    m.mxfp4_dense_head(model.lm_head.weight, correlated(1500, K, 20), torch.float32)
    report = gptq_mx4.quantize_model(model, m.hessians(), tmp_path)
    names = {n for n, *_ in dense.target_weights(model)}
    assert set(report) == names == {"layers.0.qkvr.weight", "layers.0.wo_ud.weight", "layers.1.qkvr.weight",
                                    "layers.1.wo_ud.weight", "lm_head.weight"}
    for name, r in report.items():
        assert r["relH_gptq"] < r["relH_rtn"], (name, r)
    from safetensors import safe_open
    shapes = {n: tuple(p.shape) for n, p, *_ in dense.target_weights(model)}
    with safe_open(str(tmp_path / "dense.safetensors"), framework="pt") as f:  # the codes, in quantize_mxfp4's layout
        for name, (n, k) in shapes.items():
            assert tuple(f.get_tensor(f"{name}.packed").shape) == (n, k // 2)
            assert tuple(f.get_tensor(f"{name}.scale").shape) == (k // 32, n)


def test_quantize_model_skips_weights_that_saw_no_input(tmp_path):
    import test_mxfp4dense_hessian as lt
    from test_mxfp4dense import FakeTarget
    m = lt.collecting()
    model = FakeTarget()
    m.process_target(model)
    report = gptq_mx4.quantize_model(model, {}, tmp_path)
    assert report == {}  # nothing calibrated: no file claims weights it did not see


def test_result_does_not_depend_on_the_torch_default_dtype():
    """vLLM leaves bf16 as the process default dtype; the quantizer runs in that process (calibrate.py) and
    must not silently build its helper tensors in bf16."""
    w, _, h = toy_layer(n=32, k=128, seed=8)
    want = gptq_mx4.gptq_mx4(w, h, clip="mse")
    torch.set_default_dtype(torch.bfloat16)
    try:
        got = gptq_mx4.gptq_mx4(w, h, clip="mse")
        assert gptq_mx4.h_error(w, *got, {(0, 32): h}) == pytest.approx(gptq_mx4.h_error(w, *want, {(0, 32): h}))
    finally:
        torch.set_default_dtype(torch.float32)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_block_size_is_only_batching():
    """GPTQ's lazy block updates are an exact reorganisation: one block over all columns gives the same codes
    (a few ties may round differently in fp32), so dropping the propagation between blocks must show."""
    w, _, h = toy_layer(n=32, k=256, seed=9)
    a = gptq_mx4.gptq_mx4(w, h, block=128)
    b = gptq_mx4.gptq_mx4(w, h, block=256)
    assert (a[0] == b[0]).float().mean() > 0.995
    assert gptq_mx4.h_error(w, *a, {(0, 32): h}) == pytest.approx(gptq_mx4.h_error(w, *b, {(0, 32): h}), rel=0.02)

"""CPU tests: GPTQ codes artifact (RADIANCE_INKLING2_MXFP4_DENSE_CODES) and the Hessian collector
(RADIANCE_INKLING2_HESSIAN) of radiance_inkling2_mxfp4dense.

The artifact replaces ONLY how the codes are chosen: everything after (tiles, kernels, release of the bf16
originals) is the RTN path. Knob off = the RTN path byte for byte (test_mxfp4dense.py covers that path).
"""
import pytest
import torch

import test_mxfp4dense as base
from test_mxfp4dense import K, QROWS, QSIDE, FakeTarget, expected, load, ref_dequant, storage

ENV = dict(RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")


def serving(codes=None, **env):
    if codes is not None:
        env["RADIANCE_INKLING2_MXFP4_DENSE_CODES"] = str(codes)
    return base.serving(**env)  # sets MIN_N=32 itself


def other_codes(m, shape, seed):
    """Codes that differ from the RTN of any weight under test: RTN of an unrelated tensor."""
    torch.manual_seed(seed)
    p, s, _ = m.quantize_mxfp4(torch.randn(shape, dtype=torch.bfloat16))
    return p, s


def codes_matmul(x, packed, scale):
    return (x.float() @ ref_dequant(packed, scale).T).to(torch.bfloat16)


def test_codes_file_round_trip(tmp_path):
    m = serving()
    p, s = other_codes(m, (216, K), 1)
    m.save_codes(tmp_path, {"layers.0.qkvr.weight": (p, s)})
    m = serving(tmp_path)
    got = m._codes_for("layers.0.qkvr.weight", (216, K), torch.device("cpu"))
    assert torch.equal(got[0], p) and torch.equal(got[1], s)
    assert m._codes_for("layers.1.qkvr.weight", (216, K), torch.device("cpu")) is None  # not in the file


def test_registered_weight_uses_the_artifact_codes_not_rtn(tmp_path):
    m = serving()
    p, s = other_codes(m, (216, K), 2)
    m.save_codes(tmp_path, {"layers.0.qkvr.weight": (p, s)})
    m = serving(tmp_path)
    model = FakeTarget()
    orig = {n: q.data.clone() for n, q in model.named_parameters()}
    m.process_target(model)
    x = torch.randn(3, K, dtype=torch.bfloat16)
    w0, w1 = model.layers[0].qkvr.weight, model.layers[1].qkvr.weight
    assert torch.equal(m.mxfp4_dense_linear(x, w0), codes_matmul(x, p, s))
    assert not torch.equal(m.mxfp4_dense_linear(x, w0), expected(m, x, orig["layers.0.qkvr.weight"]))
    # the row slices the model takes (q / k / v of a loop pass) read the same artifact rows
    for r0, n in ((0, QROWS), (QSIDE, 32), (QSIDE + 32, 32)):
        assert torch.equal(m.mxfp4_dense_linear(x, w0[r0:r0 + n]), codes_matmul(x, p[r0:r0 + n], s[:, r0:r0 + n]))
    # names the artifact does not hold stay RTN of the real weight
    assert torch.equal(m.mxfp4_dense_linear(x, w1), expected(m, x, orig["layers.1.qkvr.weight"]))
    assert storage(w0) <= 216 * K * 2 // 32  # the bf16 original is still released


def test_gemv_tiles_are_built_from_the_artifact(tmp_path):
    m = serving()
    p, s = other_codes(m, (64, 128), 3)
    m.save_codes(tmp_path, {"w": (p, s)})
    m = serving(tmp_path)
    m.MODE = "gemv"
    ent, _ = m._entries(torch.randn(64, 128, dtype=torch.bfloat16), (), "w")
    qt, st = m.pack_mx4(p, s)
    assert torch.equal(ent["qt"], qt) and torch.equal(ent["st"], st)


def test_w4a8_reference_exponent_comes_from_the_artifact_scales(tmp_path):
    m = serving()
    p, s = other_codes(m, (64, 128), 4)
    m.save_codes(tmp_path, {"w": (p, s)})
    m = serving(tmp_path)
    ent, _ = m._entries(torch.randn(64, 128, dtype=torch.bfloat16), (), "w")
    assert torch.equal(ent["wref"], s.max(dim=0).values) and ent["wref"].dtype == torch.uint8


def test_artifact_of_the_wrong_shape_fails_loudly(tmp_path):
    m = serving()
    p, s = other_codes(m, (64, K), 5)
    m.save_codes(tmp_path, {"layers.0.qkvr.weight": (p, s)})
    m = serving(tmp_path)
    with pytest.raises(ValueError, match="layers.0.qkvr.weight.*216"):
        m.process_target(FakeTarget())


def test_missing_artifact_fails_at_load_not_on_the_first_request(tmp_path):
    m = serving(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="DENSE_CODES"):
        m.process_target(FakeTarget())


def test_unknown_format_is_refused(tmp_path):
    from safetensors.torch import save_file
    save_file({"x.packed": torch.zeros(1, dtype=torch.uint8)}, str(tmp_path / "dense.safetensors"),
              metadata={"format": "something-else"})
    m = serving(tmp_path)
    with pytest.raises(ValueError, match="format"):
        m.process_target(FakeTarget())


def test_knob_off_ignores_the_artifact(tmp_path):
    m = serving()
    p, s = other_codes(m, (216, K), 6)
    m.save_codes(tmp_path, {"layers.0.qkvr.weight": (p, s)})
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="0", RADIANCE_INKLING2_MXFP4_DENSE_CODES=str(tmp_path), **ENV)
    model = FakeTarget()
    before = {n: (q.data_ptr(), storage(q)) for n, q in model.named_parameters()}
    m.process_target(model)
    assert {n: (q.data_ptr(), storage(q)) for n, q in model.named_parameters()} == before and not m._CACHE


def test_without_the_artifact_knob_the_rtn_path_is_untouched():
    m = serving()
    assert m.CODES == ""
    model = FakeTarget()
    orig = model.layers[0].qkvr.weight.data.clone()
    m.process_target(model)
    x = torch.randn(3, K, dtype=torch.bfloat16)
    assert torch.equal(m.mxfp4_dense_linear(x, model.layers[0].qkvr.weight), expected(m, x, orig))


def test_the_draft_never_reads_the_target_artifact(tmp_path):
    m = serving()
    p, s = other_codes(m, (256, K), 7)
    m.save_codes(tmp_path, {"layer.qkv_proj.weight": (p, s)})  # a name that collides with a draft weight
    m = serving(tmp_path)
    draft = torch.nn.Module()
    draft.layer = torch.nn.Module()
    draft.layer.qkv_proj = torch.nn.Linear(K, 256, bias=False, dtype=torch.bfloat16)
    orig = draft.layer.qkv_proj.weight.data.clone()
    m.process_draft(draft)
    x = torch.randn(2, K, dtype=torch.bfloat16)
    assert torch.equal(m.mxfp4_dense_linear(x, draft.layer.qkv_proj.weight), expected(m, x, orig))


# ---- Hessian collector ---------------------------------------------------------------------------

def collecting(**env):
    return load(RADIANCE_INKLING2_HESSIAN="1", **ENV, **env)


def test_collector_accumulates_x_t_x_per_weight_and_row_slice():
    m = collecting()
    model = FakeTarget()
    m.process_target(model)
    w = model.layers[0].qkvr.weight
    x1, x2 = torch.randn(7, K, dtype=torch.bfloat16), torch.randn(5, K, dtype=torch.bfloat16)
    xk = torch.randn(4, K, dtype=torch.bfloat16)
    assert m.mxfp4_dense_linear(x1, w) is None and m.mxfp4_dense_linear(x2, w) is None  # bf16 path runs
    assert m.mxfp4_dense_linear(xk, w[QSIDE:QSIDE + 32]) is None
    h = m.hessians()["layers.0.qkvr.weight"]
    want = x1.float().T @ x1.float() + x2.float().T @ x2.float()
    assert set(h) == {(0, 216), (QSIDE, 32)}
    torch.testing.assert_close(h[(0, 216)], want)
    torch.testing.assert_close(h[(QSIDE, 32)], xk.float().T @ xk.float())
    assert m.mxfp4_dense_linear(x1, model.layers[1].qkvr.weight) is None
    assert set(m.hessians()) == {"layers.0.qkvr.weight", "layers.1.qkvr.weight"}


def test_collector_ignores_weights_it_does_not_know_and_the_head_is_named():
    m = collecting()
    model = FakeTarget()
    m.process_target(model)
    stray = torch.randn(128, K, dtype=torch.bfloat16)
    assert m.mxfp4_dense_linear(torch.randn(2, K, dtype=torch.bfloat16), stray) is None
    assert m.hessians() == {}
    x = torch.randn(3, K, dtype=torch.bfloat16)
    assert m.mxfp4_dense_head(model.lm_head.weight, x, torch.float32) is None
    torch.testing.assert_close(m.hessians()["lm_head.weight"][(0, 512)], x.float().T @ x.float())


def test_collector_keeps_every_bf16_weight():
    m = collecting()
    model = FakeTarget()
    before = {n: (q.data_ptr(), storage(q)) for n, q in model.named_parameters()}
    m.process_target(model)
    assert {n: (q.data_ptr(), storage(q)) for n, q in model.named_parameters()} == before and not m._CACHE


def test_collector_is_inert_when_the_knob_is_off():
    m = load(**ENV)
    model = FakeTarget()
    m.process_target(model)
    m.mxfp4_dense_linear(torch.randn(2, K, dtype=torch.bfloat16), model.layers[0].qkvr.weight)
    assert m.hessians() == {}


def test_collector_and_quantization_are_exclusive():
    m = load(RADIANCE_INKLING2_HESSIAN="1", RADIANCE_INKLING2_MXFP4_DENSE="1", **ENV)
    with pytest.raises(ValueError, match="HESSIAN"):
        m.process_target(FakeTarget())


def test_hessian_file_round_trip(tmp_path):
    m = collecting()
    model = FakeTarget()
    m.process_target(model)
    m.mxfp4_dense_linear(torch.randn(6, K, dtype=torch.bfloat16), model.layers[0].qkvr.weight)
    m.mxfp4_dense_linear(torch.randn(6, K, dtype=torch.bfloat16), model.layers[0].qkvr.weight[QSIDE:QSIDE + 32])
    m.save_hessians(tmp_path / "h.safetensors")
    back = m.load_hessians(tmp_path / "h.safetensors")
    assert back.keys() == m.hessians().keys()
    for name, per in back.items():
        assert per.keys() == m.hessians()[name].keys()
        for k, h in per.items():
            assert torch.equal(h, m.hessians()[name][k])


def test_target_model_is_remembered_for_the_in_process_quantizer():
    m = collecting()
    model = FakeTarget()
    m.process_target(model)
    assert m.target_model() is model

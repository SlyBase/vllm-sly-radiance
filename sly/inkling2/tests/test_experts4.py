"""CPU tests for the MXFP8 -> NVFP4 requantization of Inkling-2-Mini's layer 20-23 experts (calib/experts4.py)
and its runtime side (radiance_inkling2_experts4.py).

NVFP4 expert layout the HIP/Triton kernels read (Inkling2Experts with quant_format "nvfp4"):
  w{13,2}_weight                         u8   [E, N, K/2]   low nibble = even k, bit 3 = sign
  w{13,2}_weight_scale                   e4m3 [E, N, K/16]
  w{13,2}_weight_amax                    f32  [E]           = max |w| of the expert
  w{13,2}_weight_outer_scale_denominator f32  [1]           = 2688 = 448 * 6
and the dequantized weight is e2m1 * scale * amax / 2688 (verified on layer 19 of the real checkpoint: the
largest block scale is 448 and max |dequant| == amax).
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experts4  # noqa: E402

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def ref_dequant_nvfp4(packed, scale, amax):
    """Independent of the module under test: [E, N, K/2] u8 + [E, N, K/16] e4m3 + [E] -> fp32 [E, N, K]."""
    e, n, kh = packed.shape
    c = torch.stack([packed & 15, packed >> 4], -1).reshape(e, n, kh * 2).long()
    v = torch.tensor(E2M1)[c & 7] * torch.where(c >= 8, -1.0, 1.0)
    return v * scale.float().repeat_interleave(16, -1) * (amax / 2688.0)[:, None, None]


def mxfp8_expert(e=3, n=64, k=256, seed=0):
    """A random MXFP8 expert pool in the checkpoint layout: e4m3 values [E, N, K] + e8m0 scales [E, N, K/32]."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(e, n, k, generator=g) * 0.02 * (1 + torch.rand(e, 1, 1, generator=g))
    blocks = w.reshape(e, n, k // 32, 32)
    exp = torch.floor(torch.log2(blocks.abs().amax(-1).clamp(min=1e-30))) - 8  # e4m3 max 448 ~ 2^8.8
    q = (blocks / torch.exp2(exp)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.reshape(e, n, k), (exp + 127).to(torch.uint8)


def mxfp8_dequant(q, s):
    return q.float() * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def test_layout_and_dtypes_are_the_nvfp4_expert_param_layout():
    q, s = mxfp8_expert()
    packed, scale, amax = experts4.convert_experts(q, s)
    assert packed.dtype == torch.uint8 and tuple(packed.shape) == (3, 64, 128)
    assert scale.dtype == torch.float8_e4m3fn and tuple(scale.shape) == (3, 64, 16)
    assert amax.dtype == torch.float32 and tuple(amax.shape) == (3,)
    assert experts4.DENOMINATOR == 2688.0
    assert float(scale.float().max()) <= 448.0 and torch.isfinite(scale.float()).all()


def test_amax_is_the_expert_max_and_the_largest_block_hits_the_top_of_the_grid():
    q, s = mxfp8_expert(seed=1)
    w = mxfp8_dequant(q, s)
    packed, scale, amax = experts4.convert_experts(q, s)
    assert torch.equal(amax, w.abs().amax((1, 2)))
    dq = ref_dequant_nvfp4(packed, scale, amax)
    # the checkpoint convention: the block holding the expert max reaches |amax| after dequantization
    assert torch.allclose(dq.abs().amax((1, 2)), amax, rtol=1e-3)


def test_requantization_error_is_nvfp4_sized():
    q, s = mxfp8_expert(seed=2)
    w = mxfp8_dequant(q, s)
    dq = ref_dequant_nvfp4(*experts4.convert_experts(q, s))
    rel = ((dq - w).norm() / w.norm()).item()
    assert 0.03 < rel < 0.14, rel


def test_scale_search_is_never_worse_than_the_plain_six_rule():
    q, s = mxfp8_expert(seed=3)
    w = mxfp8_dequant(q, s)
    best = ref_dequant_nvfp4(*experts4.convert_experts(q, s))
    plain = ref_dequant_nvfp4(*experts4.convert_experts(q, s, search=False))
    assert (best - w).square().sum() < 0.95 * (plain - w).square().sum()  # the search is worth it, not a tie


def test_low_nibble_is_the_even_column():
    q = torch.zeros(1, 16, 32, dtype=torch.float8_e4m3fn)
    s = torch.full((1, 16, 1), 120, dtype=torch.uint8)
    w = torch.zeros(1, 16, 32)
    w[0, 0, 0], w[0, 0, 1] = 1.0, -1.0
    q[0, 0, 0], q[0, 0, 1] = 1.0, -1.0
    packed, scale, amax = experts4.convert_experts(q, s)
    b = int(packed[0, 0, 0])
    assert b & 15 == 7 and b >> 4 == 7 | 8  # +6.0 and -6.0: both are the block max, scale = amax / 6


def test_all_zero_block_and_expert_stay_finite():
    q = torch.zeros(2, 16, 64, dtype=torch.float8_e4m3fn)
    s = torch.full((2, 16, 2), 100, dtype=torch.uint8)
    q[1, 3, 5] = 2.0  # expert 0 is entirely zero, expert 1 has one weight
    packed, scale, amax = experts4.convert_experts(q, s)
    dq = ref_dequant_nvfp4(packed, scale, amax)
    assert torch.isfinite(dq).all() and (dq[0] == 0).all()
    assert dq[1, 3, 5] == pytest.approx(float(q[1, 3, 5]) * 2.0 ** (100 - 127), rel=0.05)


def test_expert_chunks_do_not_change_the_result():
    q, s = mxfp8_expert(e=4, seed=4)
    a = experts4.convert_experts(q, s)
    b = experts4.convert_experts(q, s, experts_per_chunk=1)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_hip_and_triton_expert_kernel_reads_the_converted_weights():
    """The existing NVFP4 expert GEMM (the layer 0-19 kernel path) on converted weights agrees with the dequant
    reference, and with a bf16 matmul on the original MXFP8 weights up to the 4-bit error."""
    pytest.importorskip("triton")
    from test_nvfp4_expert_gemm import make_case, run_and_compare

    q, s = mxfp8_expert(e=2, n=32, k=64, seed=5)
    packed, scale, amax = experts4.convert_experts(q, s)
    case = make_case(experts=2, n=32, k=64)
    case.update(weight=packed, weight_scale=scale, expert_scale=amax / experts4.DENOMINATOR)
    run_and_compare(case)  # the kernel result == the independent dequant reference (and not vacuous)
    w = mxfp8_dequant(q, s)
    dq = ref_dequant_nvfp4(packed, scale, amax)
    assert ((dq - w).norm() / w.norm()).item() < 0.14


# ---- checkpoint -> artifact ------------------------------------------------------------------------

def fake_checkpoint(tmp_path, layers=(20, 21), e=2, n=32, k=64):
    from safetensors.torch import save_file
    tensors, truth = {}, {}
    for l in layers:
        for i, name in enumerate(("w13", "w2")):
            q, s = mxfp8_expert(e=e, n=n, k=k, seed=100 * l + i)
            base = f"model.llm.layers.{l}.mlp.experts.{name}_"
            tensors[base + "weight"], tensors[base + "weight_scale"] = q, s
            truth[base] = (q, s)
    tensors["model.llm.layers.0.attn.wo_ud.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)  # not touched
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path, truth


def test_convert_checkpoint_writes_the_nvfp4_tensors_under_the_checkpoint_names(tmp_path):
    (tmp_path / "ck").mkdir()
    ckpt, truth = fake_checkpoint(tmp_path / "ck")
    out = tmp_path / "out"
    experts4.convert_checkpoint(ckpt, out, layers=(20, 21))
    from safetensors import safe_open
    f = safe_open(str(out / "experts4.safetensors"), framework="pt")
    assert f.metadata()["format"] == experts4.FORMAT
    names = set(f.keys())
    want = {f"model.llm.layers.{l}.mlp.experts.{n}_{s}" for l in (20, 21) for n in ("w13", "w2")
            for s in ("weight", "weight_scale", "weight_amax", "weight_outer_scale_denominator")}
    assert names == want
    for base, (q, s) in truth.items():
        packed, scale, amax = (f.get_tensor(base + x) for x in ("weight", "weight_scale", "weight_amax"))
        ref = experts4.convert_experts(q, s)
        assert torch.equal(packed, ref[0]) and torch.equal(scale.view(torch.uint8), ref[1].view(torch.uint8))
        assert torch.equal(amax, ref[2])
        den = f.get_tensor(base + "weight_outer_scale_denominator")
        assert tuple(den.shape) == (1,) and float(den) == 2688.0 and den.dtype == torch.float32


def test_convert_checkpoint_refuses_a_layer_that_is_not_mxfp8(tmp_path):
    from safetensors.torch import save_file
    save_file({"model.llm.layers.3.mlp.experts.w13_weight": torch.zeros(1, 16, 8, dtype=torch.uint8),
               "model.llm.layers.3.mlp.experts.w13_weight_scale": torch.zeros(1, 16, 1, dtype=torch.float8_e4m3fn),
               "model.llm.layers.3.mlp.experts.w2_weight": torch.zeros(1, 16, 8, dtype=torch.uint8),
               "model.llm.layers.3.mlp.experts.w2_weight_scale": torch.zeros(1, 16, 1, dtype=torch.float8_e4m3fn)},
              str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="not MXFP8"):
        experts4.convert_checkpoint(tmp_path, tmp_path / "out", layers=(3,))

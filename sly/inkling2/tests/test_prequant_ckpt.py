"""CPU tests for loading a PRE-quantized dense-MXFP4 checkpoint (weight_packed / weight_scale).

No GPU, no safetensors dependency: the safetensors container is written by hand with
struct+json (8-byte LE length + JSON header, then raw bytes), exactly as the task
describes for reading real checkpoints. Builds a tiny prequantized checkpoint, loads the
packed/scale tensors straight into the MXFP4 entries without allocating the bf16 weight or
requantizing, and asserts the resulting entries match what load-time ``quantize_mxfp4``
produces from the same bf16 weight. Covers fused qkvr concatenation along N, head fold
equality via ``dequant_mxfp4``, and that a plain bf16 checkpoint is untouched.
"""
import importlib
import json
import os
import struct
import sys
import tempfile

import pytest
import torch

# Import the module under test fresh per test so env knobs take effect.
MODNAME = "radiance_inkling2_mxfp4dense"


def load(**env):
    for k in (
        "RADIANCE_INKLING2_MXFP4_DENSE",
        "RADIANCE_INKLING2_MXFP4_DENSE_MODE",
        "RADIANCE_INKLING2_MXFP4_DENSE_CLIP",
        "RADIANCE_INKLING2_MXFP4_DENSE_MIN_N",
    ):
        os.environ.pop(k, None)
    os.environ.update(env)
    sys.modules.pop(MODNAME, None)
    return importlib.import_module(MODNAME)


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def ref_dequant(packed, scale_kn):
    """Independent format-spec dequant: packed [N,K/2] + scale [K/32,N] -> fp32 [N,K]."""
    n, kh = packed.shape
    k = kh * 2
    c = torch.stack([packed & 0x0F, (packed >> 4) & 0x0F], -1).reshape(n, k).long()
    mag = torch.tensor(E2M1)[c & 7]
    val = torch.where(c >= 8, -mag, mag)
    sc = torch.exp2(scale_kn.float() - 127.0).T.repeat_interleave(32, dim=1)
    return val * sc


def _dtype_code(dt: torch.dtype) -> str:
    if dt == torch.uint8:
        return "U8"
    if dt == torch.bfloat16:
        return "BF16"
    raise ValueError(f"unsupported dtype {dt}")


def _header(tensors: dict) -> bytes:
    """Hand-written safetensors header: 8-byte LE length + JSON."""
    hdr = {}
    offset = 0
    for name, t in tensors.items():
        hdr[name] = {
            "dtype": _dtype_code(t.dtype),
            "shape": list(t.shape),
            "data_offsets": [offset, offset + t.numel()],
        }
        offset += t.numel()
    hdr["__metadata__"] = {"format": "pt"}
    b = json.dumps(hdr).encode()
    return struct.pack("<Q", len(b)) + b


def write_safetensors(path, tensors: dict):
    """tensors: {name: torch.Tensor} -> writes a safetensors file (raw concatenated bytes)."""
    header = _header(tensors)
    body = b"".join(bytes(t.contiguous().view(torch.uint8).flatten().tolist()) for t in tensors.values())
    with open(path, "wb") as f:
        f.write(header)
        f.write(body)


def read_safetensors(path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        body = f.read()
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dt = {"U8": torch.uint8, "BF16": torch.bfloat16}[info["dtype"]]
        shape = info["shape"]
        start, end = info["data_offsets"]
        numel = 1
        for s in shape:
            numel *= s
        raw = body[start:end]
        if dt == torch.bfloat16:
            u8 = torch.tensor(list(raw), dtype=torch.uint8)
            u8 = u8.view(-1, 2)
            t = (u8[:, 0].to(torch.int16) | (u8[:, 1].to(torch.int16) << 8)).to(torch.bfloat16)
        else:
            t = torch.tensor(list(raw), dtype=torch.uint8)
        out[name] = t.reshape(shape)
    return out


def make_prequant_ckpt(path, tensors):
    """tensors: list of (name, packed [N,K/2] u8, scale [N,K/32] u8)."""
    sd = {}
    for name, packed, scale in tensors:
        sd[f"{name}.weight_packed"] = packed
        sd[f"{name}.weight_scale"] = scale
    write_safetensors(path, sd)


# ---------------------------------------------------------------------------
# _prequant_entry / register_prequant unit level
# ---------------------------------------------------------------------------


def test_prequant_entry_matches_quantized_entry():
    """An entry built from prequantized packed/scale equals the entry built by
    quantizing the same bf16 weight at load time (bit-identical codes/scales)."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16")
    torch.manual_seed(0)
    w = torch.randn(64, 256, dtype=torch.bfloat16)
    packed, scale_kn, wref = m.quantize_mxfp4(w)  # scale_kn is [K/32, N]
    scale_nk32 = scale_kn.T.contiguous()  # checkpoint layout [N, K/32]

    ent = m._prequant_entry(packed, scale_nk32)
    assert ent["dq"] is not None  # w4a16 builds the dequantized copy
    assert torch.equal(ent["packed"], packed)
    assert torch.equal(ent["scale"], scale_kn)  # transposed back to [K/32, N]
    assert torch.equal(ent["wref"], wref)
    assert torch.equal(ent["dq"], m.dequant_mxfp4(packed, scale_kn))


def test_prequant_entry_gemv_mode_builds_tiles():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="gemv")
    torch.manual_seed(1)
    w = torch.randn(32, 128, dtype=torch.bfloat16)
    packed, scale_kn, _ = m.quantize_mxfp4(w)
    scale_nk32 = scale_kn.T.contiguous()
    ent = m._prequant_entry(packed, scale_nk32)
    assert "qt" in ent and "st" in ent


def test_register_prequant_stubs_and_stores_entry():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16",
             RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    torch.manual_seed(2)
    w = torch.randn(64, 256, dtype=torch.bfloat16)
    packed, scale_kn, _ = m.quantize_mxfp4(w)
    scale_nk32 = scale_kn.T.contiguous()
    p = torch.nn.Parameter(w.clone(), requires_grad=False)
    data_ptr_before = p.data.data_ptr()
    m.register_prequant(p, packed, scale_nk32)
    assert m._is_stub(p.data)
    assert p.data.data_ptr() != data_ptr_before
    assert m._key(p.data) in m._CACHE
    ent = m._CACHE[m._key(p.data)]
    assert ent["dq"] is not None


def test_register_prequant_entry_matches_quantize_mxfp4():
    """register_prequant(entry from checkpoint) == _entries(entry from quantize_mxfp4)."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16",
             RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    torch.manual_seed(3)
    w = torch.randn(64, 256, dtype=torch.bfloat16)
    packed, scale_kn, _ = m.quantize_mxfp4(w)
    scale_nk32 = scale_kn.T.contiguous()
    p = torch.nn.Parameter(w.clone(), requires_grad=False)
    m.register_prequant(p, packed, scale_nk32)
    ent_pre = m._CACHE[m._key(p.data)]

    p2 = torch.nn.Parameter(w.clone(), requires_grad=False)
    ent2, _ = m._entries(p2.data, [])
    assert torch.equal(ent_pre["packed"], ent2["packed"])
    assert torch.equal(ent_pre["scale"], ent2["scale"])
    assert torch.equal(ent_pre["wref"], ent2["wref"])
    assert torch.equal(ent_pre["dq"], ent2["dq"])


# ---------------------------------------------------------------------------
# Round trip: hand-built prequantized safetensors -> load -> entry equals quantize_mxfp4
# ---------------------------------------------------------------------------


def test_roundtrip_safetensors_matches_load_time_quantization(tmp_path):
    """Build a tiny prequantized safetensors by hand, load packed/scale via the new path,
    assert the registered entry equals quantize_mxfp4 of the same bf16 weight."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16",
             RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    torch.manual_seed(4)
    w = torch.randn(64, 256, dtype=torch.bfloat16)
    packed, scale_kn, _ = m.quantize_mxfp4(w)  # scale_kn: [K/32, N]
    scale_nk32 = scale_kn.T.contiguous()  # checkpoint layout [N, K/32]

    ckpt = tmp_path / "model.safetensors"
    make_prequant_ckpt(ckpt, [("layer.attn.wo_ud", packed, scale_nk32)])

    sd = read_safetensors(ckpt)
    loaded_packed = sd["layer.attn.wo_ud.weight_packed"]
    loaded_scale = sd["layer.attn.wo_ud.weight_scale"]  # [N, K/32]
    assert torch.equal(loaded_packed, packed)
    assert torch.equal(loaded_scale, scale_nk32)

    p = torch.nn.Parameter(w.clone(), requires_grad=False)
    m.register_prequant(p, loaded_packed, loaded_scale)
    ent = m._CACHE[m._key(p.data)]
    ent2, _ = m._entries(w, [])
    assert torch.equal(ent["packed"], ent2["packed"])
    assert torch.equal(ent["scale"], ent2["scale"])
    assert torch.equal(ent["wref"], ent2["wref"])
    assert torch.equal(ent["dq"], ent2["dq"])


# ---------------------------------------------------------------------------
# Fused qkvr: packed/scale rows concatenate along N in shard order
# ---------------------------------------------------------------------------


class FakeQKVLayer(torch.nn.Module):
    """Minimal attention-like module with fused qkvr + wo_ud, like Inkling2Attention."""

    def __init__(self, shard_rows, k):
        super().__init__()
        self.split_sizes = list(shard_rows) + [3]  # trailing pad like the real model
        self.q_side_splits = [*shard_rows[:4], -sum(shard_rows[:4]) % 8]
        total = sum(shard_rows) + 3
        self.qkvr = torch.nn.Linear(k, total, bias=False, dtype=torch.bfloat16)
        self.wo_ud = torch.nn.Linear(k, 32, bias=False, dtype=torch.bfloat16)


def test_fused_qkvr_concatenation_along_n():
    """qkvr's packed/scale rows concatenate along N in shard order; row slices work."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16",
             RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    k = 128
    shard_rows = [64, 16, 64, 5, 32, 32]  # wq_du, wr_du, gate_attn, sink, wk_dv, wv_dv
    layer = FakeQKVLayer(shard_rows, k)

    packed_parts, scale_parts = [], []
    original_shards = []
    torch.manual_seed(5)
    for rows in shard_rows:
        w_shard = torch.randn(rows, k, dtype=torch.bfloat16)
        original_shards.append(w_shard)
        p, s_kn, _ = m.quantize_mxfp4(w_shard)  # s_kn: [K/32, N_i]
        packed_parts.append(p)
        scale_parts.append(s_kn.T.contiguous())  # [N_i, K/32]

    packed = torch.cat(packed_parts, dim=0)  # [total_packed, K/2]
    scale_nk32 = torch.cat(scale_parts, dim=0)  # [total_packed, K/32]

    p = layer.qkvr.weight
    m.register_prequant(p, packed, scale_nk32)
    assert m._is_stub(p.data)
    assert m._key(p.data) in m._CACHE

    ent = m._CACHE[m._key(p.data)]
    offset = 0
    for i, rows in enumerate(shard_rows):
        sub = m._rows(ent, offset, rows)
        assert torch.equal(sub["packed"], packed[offset:offset + rows])
        # _rows returns scale in [K/32, n] in-memory layout; transpose for comparison
        assert torch.equal(sub["scale"], scale_nk32[offset:offset + rows].T.contiguous())
        ent_slice, _ = m._entries(original_shards[i], [])
        assert torch.equal(sub["packed"], ent_slice["packed"])
        offset += rows


# ---------------------------------------------------------------------------
# Head fold: dequant from MXFP4 entry equals folding the bf16 head
# ---------------------------------------------------------------------------


def test_head_fold_dequant_equals_bf16_fold():
    """fold(dequant_mxfp4(head_packed, head_scale)) approximates fold(bf16 head weight):
    MXFP4 is lossy (~0.11 relRMS), so we check shape + finiteness + same order of magnitude."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16")
    vocab, hidden, rank = 256, 64, 4
    torch.manual_seed(6)
    head_w = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    projection = torch.randn(hidden, rank, dtype=torch.double)

    ref = head_w.double() @ projection  # [vocab, rank]

    packed, scale_kn, _ = m.quantize_mxfp4(head_w)  # scale_kn: [K/32, N]
    dq = m.dequant_mxfp4(packed, scale_kn)  # [N, K] bf16
    got = dq.double() @ projection
    assert got.shape == ref.shape and torch.isfinite(got).all()
    # MXFP4 relRMS ~0.11; after fp64 projection the absolute error stays bounded
    rel = (got - ref).abs().max() / ref.abs().max()
    assert rel < 0.5, f"dequant+fold too far from bf16 fold: max rel err {rel}"


# ---------------------------------------------------------------------------
# bf16 checkpoint: unchanged behaviour
# ---------------------------------------------------------------------------


def test_bf16_checkpoint_still_quantizes_at_load():
    """A normal bf16 checkpoint (no weight_packed) still goes through quantize_mxfp4."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16",
             RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    torch.manual_seed(7)
    w = torch.randn(64, 256, dtype=torch.bfloat16)
    p = torch.nn.Parameter(w.clone(), requires_grad=False)
    m.register(p)
    assert m._key(p.data) in m._CACHE
    assert m._is_stub(p.data)
    ent = m._CACHE[m._key(p.data)]
    assert ent["dq"] is not None


def test_knob_off_no_prequant():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="0", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    p = torch.nn.Parameter(torch.randn(64, 256, dtype=torch.bfloat16), requires_grad=False)
    assert m.mxfp4_dense_linear(torch.randn(2, 256, dtype=torch.bfloat16), p) is None


def test_process_target_prequant_mixed_checkpoint():
    """A prequantized checkpoint turns the dispatch on without the env knob; tensors absent from it stay bf16."""
    M = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16")
    assert not M.ENABLED

    class Attn(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.qkvr = torch.nn.Linear(64, 512, bias=False)
            s.wo_ud = torch.nn.Linear(64, 512, bias=False)

    class Model(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.model = torch.nn.ModuleDict({"layers": torch.nn.ModuleDict({"0": torch.nn.ModuleDict({"attn": Attn()})})})
            s.lm_head = torch.nn.Linear(64, 512, bias=False)
            s.logits_processor = type("L", (), {"_apply_head": 1})()

    m = Model()
    w = m.model.layers["0"]["attn"].wo_ud.weight.data.to(torch.bfloat16)
    p, sc, _ = M.quantize_mxfp4(w)
    m.model.layers["0"]["attn"].wo_ud.weight.data = w
    m._mxfp4_prequant = {"model.layers.0.attn.wo_ud.weight": {"packed": p, "scale": sc.T.contiguous()}}
    seen = []
    M.register = lambda *a, **k: seen.append(("bf16-register", a[0].shape))
    M._qkvr_rows = lambda a: []
    M.process_target(m)
    assert M.ENABLED and M.DFLASH_MXFP4
    assert seen == []                                   # qkvr + head stay bf16 (no knob), nothing requantized
    assert M._key(m.model.layers["0"]["attn"].wo_ud.weight.data) in M._CACHE or M._is_stub(m.model.layers["0"]["attn"].wo_ud.weight.data)

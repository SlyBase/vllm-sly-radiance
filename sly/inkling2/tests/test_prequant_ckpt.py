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
# Fused qkvr with the REAL Inkling2 geometry: [wq_du | wr_du | gate_attn | attn_sink_proj | wk_dv | wv_dv | pad].
# attn_sink_proj (N=24) stays bf16 in the checkpoint, so k/v sit at row offsets that are not tile aligned.
# ---------------------------------------------------------------------------

SHARD_ROWS = [64, 16, 64, 5, 32, 32]  # wq_du, wr_du, gate_attn, sink, wk_dv, wv_dv (+3 pad rows)
SINK = 3
K = 128


class FakeQKVLayer(torch.nn.Module):
    """Minimal attention-like module with fused qkvr + wo_ud, like Inkling2Attention."""

    def __init__(self, shard_rows=SHARD_ROWS, k=K):
        super().__init__()
        self.split_sizes = list(shard_rows) + [3]  # trailing pad like the real model
        self.q_side_splits = [*shard_rows[:4], -sum(shard_rows[:4]) % 8]
        self.qkvr = torch.nn.Linear(k, sum(shard_rows) + 3, bias=False, dtype=torch.bfloat16)
        self.wo_ud = torch.nn.Linear(k, 32, bias=False, dtype=torch.bfloat16)


class FakeModel(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.model = torch.nn.ModuleDict({"layers": torch.nn.ModuleDict({"0": torch.nn.ModuleDict({"attn": layer})})})
        self.lm_head = torch.nn.Linear(K, 64, bias=False, dtype=torch.bfloat16)
        self.logits_processor = type("L", (), {})()  # no _apply_head: the head is left alone


def qkvr_parts(m, w, order):
    """{shard_id: {"packed", "scale"}} as the patched load_weights collects them (sink is bf16: absent)."""
    parts, off = {}, 0
    for i, rows in enumerate(SHARD_ROWS):
        if i != SINK:
            p, s_kn, _ = m.quantize_mxfp4(w[off:off + rows])
            parts[i] = {"packed": p, "scale": s_kn.T.contiguous()}
        off += rows
    return {i: parts[i] for i in order}


@pytest.mark.parametrize("order", [[0, 1, 2, 4, 5], [5, 4, 2, 1, 0], [4, 0, 5, 2, 1]])
def test_fused_qkvr_prequant_matches_load_time_quantization(order):
    """Shards land at their true rows whatever the arrival order, the bf16 sink rows are quantized at
    load, and every entry (whole weight and the q-side / k / v row slices) is bit-identical to the
    knob path's register() of the same bf16 weight."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="gemv", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    m._mx = object()  # pretend the HIP GEMV is importable; only the tile packing is exercised
    torch.manual_seed(5)
    w = torch.randn(sum(SHARD_ROWS) + 3, K, dtype=torch.bfloat16)
    w[-3:] = 0  # pad rows

    ref = FakeQKVLayer()
    ref.qkvr.weight.data = w.clone()
    m.register(ref.qkvr.weight, _rows := m._qkvr_rows(ref))

    layer = FakeQKVLayer()
    layer.qkvr.weight.data = torch.randn_like(w) * 100  # rows the checkpoint never writes: must be ignored
    s0 = sum(SHARD_ROWS[:SINK])
    layer.qkvr.weight.data[s0:s0 + SHARD_ROWS[SINK]] = w[s0:s0 + SHARD_ROWS[SINK]]  # the bf16 sink, normal loader
    model = FakeModel(layer)
    model._mxfp4_shards = {"model.layers.0.attn.qkvr.weight": qkvr_parts(m, w, order)}
    m.process_target(model)

    assert m._is_stub(layer.qkvr.weight.data)
    for (r0, n) in [(0, len(w))] + _rows:
        a = m._CACHE[m._key(layer.qkvr.weight.data[r0:r0 + n])]
        b = m._CACHE[m._key(ref.qkvr.weight.data[r0:r0 + n])]
        assert torch.equal(a["qt"], b["qt"]) and torch.equal(a["st"], b["st"]), (r0, n)


def test_prequant_pair_incomplete_raises():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    layer = FakeQKVLayer()
    model = FakeModel(layer)
    parts = qkvr_parts(m, torch.randn(sum(SHARD_ROWS) + 3, K, dtype=torch.bfloat16), [0, 1, 2, 4, 5])
    del parts[1]["scale"]
    model._mxfp4_shards = {"model.layers.0.attn.qkvr.weight": parts}
    with pytest.raises(ValueError, match="weight_scale"):
        m.process_target(model)


def test_prequant_parts_are_released_after_load():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    layer = FakeQKVLayer()
    p, s, _ = m.quantize_mxfp4(layer.wo_ud.weight.data)
    model = FakeModel(layer)
    model._mxfp4_shards = {"model.layers.0.attn.wo_ud.weight": {None: {"packed": p, "scale": s.T.contiguous()}}}
    m.process_target(model)
    assert model._mxfp4_shards == {}  # the CPU copies of the checkpoint tensors are not kept alive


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
    """A prequantized checkpoint turns the dispatch on without the env knob; tensors absent from it stay bf16,
    and the drafter's own linears are NOT quantized unless the user set the knob (like with a bf16 checkpoint)."""
    M = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    assert not M.ENABLED
    layer = FakeQKVLayer()
    model = FakeModel(layer)
    w = layer.wo_ud.weight.data
    p, sc, _ = M.quantize_mxfp4(w)
    model._mxfp4_shards = {"model.layers.0.attn.wo_ud.weight": {None: {"packed": p, "scale": sc.T.contiguous()}}}
    seen = []
    M.register = lambda *a, **k: seen.append(a[0].shape)
    M.process_target(model)
    assert M.ENABLED and not M.DFLASH_MXFP4
    assert seen == []                                   # qkvr + head stay bf16 (no knob), nothing requantized
    assert M._is_stub(layer.wo_ud.weight.data)

    class Draft(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.qkv_proj = torch.nn.Linear(K, 96, bias=False, dtype=torch.bfloat16)
    d = Draft()
    M.process_draft(d)
    assert not M._is_stub(d.qkv_proj.weight.data)       # knob off: the draft stays bf16



# ---------------------------------------------------------------------------
# The PATCHED vLLM Inkling2ForConditionalGeneration.load_weights, run on CPU with the model's real name
# mapping (_renames/_shards are read from the same file). Needs the tree ci/patch_dryrun.sh leaves behind
# (.dryrun*/venv/.../site-packages) or RADIANCE_PATCHED_MODEL_PY; skipped without it.
# ---------------------------------------------------------------------------

import ast
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

_SENTINEL = "name.rpartition(\"_\")[0] in params"


def _patched_model_py():
    env = os.environ.get("RADIANCE_PATCHED_MODEL_PY")
    cands = [Path(env)] if env else sorted(Path(__file__).resolve().parents[3].glob(
        ".dryrun*/venv/lib/python*/site-packages/vllm/models/inkling2/nvidia/model.py"))
    for c in cands:
        if c.is_file() and _SENTINEL in c.read_text():
            return c
    pytest.skip("no patched vllm/models/inkling2/nvidia/model.py (run ci/patch_dryrun.sh)")


def _real_loader():
    """(unbound load_weights, _renames, _shards) of the patched model.py."""
    src = _patched_model_py().read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "Inkling2ForConditionalGeneration")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_weights")
    attrs = {t.id: ast.literal_eval(n.value) for n in cls.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name) and t.id in ("_renames", "_shards")}
    import re
    ns = {"re": re, "torch": torch, "Counter": Counter, "Callable": Callable, "Iterable": Iterable,
          "default_weight_loader": lambda p, w: p.data.copy_(w)}
    exec(textwrap.dedent(ast.get_source_segment(src, fn)), ns)
    return ns["load_weights"], attrs["_renames"], attrs["_shards"]


def _fake_model(params, num_layers=2):
    load_weights, renames, shards = _real_loader()
    return SimpleNamespace(named_parameters=lambda: params.items(), text_config=SimpleNamespace(num_hidden_layers=num_layers),
                           visual=None, _renames=renames, _shards=shards), load_weights


def _qkvr_param():
    p = torch.nn.Parameter(torch.zeros(sum(SHARD_ROWS) + 3, K, dtype=torch.bfloat16), requires_grad=False)
    offs = [sum(SHARD_ROWS[:i]) for i in range(6)]
    p.weight_loader = lambda param, w, sid: param.data[offs[sid]:offs[sid] + w.shape[0]].copy_(w)
    return p


def test_patched_load_weights_collects_prequant_parts_in_any_order():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="w4a16")
    torch.manual_seed(9)
    w = torch.randn(sum(SHARD_ROWS) + 3, K, dtype=torch.bfloat16)
    qkvr = _qkvr_param()
    params = {"model.layers.0.attn.qkvr.weight": qkvr,
              "model.layers.0.attn.wo_ud.weight": torch.nn.Parameter(torch.zeros(32, K, dtype=torch.bfloat16)),
              "lm_head.weight": torch.nn.Parameter(torch.zeros(64, K, dtype=torch.bfloat16))}
    parts = qkvr_parts(m, w, [0, 1, 2, 4, 5])
    names = {0: "wq_du", 1: "wr_du", 2: "gate_attn", 4: "wk_dv", 5: "wv_dv"}
    ck = [(f"model.llm.layers.0.attn.{names[i]}.weight_{kind}", parts[i][kind if kind == "packed" else "scale"])
          for i in parts for kind in ("scale", "packed")]
    s0 = sum(SHARD_ROWS[:SINK])
    ck.append(("model.llm.layers.0.attn.attn_sink_proj.weight", w[s0:s0 + SHARD_ROWS[SINK]]))  # stays bf16
    wo = torch.randint(0, 255, (32, K // 2), dtype=torch.uint8)
    head = torch.randint(0, 255, (64, K // 2), dtype=torch.uint8)
    z = torch.zeros(32, K // 32, dtype=torch.uint8)
    ck += [("model.llm.layers.0.attn.wo_ud.weight_scale", z), ("model.llm.layers.0.attn.wo_ud.weight_packed", wo),
           ("model.llm.unembed.weight_packed", head), ("model.llm.unembed.weight_scale", torch.zeros(64, K // 32, dtype=torch.uint8)),
           ("model.llm.layers.5.attn.wq_du.weight_packed", wo)]  # beyond the (truncated) layer count: skipped
    ck.reverse()  # arbitrary order, as across shards
    self, load_weights = _fake_model(params)
    loaded = load_weights(self, iter(ck))
    assert loaded == set(params)
    got = self._mxfp4_shards
    assert set(got) == {"model.layers.0.attn.qkvr.weight", "model.layers.0.attn.wo_ud.weight", "lm_head.weight"}
    assert set(got["model.layers.0.attn.qkvr.weight"]) == {0, 1, 2, 4, 5}  # shard ids of the model's own _shards
    assert torch.equal(got["model.layers.0.attn.qkvr.weight"][4]["packed"], parts[4]["packed"])
    assert torch.equal(got["lm_head.weight"][None]["packed"], head) and set(got["model.layers.0.attn.wo_ud.weight"]) == {None}
    assert torch.equal(qkvr.data[s0:s0 + SHARD_ROWS[SINK]], w[s0:s0 + SHARD_ROWS[SINK]])  # the sink went through the normal loader


def test_patched_load_weights_still_rejects_unknown_packed_tensor():
    self, load_weights = _fake_model({"model.layers.0.attn.wo_ud.weight": torch.nn.Parameter(torch.zeros(32, K, dtype=torch.bfloat16))})
    bad = [("model.llm.layers.0.attn.not_a_tensor.weight_packed", torch.zeros(4, 4, dtype=torch.uint8))]
    with pytest.raises(ValueError, match="Unexpected checkpoint tensor"):
        load_weights(self, iter(bad))


# ---------------------------------------------------------------------------
# DSpark fold of a prequantized (stubbed) lm_head: the default gemv entry keeps only the kernel tiles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["gemv", "w4a16", "w4a8"])
@pytest.mark.parametrize("n", [64, 77])  # 77: the last tile carries zero rows
def test_dequant_rows_recovers_the_checkpoint_weight_from_any_mode(mode, n):
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE=mode)
    torch.manual_seed(11)
    packed, scale_kn, _ = m.quantize_mxfp4(torch.randn(n, 128, dtype=torch.bfloat16))
    ent = m._prequant_entry(packed, scale_kn.T.contiguous())
    like = torch.nn.Parameter(torch.zeros(n, 128, dtype=torch.bfloat16)).data
    like = m._stub(like)
    rows = m.DequantRows(ent, n, like)
    assert rows.shape == (n, 128) and rows.new_empty((n, 4)).shape == (n, 4)
    got = torch.cat([rows[a:a + 32] for a in range(0, n, 32)])  # the fold's chunked reads
    assert torch.equal(got, m.dequant_mxfp4(packed, scale_kn))


def test_unpack_mx4_inverts_pack_mx4():
    m = load()
    torch.manual_seed(12)
    packed, scale_kn, _ = m.quantize_mxfp4(torch.randn(70, 192, dtype=torch.bfloat16))
    qt, st = m.pack_mx4(packed, scale_kn)
    p2, s2 = m.unpack_mx4(qt, st)
    assert torch.equal(p2[:70], packed) and torch.equal(s2[:, :70], scale_kn)


def test_assemble_moves_checkpoint_parts_to_the_weight_device():
    """Checkpoint parts arrive on CPU, the weight (and quantized/pad rows) live on the GPU: cat must not mix devices."""
    M = load()
    K = 64
    w = torch.empty((4 + 8, K), dtype=torch.bfloat16, device="meta")   # 1 checkpoint part (4 rows) + 8 pad rows
    part = {"packed": torch.zeros((4, K // 2), dtype=torch.uint8), "scale": torch.zeros((4, K // 32), dtype=torch.uint8)}
    sizes = [4] + [0] * 5 + [8]
    p, s = M._assemble("x.qkvr.weight", {0: part}, w, sizes)
    assert p.device.type == "meta" and s.device.type == "meta" and p.shape == (12, K // 2)

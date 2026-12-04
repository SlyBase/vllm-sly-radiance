"""Pre-quantized dense-MXFP4 checkpoint, loader side (CPU only).

Spec under test (docs/INKLING2-MINI.md "Pre-quantized checkpoint"):
  * `<name>.weight_packed` u8 [N, K/2] + `<name>.weight_scale` u8 E8M0 [N, K/32] are served AS THEY ARE:
    bit-exact codes, no requantization -- so GPTQ codes (not what RTN would write) survive loading.
  * the fused qkvr takes ALL six shards (wq_du, wr_du, gate_attn, attn_sink_proj, wk_dv, wv_dv) or none.
  * the host never holds a bf16/fp32 copy of the dense weights while loading.
"""
import ast
import os
import shutil
import subprocess
import sys
import types
import typing
from collections import Counter
from pathlib import Path

import pytest
import torch

from test_prequant_ckpt import FakeQKVLayer, load, ref_dequant

REPO = Path(__file__).resolve().parents[3]
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def gptq_like_codes(n, k, seed):
    """Random codes + random E8M0 scales: NOT what RTN writes for the weights they decode to."""
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    scale = torch.randint(120, 130, (n, k // 32), dtype=torch.uint8, generator=g)  # checkpoint layout [N, K/32]
    return packed, scale


# --------------------------------------------------------------------------- 1. bit-exact, non-RTN codes

@pytest.mark.parametrize("mode", ["w4a16", "gemv"])
def test_non_rtn_codes_are_served_bit_exact(mode):
    m = load(RADIANCE_INKLING2_MXFP4_DENSE="1", RADIANCE_INKLING2_MXFP4_DENSE_MODE=mode,
             RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="32")
    n, k = 64, 256
    packed, scale = gptq_like_codes(n, k, 0)
    dq = ref_dequant(packed, scale.T.contiguous()).to(torch.bfloat16)
    rtn, rtn_scale, _ = m.quantize_mxfp4(dq)  # premise: re-quantizing the decoded weight changes the codes
    assert not (torch.equal(rtn, packed) and torch.equal(rtn_scale.T, scale))

    p = torch.nn.Parameter(torch.empty(n, k, dtype=torch.bfloat16), requires_grad=False)
    m.register_prequant(p, packed, scale)
    ent = m._CACHE[m._key(p.data)]
    if mode == "gemv":
        qt, st = m.pack_mx4(packed, scale.T.contiguous())  # the checkpoint's own bytes, tiled
        assert torch.equal(ent["qt"], qt) and torch.equal(ent["st"], st)
    else:  # served dequant == checkpoint dequant, exactly
        assert torch.equal(ent["packed"], packed) and torch.equal(ent["scale"].T, scale)
        x = torch.randn(3, k, dtype=torch.bfloat16)
        assert torch.equal(m.mxfp4_dense_linear(x, p.data), torch.nn.functional.linear(x, dq))


def test_gemv_row_slices_at_unaligned_offsets_equal_the_load_time_entries():
    """qkvr: the k / v slices start at q_side = 2q + rel + heads, rarely a multiple of the 16-row tile."""
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="gemv", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="8")
    k = 128
    layer = FakeQKVLayer([64, 16, 64, 5, 32, 32], k)  # q_side = 149, kv at 149 and 181
    rows = m._qkvr_rows(layer)
    assert any(r0 % m.MX_TILE for r0, _ in rows)
    packed, scale = gptq_like_codes(layer.qkvr.weight.shape[0], k, 1)
    m.register_prequant(layer.qkvr.weight, packed, scale, rows)
    got = [m._CACHE[m._key(layer.qkvr.weight.data[r0:r0 + n])] for r0, n in rows]
    for (r0, n), e in zip(rows, got):
        qt, st = m.pack_mx4(packed[r0:r0 + n], scale[r0:r0 + n].T.contiguous())
        if r0 % m.MX_TILE == 0:  # a view of the whole weight's tiles: the last one may run into the next rows
            full = n // m.MX_TILE
            assert torch.equal(e["qt"][:full], qt[:full]) and torch.equal(e["st"][:full], st[:full])
        else:
            assert torch.equal(e["qt"], qt) and torch.equal(e["st"], st)


# --------------------------------------------------------------------------- 2. shard bookkeeping

def test_prequant_add_moves_tensors_to_the_target_device_as_they_arrive():
    m = load()
    moved = []

    class T:  # a checkpoint tensor still on the host
        def __init__(self, tag):
            self.tag = tag

        def to(self, dev):
            moved.append((self.tag, dev))
            return ("on", dev, self.tag)

    store = {}
    base = m.prequant_add(store, "model.layers.0.attn.qkvr.weight_packed", 2, T("p"), "cuda:0")
    m.prequant_add(store, "model.layers.0.attn.qkvr.weight_scale", 2, T("s"), "cuda:0")
    assert base == "model.layers.0.attn.qkvr.weight"
    assert store[base][2] == {"packed": ("on", "cuda:0", "p"), "scale": ("on", "cuda:0", "s")}
    assert moved == [("p", "cuda:0"), ("s", "cuda:0")]


def _shards(rows, k=64):
    return {i: {"packed": torch.full((r, k // 2), i, dtype=torch.uint8),
                "scale": torch.full((r, k // 32), 100 + i, dtype=torch.uint8)} for i, r in enumerate(rows)}


def test_merge_orders_shards_by_id_whatever_the_arrival_order():
    m = load()
    sh = _shards([4, 2, 4, 1, 3, 3])
    store = {"a.attn.qkvr.weight": {i: sh[i] for i in (5, 0, 3, 1, 4, 2)}}
    out = m.prequant_merge(store, {".attn.qkvr.": 6})["a.attn.qkvr.weight"]
    assert out["packed"][:, 0].tolist() == [i for i, r in enumerate([4, 2, 4, 1, 3, 3]) for _ in range(r)]
    assert out["scale"].shape == (17, 2)


def test_merge_refuses_a_partially_prequantized_qkvr():
    """A missing shard (attn_sink_proj left bf16) would shift every later row: fail instead."""
    m = load()
    sh = _shards([4, 2, 4, 1, 3, 3])
    store = {"a.attn.qkvr.weight": {i: sh[i] for i in (0, 1, 2, 4, 5)}}
    with pytest.raises(ValueError, match=r"qkvr.*\[0, 1, 2, 4, 5\].*6"):
        m.prequant_merge(store, {".attn.qkvr.": 6})


def test_merge_refuses_a_packed_tensor_without_its_scale():
    m = load()
    store = {"a.attn.wo_ud.weight": {None: {"packed": torch.zeros(4, 4, dtype=torch.uint8)}}}
    with pytest.raises(ValueError, match="weight_scale"):
        m.prequant_merge(store, {})


# --------------------------------------------------------------------------- 3. the patched load_weights

def _patched_load_weights(tmp_path):
    src = os.environ.get("INKLING_VLLM_SRC")
    if not src or not Path(src, "models/inkling2/nvidia/model.py").exists():
        pytest.skip("INKLING_VLLM_SRC not set")
    shutil.copytree(src, tmp_path / "vllm", ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ, RADIANCE_PATCH_TARGET_DIR=str(tmp_path), PYTHONPATH=str(REPO))
    for p in ("patch_inkling2_gfx12.py", "patch_inkling2_mxfp4dense.py"):
        r = subprocess.run([sys.executable, str(REPO / "sly" / p)], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
    text = (tmp_path / "vllm/models/inkling2/nvidia/model.py").read_text()
    cls = next(c for c in ast.parse(text).body if isinstance(c, ast.ClassDef)
               and c.name == "Inkling2ForConditionalGeneration")
    fn = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "load_weights")
    consts = {t.id: ast.literal_eval(a.value) for a in cls.body if isinstance(a, ast.Assign)
              for t in a.targets if isinstance(t, ast.Name) and t.id in ("_renames", "_shards")}
    ns = {"re": __import__("re"), "torch": torch, "Counter": Counter, "Callable": typing.Callable,
          "Iterable": typing.Iterable, "default_weight_loader": lambda p, w: p.data.copy_(w)}
    exec(compile(ast.Module([fn], []), "patched", "exec"), ns)
    return ns["load_weights"], consts, text


def _model_stub(consts, shard_rows, k):
    """Just what the patched load_weights touches: named_parameters, text_config, _renames/_shards."""
    class S(torch.nn.Module):
        _renames, _shards = consts["_renames"], consts["_shards"]
        visual = None
        text_config = types.SimpleNamespace(num_hidden_layers=1)

        def __init__(s):
            super().__init__()
            s.model = torch.nn.Module()
            s.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            s.model.layers[0].attn = FakeQKVLayer(shard_rows, k)
            s.lm_head = torch.nn.Linear(k, 64, bias=False, dtype=torch.bfloat16)
            for lin in (s.model.layers[0].attn.qkvr, s.model.layers[0].attn.wo_ud, s.lm_head):
                lin.weight.weight_loader = lambda p, w, shard=None: pytest.fail("bf16 weight loader ran")

    return S()


def _ckpt_stream(shard_rows, k, order):
    names = {0: "wq_du", 1: "wr_du", 2: "gate_attn", 3: "attn_sink_proj", 4: "wk_dv", 5: "wv_dv"}
    seen = {}
    for i in order:
        p, s = gptq_like_codes(shard_rows[i], k, 10 + i)
        seen[i] = (p, s)
    out = []
    for i in order:
        base = f"model.llm.layers.0.attn.{names[i]}.weight"
        out += [(base + "_packed", seen[i][0]), (base + "_scale", seen[i][1])]
    for base, n in (("model.llm.layers.0.attn.wo_ud.weight", 32), ("model.llm.unembed.weight", 64)):
        p, s = gptq_like_codes(n, k, 99)
        out += [(base + "_packed", p), (base + "_scale", s)]
    return out, seen


def test_patched_load_weights_takes_a_fully_prequantized_checkpoint_without_bf16(tmp_path):
    load_weights, consts, _ = _patched_load_weights(tmp_path)
    rows, k = [64, 16, 64, 5, 32, 32], 128
    model = _model_stub(consts, rows, k)
    stream, seen = _ckpt_stream(rows, k, order=[5, 0, 3, 1, 4, 2])
    live = []

    def gen():  # one tensor alive at a time as far as the iterator is concerned
        for item in stream:
            live.append(item[0])
            yield item

    loaded = load_weights(model, gen())
    assert len(live) == len(stream)
    assert {"lm_head.weight", "model.layers.0.attn.wo_ud.weight", "model.layers.0.attn.qkvr.weight"} <= loaded
    q = model._mxfp4_prequant["model.layers.0.attn.qkvr.weight"]
    assert torch.equal(q["packed"], torch.cat([seen[i][0] for i in range(6)]))
    assert torch.equal(q["scale"], torch.cat([seen[i][1] for i in range(6)]))
    assert set(model._mxfp4_prequant) == {"model.layers.0.attn.qkvr.weight",
                                          "model.layers.0.attn.wo_ud.weight", "lm_head.weight"}


def test_patched_load_weights_rejects_a_qkvr_with_one_bf16_shard(tmp_path):
    load_weights, consts, _ = _patched_load_weights(tmp_path)
    rows, k = [64, 16, 64, 5, 32, 32], 128
    model = _model_stub(consts, rows, k)
    stream, _ = _ckpt_stream(rows, k, order=[0, 1, 2, 3, 4, 5])
    stream = [t for t in stream if "attn_sink_proj" not in t[0]]
    stream.append(("model.llm.layers.0.attn.attn_sink_proj.weight", torch.zeros(5, k, dtype=torch.bfloat16)))
    model.model.layers[0].attn.qkvr.weight.weight_loader = lambda p, w, shard=None: None
    with pytest.raises(ValueError, match="qkvr"):
        load_weights(model, iter(stream))


def test_bf16_checkpoint_goes_the_stock_path(tmp_path):
    load_weights, consts, text = _patched_load_weights(tmp_path)
    assert "default_weight_loader" in text
    rows, k = [64, 16, 64, 5, 32, 32], 128
    model = _model_stub(consts, rows, k)
    got = []
    for lin in (model.model.layers[0].attn.qkvr, model.model.layers[0].attn.wo_ud, model.lm_head):
        lin.weight.weight_loader = lambda p, w, shard=None: got.append(tuple(w.shape))
    names = {0: "wq_du", 1: "wr_du", 2: "gate_attn", 3: "attn_sink_proj", 4: "wk_dv", 5: "wv_dv"}
    stream = [(f"model.llm.layers.0.attn.{names[i]}.weight", torch.zeros(r, k, dtype=torch.bfloat16))
              for i, r in enumerate(rows)]
    stream += [("model.llm.layers.0.attn.wo_ud.weight", torch.zeros(32, k, dtype=torch.bfloat16)),
               ("model.llm.unembed.weight", torch.zeros(64, k, dtype=torch.bfloat16))]
    load_weights(model, iter(stream))
    assert len(got) == 8 and model._mxfp4_prequant == {}


# --------------------------------------------------------------------------- 4. RAM: no dense bf16/fp32 copy

class _BigFloats(torch.utils._python_dispatch.TorchDispatchMode):
    """Records every op output of a float dtype that holds at least `limit` elements in NEW storage
    (a view of an existing tensor, like `p.data`, allocates nothing)."""

    def __init__(self, limit):
        super().__init__()
        self.limit, self.hits = limit, []

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        old = {t.untyped_storage().data_ptr() for t in torch.utils._pytree.tree_leaves((args, kwargs))
               if isinstance(t, torch.Tensor)}
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.untyped_storage().data_ptr() not in old                     and t.untyped_storage().nbytes() >= self.limit * t.element_size():
                self.hits.append((str(func), tuple(t.shape), t.dtype))
        return out


def test_prequant_registration_allocates_no_dense_float_copy():
    m = load(RADIANCE_INKLING2_MXFP4_DENSE_MODE="gemv", RADIANCE_INKLING2_MXFP4_DENSE_MIN_N="8")
    m._mx = types.SimpleNamespace()  # "the HIP GEMV is importable": the CPU test never launches it
    layer = FakeQKVLayer([128, 32, 128, 8, 64, 64], 256)  # qkvr 424 x 256 = 108544 weights
    p, s = gptq_like_codes(layer.qkvr.weight.shape[0], 256, 3)
    model = types.SimpleNamespace(
        named_modules=lambda: [("a", layer)], parameters=lambda: iter([layer.qkvr.weight]),
        logits_processor=object(), _mxfp4_prequant={"a.qkvr.weight": {"packed": p, "scale": s}})
    layer.wo_ud.weight.data = torch.empty(0, 256, dtype=torch.bfloat16)  # not under test here
    with _BigFloats(limit=layer.qkvr.weight.numel() // 2) as mode:
        m.process_target(model)
    assert mode.hits == [], mode.hits
    assert m._is_stub(layer.qkvr.weight.data)

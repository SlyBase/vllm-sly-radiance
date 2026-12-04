"""CPU tests for the offline Swift-Inkling-2-Mini packer (calib/pack_ckpt.py) and verifier (calib/verify_ckpt.py).

A tiny synthetic checkpoint with the real tensor names/dtypes: layers 0-1 NVFP4 experts, layer 2 MXFP8 (the
"coda"), dense bf16 projections, router/norm/controller/vision tensors that must stay bf16.
"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calib"))
sys.path.insert(0, str(HERE.parent))

import pack_ckpt as P  # noqa: E402
import radiance_inkling2_mxfp4dense as MD  # noqa: E402

H, E, I = 64, 2, 32  # hidden (= K of the dense weights), experts, expert intermediate
L = "model.llm.layers"
DENSE_SHAPES = {"wq_du": (256, H), "gate_attn": (256, H), "wk_dv": (256, H), "wv_dv": (256, H),
                "wr_du": (256, H), "wo_ud": (256, 128)}
CODA = 2


def _g():
    return torch.Generator().manual_seed(1234)


def _bf(g, *shape):
    return torch.randn(*shape, generator=g).to(torch.bfloat16)


def _u8(g, *shape):
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)


def _f8(g, *shape):
    return torch.randn(*shape, generator=g).abs().clamp(max=400).to(torch.float8_e4m3fn)


def nvfp4_experts(g, prefix):
    t = {}
    for proj, (n, k) in (("w13", (2 * I, H)), ("w2", (H, I))):
        t[f"{prefix}.{proj}_weight"] = _u8(g, E, n, k // 2)
        t[f"{prefix}.{proj}_weight_scale"] = _f8(g, E, n, k // 16)
        t[f"{prefix}.{proj}_weight_amax"] = torch.rand(E, generator=g) + 1
        t[f"{prefix}.{proj}_weight_outer_scale_denominator"] = torch.full((1,), 2688.0)
    return t


def mxfp8_experts(g, prefix):
    t = {}
    for proj, (n, k) in (("w13", (2 * I, H)), ("w2", (H, I))):
        t[f"{prefix}.{proj}_weight"] = _f8(g, E, n, k)
        t[f"{prefix}.{proj}_weight_scale"] = _u8(g, E, n, k // 32)
    return t


def src_tensors():
    g = _g()
    t = {"model.llm.embed.weight": _bf(g, 320, H), "model.llm.embed_norm.weight": _bf(g, H),
         "model.llm.norm.weight": _bf(g, H), "model.llm.unembed.weight": _bf(g, 320, H),
         "model.llm.attn_res.output_query": torch.randn(H, generator=g),
         "model.visual.proj_in.weight": _bf(g, 256, H),  # bf16 [N>=256, K%64==0] but NOT a dense target
         "model.visual.backbone.layers.0.ln_1.weight": _bf(g, 32)}
    for n in range(3):
        a = f"{L}.{n}.attn"
        for name, shape in DENSE_SHAPES.items():
            t[f"{a}.{name}.weight"] = _bf(g, *(128, H) if (n, name) == (1, "wr_du") else shape)  # N < 256: stays bf16
        t[f"{a}.attn_sink_proj.weight"] = _bf(g, 24, H)
        t[f"{L}.{n}.attn_norm.weight"] = _bf(g, H)
        t[f"{L}.{n}.mlp.gate.weight"] = _bf(g, 8, H)
        t[f"{L}.{n}.mlp.gate.bias"] = torch.randn(8, generator=g)
        t[f"{L}.{n}.controllers.k.down_weight"] = _bf(g, 64, 128)
        t.update((mxfp8_experts if n == CODA else nvfp4_experts)(g, f"{L}.{n}.mlp.experts"))
    return t


def dense_bases():
    """checkpoint base names (no '.weight') of the weights that become MXFP4 (the N < 256 wr_du of layer 1 does not)"""
    return [f"{L}.{n}.attn.{name}" for n in range(3) for name in DENSE_SHAPES
            if (n, name) != (1, "wr_du")] + ["model.llm.unembed"]


def coda_tensors():
    """what calib/experts4.py writes: the layer-2 experts in the NVFP4 layout under the checkpoint's own names"""
    return nvfp4_experts(torch.Generator().manual_seed(99), f"{L}.{CODA}.mlp.experts")


def codes_tensors(bases=None):
    """GPTQ-style codes input: random bytes (so they differ from RTN of the source) in the documented layout"""
    g = torch.Generator().manual_seed(7)
    t = {}
    for b in bases or dense_bases():
        n, k = src_tensors()[f"{b}.weight"].shape
        t[f"{b}.weight_packed"], t[f"{b}.weight_scale"] = _u8(g, n, k // 2), _u8(g, n, k // 32)
    return t


def quant_groups():
    names = sorted(src_tensors())
    nv = [n for n in names if ".experts.w" in n and n.endswith("_weight") and n.split(".")[3] in "01"]
    mx = [n for n in names if ".experts.w" in n and n.endswith("_weight") and n.split(".")[3] == str(CODA)]
    bf = [n for n in names if ".experts." not in n and src_tensors()[n].dtype == torch.bfloat16]
    return {"model": {"parameter_groups": [
        {"compute_dtype": "bfloat16", "tensors": bf, "weight_transform": "cast"},
        {"compute_dtype": "nvfp4", "tensors": nv, "weight_block_shape": [1, 16]},
        {"compute_dtype": "mxfp8", "tensors": mx, "weight_block_shape": [32, 32]}]}, "quant_method": "inkling2"}


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "src"
    (d / "tiktoken").mkdir(parents=True)
    (d / ".cache").mkdir()
    (d / ".cache" / "junk").write_text("x")
    t = src_tensors()
    save_file(t, str(d / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 1}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in t}}))
    save_file({"fuse_weight": _bf(_g(), 8, 8)}, str(d / "mtp.safetensors"))
    (d / "config.json").write_text(json.dumps({"architectures": ["X"], "quantization_config": {"quant_algo": "NVFP4"}}))
    (d / "hf_quant_config.json").write_text(json.dumps(quant_groups()))
    for f, c in (("tokenizer.json", "{}"), ("chat_template.jinja", "tpl"), ("LICENSE", "Apache"), ("NOTICE", "n"),
                 ("README.md", "r"), ("processor_config.json", "{}"), ("tiktoken/x.bin", "bin")):
        (d / f).write_text(c)
    return d


@pytest.fixture
def drafter(tmp_path):
    d = tmp_path / "drafter"
    d.mkdir()
    (d / "config.json").write_text('{"d": 1}')
    save_file({"w": _bf(_g(), 4, 4)}, str(d / "model.safetensors"))
    return d


@pytest.fixture
def codes(tmp_path):
    """one file per layer + one for the head: a directory input"""
    d = tmp_path / "codes"
    d.mkdir()
    all_ = codes_tensors()
    for key in ("0", "1", "2", "unembed"):
        save_file({k: v for k, v in all_.items() if f".{key}." in k or key == "unembed" and "unembed" in k},
                  str(d / f"codes-{key}.safetensors"))
    return d


@pytest.fixture
def coda(tmp_path):
    f = tmp_path / "experts4.safetensors"
    save_file(coda_tensors(), str(f), metadata={"format": "inkling2-experts-nvfp4-v1"})
    return f


def read_all(out):
    """{name: (dtype, shape, raw bytes)} over every shard of `out`, via the safetensors library"""
    res = {}
    for f in sorted(Path(out).glob("model-*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                t = h.get_tensor(k)
                res[k] = (t.dtype, tuple(t.shape), t.contiguous().view(torch.uint8).flatten().numpy().tobytes())
    return res


def raw(t):
    return t.contiguous().view(torch.uint8).flatten().numpy().tobytes()


def pack(src, out, **kw):
    return P.pack(str(src), str(out), **kw)


# ---------------------------------------------------------------- dense codes

def test_codes_written_bit_exact(src, tmp_path, codes):
    out = tmp_path / "out"
    pack(src, out, codes=str(codes))
    got = read_all(out)
    for name, want in codes_tensors().items():
        assert got[name][:2] == (torch.uint8, tuple(want.shape)), name
        assert got[name][2] == raw(want), name
    assert not any(n.endswith(f"{b}.weight") for n in got for b in dense_bases())  # the bf16 weight is gone


def test_dense_without_codes_stays_bf16(src, tmp_path):
    out = tmp_path / "out"
    pack(src, out)
    got, want = read_all(out), src_tensors()
    assert set(got) == set(want)
    assert all(got[k][2] == raw(v) for k, v in want.items())


def test_rtn_fallback_matches_runtime_quantizer(src, tmp_path):
    out = tmp_path / "out"
    pack(src, out, rtn_fallback=True)
    got, want = read_all(out), src_tensors()
    for b in dense_bases():
        p, s, _ = MD.quantize_mxfp4(want[f"{b}.weight"], clip="rtn")
        assert got[f"{b}.weight_packed"][2] == raw(p), b
        assert got[f"{b}.weight_scale"][2] == raw(s.T), b  # [K/32, N] in memory -> [N, K/32] in the checkpoint
        assert got[f"{b}.weight_scale"][1] == (p.shape[0], p.shape[1] * 2 // 32)


def test_rtn_fallback_mse_clip(src, tmp_path):
    out = tmp_path / "out"
    pack(src, out, rtn_fallback=True, clip="mse")
    b = f"{L}.0.attn.wq_du"
    p, s, _ = MD.quantize_mxfp4(src_tensors()[f"{b}.weight"], clip="mse")
    assert read_all(out)[f"{b}.weight_packed"][2] == raw(p)


def test_codes_win_over_rtn_and_rest_falls_back(src, tmp_path):
    part = tmp_path / "codes.safetensors"
    save_file(codes_tensors([f"{L}.0.attn.wq_du"]), str(part))
    out = tmp_path / "out"
    pack(src, out, codes=str(part), rtn_fallback=True)
    got, want = read_all(out), src_tensors()
    assert got[f"{L}.0.attn.wq_du.weight_packed"][2] == raw(codes_tensors([f"{L}.0.attn.wq_du"])[f"{L}.0.attn.wq_du.weight_packed"])
    assert got[f"{L}.0.attn.wk_dv.weight_packed"][2] == raw(MD.quantize_mxfp4(want[f"{L}.0.attn.wk_dv.weight"])[0])


def test_non_target_tensors_never_quantized(src, tmp_path):
    out = tmp_path / "out"
    pack(src, out, codes=None, rtn_fallback=True)
    got, want = read_all(out), src_tensors()
    keep = ["model.llm.embed.weight", "model.visual.proj_in.weight", f"{L}.1.attn.wr_du.weight",  # N < 256
            f"{L}.0.mlp.gate.weight", f"{L}.0.controllers.k.down_weight", f"{L}.0.attn.attn_sink_proj.weight"]
    for k in keep:
        assert got[k][2] == raw(want[k]), k
    assert f"{L}.1.attn.wr_du.weight_packed" not in got


def test_quantizer_constants_follow_runtime():
    assert (P.MIN_N, P.K_MULT) == (MD.MIN_N, MD.MX_GROUP)


@pytest.mark.parametrize("bad", ["shape", "dtype", "unknown", "half"])
def test_bad_codes_rejected(src, tmp_path, bad):
    t = codes_tensors()
    b = f"{L}.0.attn.wq_du"
    if bad == "shape":
        t[f"{b}.weight_packed"] = t[f"{b}.weight_packed"][:, :-2].contiguous()
    elif bad == "dtype":
        t[f"{b}.weight_scale"] = t[f"{b}.weight_scale"].to(torch.int16)
    elif bad == "unknown":
        t["model.llm.layers.0.attn.nope.weight_packed"] = t[f"{b}.weight_packed"].clone()
    else:
        del t[f"{b}.weight_scale"]
    f = tmp_path / "c.safetensors"
    save_file(t, str(f))
    with pytest.raises(ValueError, match="codes"):
        pack(src, tmp_path / "out", codes=str(f))


# ---------------------------------------------------------------- experts / coda

def test_experts_verbatim_and_coda_mxfp8_copied_without_coda(src, tmp_path):
    out = tmp_path / "out"
    pack(src, out)
    got, want = read_all(out), src_tensors()
    for k, v in want.items():
        if ".experts." in k:
            assert got[k][:2] == (v.dtype, tuple(v.shape)) and got[k][2] == raw(v), k
    assert got[f"{L}.{CODA}.mlp.experts.w13_weight"][0] == torch.float8_e4m3fn


def test_coda_written_as_nvfp4(src, tmp_path, coda):
    out = tmp_path / "out"
    pack(src, out, coda=str(coda))
    got = read_all(out)
    for k, v in coda_tensors().items():
        assert got[k][:2] == (v.dtype, tuple(v.shape)) and got[k][2] == raw(v), k
    ref = f"{L}.0.mlp.experts"  # same names/dtypes/shapes as the native NVFP4 layers (here: same fixture shapes)
    for suf in ("w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
                "w2_weight", "w2_weight_scale", "w2_weight_amax", "w2_weight_outer_scale_denominator"):
        assert got[f"{L}.{CODA}.mlp.experts.{suf}"][:2] == got[f"{ref}.{suf}"][:2], suf


@pytest.mark.parametrize("bad", ["shape", "dtype", "missing", "layer0", "extra"])
def test_bad_coda_rejected(src, tmp_path, bad):
    t = coda_tensors()
    k = f"{L}.{CODA}.mlp.experts.w13_weight_scale"
    if bad == "shape":
        t[k] = t[k][:, :, :-1].contiguous()
    elif bad == "dtype":
        t[k] = t[k].to(torch.float32)
    elif bad == "missing":
        del t[f"{L}.{CODA}.mlp.experts.w2_weight_amax"]
    elif bad == "layer0":  # layer 0 is already NVFP4 in the source
        t.update(nvfp4_experts(_g(), f"{L}.0.mlp.experts"))
    else:
        t["model.llm.layers.2.mlp.experts.w9_weight"] = t[k].clone()
    f = tmp_path / "c.safetensors"
    save_file(t, str(f))
    with pytest.raises(ValueError, match="coda"):
        pack(src, tmp_path / "out", coda=str(f))


# ---------------------------------------------------------------- layout: shards, index, order, aux

def test_shard_limit_respected_and_index_correct(src, tmp_path, codes):
    out = tmp_path / "out"
    limit = 30_000
    pack(src, out, codes=str(codes), shard_gb=limit / 1e9)
    shards = sorted(out.glob("model-*.safetensors"))
    assert len(shards) > 3
    n = len(shards)
    assert [s.name for s in shards] == [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    total, seen = 0, {}
    for s in shards:
        hdr_len = struct.unpack("<Q", s.read_bytes()[:8])[0]
        hdr = json.loads(s.read_bytes()[8:8 + hdr_len])
        hdr.pop("__metadata__")
        data = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in hdr.values())
        assert len(hdr) == 1 or data <= limit, (s.name, data)
        assert s.stat().st_size == 8 + hdr_len + data
        seen.update({k: s.name for k in hdr})
        total += data
    assert idx["weight_map"] == seen
    assert idx["metadata"]["total_size"] == total


def test_output_is_deterministic(src, tmp_path, codes):
    for name in ("a", "b"):
        pack(src, tmp_path / name, codes=str(codes), rtn_fallback=True, shard_gb=0.00005)
    fa = sorted(str(p.relative_to(tmp_path / "a")) for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert fa == sorted(str(p.relative_to(tmp_path / "b")) for p in (tmp_path / "b").rglob("*") if p.is_file())
    for n in fa:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n


def test_tensors_grouped_by_layer_in_order(src, tmp_path, codes):
    out = tmp_path / "out"
    pack(src, out, codes=str(codes), shard_gb=0.00003)
    order = []
    for f in sorted(out.glob("model-*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            order += list(h.keys())
    layers = [int(n.split(".")[3]) for n in order if n.startswith(f"{L}.")]
    assert layers == sorted(layers)
    first = next(i for i, n in enumerate(order) if n.startswith(f"{L}."))
    assert not any(not n.startswith(f"{L}.") for n in order[first:])  # layer-less tensors come first, as one group


def test_aux_files_mtp_and_drafter_copied(src, tmp_path, drafter):
    out = tmp_path / "out"
    pack(src, out, drafter=str(drafter))
    for f in ("tokenizer.json", "chat_template.jinja", "LICENSE", "NOTICE", "README.md", "processor_config.json",
              "mtp.safetensors", "tiktoken/x.bin"):
        assert (out / f).read_bytes() == (src / f).read_bytes(), f
    for f in ("config.json", "model.safetensors"):
        assert (out / "dflash2" / f).read_bytes() == (drafter / f).read_bytes(), f
    assert not (out / ".cache").exists()


def test_configs_describe_the_checkpoint(src, tmp_path, codes, coda):
    out = tmp_path / "out"
    pack(src, out, codes=str(codes), coda=str(coda))
    cfg = json.loads((out / "config.json").read_text())
    want = {"dense": "mxfp4", "coda": "nvfp4", "codes": "gptq"}
    assert cfg["architectures"] == ["X"] and cfg["quantization_config"] == {"quant_algo": "NVFP4"}
    assert {k: cfg["radiance_prequant"][k] for k in want} == want
    assert "mxfp4_dense" in cfg  # the marker the loader (patch_inkling2_mxfp4dense) detects
    hq = json.loads((out / "hf_quant_config.json").read_text())
    assert hq["radiance_prequant"] == cfg["radiance_prequant"]
    groups = {g["compute_dtype"]: g["tensors"] for g in hq["model"]["parameter_groups"]}
    assert f"{L}.{CODA}.mlp.experts.w13_weight" in groups["nvfp4"] and "mxfp8" not in groups


def test_config_variants(src, tmp_path):
    for kw, want in (({}, {"dense": "bf16", "coda": "mxfp8", "codes": "none"}),
                     ({"rtn_fallback": True}, {"dense": "mxfp4", "coda": "mxfp8", "codes": "rtn"})):
        out = tmp_path / ("o" + "".join(kw))
        pack(src, out, **kw)
        cfg = json.loads((out / "config.json").read_text())
        assert {k: cfg["radiance_prequant"][k] for k in want} == want
        assert ("mxfp4_dense" in cfg) == (want["dense"] == "mxfp4")


def test_layers_subset_and_existing_out_refused(src, tmp_path, codes):
    out = tmp_path / "out"
    pack(src, out, codes=str(codes), layers=[0, 2])
    got = read_all(out)
    assert got and all(n.startswith(f"{L}.0.") or n.startswith(f"{L}.2.") for n in got)
    assert f"{L}.0.attn.wq_du.weight_packed" in got
    with pytest.raises(FileExistsError):
        pack(src, out)


def test_dry_run_reports_classes_and_writes_nothing(src, tmp_path, capsys):
    out = tmp_path / "out"
    rc = P.main([str(src), str(out), "--rtn-fallback", "--dry-run", "--shard-gb", "0.0001"])
    text = capsys.readouterr().out
    assert rc == 0 and not out.exists()
    for cls in ("dense_mxfp4_rtn", "experts_nvfp4", "coda_mxfp8", "other"):
        assert cls in text, cls
    assert "shard 1/" in text and "total" in text
    assert f"dense_mxfp4_rtn {len(dense_bases())} " in " ".join(text.split())  # tensors counted per weight


def test_cli_end_to_end(src, tmp_path, codes, coda, drafter):
    out = tmp_path / "out"
    rc = P.main([str(src), str(out), "--codes", str(codes), "--coda", str(coda), "--drafter", str(drafter),
                 "--shard-gb", "0.0001"])
    assert rc == 0 and (out / "model.safetensors.index.json").is_file() and (out / "dflash2" / "config.json").is_file()


# ---------------------------------------------------------------- verifier (verify_ckpt.py)

def V():
    import verify_ckpt
    return verify_ckpt


@pytest.fixture
def built(src, tmp_path, drafter, coda):
    """codes for layer 0 + head only: layers 1-2 dense come from the RTN fallback (all four tensor sources present)"""
    cf = tmp_path / "codes_part.safetensors"
    save_file(codes_tensors([b for b in dense_bases() if f"{L}.0." in b or "unembed" in b]), str(cf))
    kw = dict(codes=str(cf), coda=str(coda), drafter=str(drafter), rtn_fallback=True)
    out = tmp_path / "out"
    pack(src, out, shard_gb=0.0001, **kw)
    return out, kw


def check(out, src, **kw):
    return V().verify(str(out), str(src), **{**dict(shard_gb=0.0001), **kw})


def locate(out, name):
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    f = out / idx["weight_map"][name]
    data = f.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    a, b = json.loads(data[8:8 + n])[name]["data_offsets"]
    return f, 8 + n + a, b - a


def test_verify_accepts_a_correct_build(built, src):
    out, kw = built
    assert check(out, src, **kw) == []
    assert V().main([str(out), str(src), "--codes", kw["codes"], "--coda", kw["coda"], "--drafter", kw["drafter"],
                     "--rtn-fallback", "--shard-gb", "0.0001"]) == 0


@pytest.mark.parametrize("name", [
    "model.llm.embed.weight",                      # verbatim
    f"{L}.0.mlp.experts.w13_weight",               # native NVFP4 expert
    f"{L}.0.attn.wq_du.weight_packed",             # GPTQ codes
    f"{L}.1.attn.wq_du.weight_scale",              # RTN fallback
    f"{L}.2.mlp.experts.w2_weight_amax",           # coda NVFP4
    "model.llm.unembed.weight_scale"])
def test_verify_catches_a_flipped_byte(built, src, name, capsys):
    out, kw = built
    f, start, n = locate(out, name)
    b = bytearray(f.read_bytes())
    b[start + n // 2] ^= 0x01
    f.write_bytes(bytes(b))
    errs = check(out, src, **kw)
    assert errs and any(name in e for e in errs), errs
    assert V().main([str(out), str(src), "--codes", kw["codes"], "--coda", kw["coda"], "--rtn-fallback",
                     "--shard-gb", "0.0001"]) == 1


def test_verify_catches_codes_that_differ_from_the_codes_input(built, src, tmp_path):
    out, kw = built
    other = tmp_path / "other.safetensors"
    t = codes_tensors([b for b in dense_bases() if f"{L}.0." in b or "unembed" in b])
    k = f"{L}.0.attn.wk_dv.weight_packed"
    t[k] = t[k] ^ 1
    save_file(t, str(other))
    errs = check(out, src, **{**kw, "codes": str(other)})
    assert errs and any(k in e for e in errs)


def _edit_index(out, fn):
    p = out / "model.safetensors.index.json"
    idx = json.loads(p.read_text())
    fn(idx)
    p.write_text(json.dumps(idx))


def test_verify_catches_index_problems(built, src):
    out, kw = built
    _edit_index(out, lambda i: i["weight_map"].pop("model.llm.norm.weight"))
    assert any("model.llm.norm.weight" in e for e in check(out, src, **kw))
    _edit_index(out, lambda i: i["weight_map"].update({"model.llm.norm.weight": "model-00001-of-00099.safetensors",
                                                       "bogus.tensor": "model-00001-of-00099.safetensors"}))
    errs = check(out, src, **kw)
    assert any("bogus.tensor" in e for e in errs)


def test_verify_catches_wrong_total_size(built, src):
    out, kw = built
    _edit_index(out, lambda i: i["metadata"].update(total_size=1))
    assert any("total_size" in e for e in check(out, src, **kw))


def test_verify_catches_missing_and_stray_shards(built, src):
    out, kw = built
    shards = sorted(out.glob("model-*.safetensors"))
    (out / "model-00099-of-00099.safetensors").write_bytes(shards[0].read_bytes())
    assert any("model-00099" in e for e in check(out, src, **kw))
    (out / "model-00099-of-00099.safetensors").unlink()
    shards[1].unlink()
    assert any(shards[1].name in e for e in check(out, src, **kw))


def test_verify_catches_dtype_change_in_header(built, src):
    out, kw = built
    f, _, _ = locate(out, f"{L}.0.attn.wq_du.weight_packed")
    b = f.read_bytes()
    assert b.count(b'"U8"') > 0
    f.write_bytes(b.replace(b'"U8"', b'"I8"', 1))  # the first U8 of the header: same length, other dtype
    assert check(out, src, **kw)


def test_verify_catches_oversized_shard(built, src):
    out, kw = built
    assert any("shard" in e and "limit" in e for e in check(out, src, **{**kw, "shard_gb": 0.00002}))


def test_verify_catches_changed_aux_and_drafter(built, src):
    out, kw = built
    (out / "tokenizer.json").write_text("changed")
    (out / "dflash2" / "config.json").write_text("changed")
    errs = check(out, src, **kw)
    assert any("tokenizer.json" in e for e in errs) and any("dflash2/config.json" in e for e in errs)
    (out / "dflash2" / "model.safetensors").unlink()
    assert any("dflash2/model.safetensors" in e for e in check(out, src, **kw))


def test_verify_catches_wrong_config_marker(built, src):
    out, kw = built
    cfg = json.loads((out / "config.json").read_text())
    cfg["radiance_prequant"]["coda"] = "mxfp8"
    (out / "config.json").write_text(json.dumps(cfg))
    assert any("radiance_prequant" in e for e in check(out, src, **kw))


def test_verify_partial_build_needs_the_same_layers(src, tmp_path, codes):
    out = tmp_path / "out"
    pack(src, out, codes=str(codes), layers=[0, 2], shard_gb=0.0001)
    assert check(out, src, codes=str(codes), layers=[0, 2]) == []
    assert check(out, src, codes=str(codes)) != []  # the full expectation has layer 1 and the head


def test_layers_minus_one_selects_the_layer_less_tensors(src, tmp_path, codes):
    out = tmp_path / "out"
    P.main([str(src), str(out), "--codes", str(codes), "--layers=-1,2"])
    got = read_all(out)
    assert "model.llm.embed.weight" in got and "model.llm.unembed.weight_packed" in got
    assert f"{L}.2.attn.wq_du.weight_packed" in got and not any(n.startswith(f"{L}.0.") for n in got)

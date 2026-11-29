"""CPU tests: calib/build_bcq.py, the offline driver that turns the shipped checkpoint + the calibration Hessians
into a bcq4 artifact (no GPU, no model load: the dense weights are read straight from the safetensors file)."""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_bcq  # noqa: E402
import gptq_bcq  # noqa: E402
import radiance_inkling2_mxfp4dense as dense  # noqa: E402

K = 128
# checkpoint tensor -> rows; the loader fuses them as qkvr = [wq_du, wr_du, gate_attn, attn_sink_proj, wk_dv, wv_dv]
PARTS = {"wq_du": 32, "wr_du": 16, "gate_attn": 32, "attn_sink_proj": 8, "wk_dv": 16, "wv_dv": 16}


def fake_ckpt(tmp_path):
    g = torch.Generator().manual_seed(0)
    t = {}
    for layer in (0, 1):
        for p, n in PARTS.items():
            t[f"model.llm.layers.{layer}.attn.{p}.weight"] = (torch.randn(n, K, generator=g) * 0.05).bfloat16()
        t[f"model.llm.layers.{layer}.attn.wo_ud.weight"] = (torch.randn(K, 192, generator=g) * 0.05).bfloat16()
        t[f"model.llm.layers.{layer}.attn_norm.weight"] = torch.ones(K).bfloat16()   # not a dense projection
    t["model.llm.unembed.weight"] = (torch.randn(256, K, generator=g) * 0.05).bfloat16()
    d = tmp_path / "model"
    d.mkdir()
    save_file(t, str(d / "model-00001-of-00001.safetensors"))
    return d, t


def fake_hessians(tmp_path, weights):
    g = torch.Generator().manual_seed(1)
    out = {}
    for name, w in weights.items():
        k = w.shape[1]
        x = torch.randn(512, 8, generator=g) @ torch.randn(8, k, generator=g) + 0.1 * torch.randn(512, k, generator=g)
        out[f"{name}@0:{w.shape[0]}"] = (x.T @ x).contiguous()
    save_file(out, str(tmp_path / "hessians.safetensors"))


def test_dense_weights_use_the_models_names_and_the_loaders_qkvr_row_order(tmp_path):
    d, t = fake_ckpt(tmp_path)
    got = dict(build_bcq.dense_weights(d))
    assert sorted(got) == sorted([f"model.layers.{i}.attn.{n}.weight" for i in (0, 1) for n in ("qkvr", "wo_ud")]
                                 + ["lm_head.weight"])
    want = torch.cat([t[f"model.llm.layers.1.attn.{p}.weight"] for p in PARTS])
    assert torch.equal(got["model.layers.1.attn.qkvr.weight"], want)
    assert torch.equal(got["lm_head.weight"], t["model.llm.unembed.weight"])


def test_build_writes_an_artifact_the_loader_reads_and_a_relH_report(tmp_path):
    d, t = fake_ckpt(tmp_path)
    w = dict(build_bcq.dense_weights(d))
    fake_hessians(tmp_path, w)
    out = tmp_path / "out"
    rep = build_bcq.build(d, tmp_path / "hessians.safetensors", out, fit_blocks=4000, fit_iters=2)
    tables = torch.load(out / "bcq_tables.pt")
    assert tuple(tables.shape) == (256, 8) and torch.equal(tables[:16], gptq_bcq.ocp_rows())
    m = dense.__dict__  # the same names the loader looks up
    from safetensors import safe_open
    f = safe_open(str(out / "dense.safetensors"), framework="pt")
    assert f.metadata()["format"] == "bcq4"
    for name, ww in w.items():
        assert f.get_tensor(f"{name}.packed").shape == (ww.shape[0], ww.shape[1] // 2)
        assert f.get_tensor(f"{name}.scale").shape == (ww.shape[1] // 32, ww.shape[0])
        assert f.get_tensor(f"{name}.row_exp").shape == (ww.shape[0],)
        r = rep["per_weight"][name]
        assert 0 < r["relH_gptq"] < r["relH_rtn"], (name, r)   # GPTQ beats RTN in the calibration metric
    assert set(rep["per_class"]) == {"qkvr", "wo_ud", "lm_head"}
    assert json.loads((out / "report.json").read_text())["per_class"] == rep["per_class"]


def test_weights_without_hessians_are_left_to_the_loaders_rtn(tmp_path):
    d, _ = fake_ckpt(tmp_path)
    w = dict(build_bcq.dense_weights(d))
    fake_hessians(tmp_path, {k: v for k, v in w.items() if k != "lm_head.weight"})
    out = tmp_path / "out"
    build_bcq.build(d, tmp_path / "hessians.safetensors", out, fit_blocks=4000, fit_iters=1)
    from safetensors import safe_open
    assert "lm_head.weight.packed" not in safe_open(str(out / "dense.safetensors"), framework="pt").keys()

"""Pre-quantized coda experts (layers 20-23 stored as NVFP4 in the checkpoint), CPU only.

Detection is vLLM's own: `hf_quant_config.json` -> `model.parameter_groups[]` -> a layer is MXFP8 iff its
`model.llm.layers.N.mlp.experts.w13_weight` is listed in a group with compute_dtype "mxfp8". A checkpoint that
lists layers 20-23 under "nvfp4" (and stores them with the L0-19 tensor layout) is served as NVFP4 by the stock
model, and RADIANCE_INKLING2_CODA_FP4 (which only touches MXFP8 layers) has nothing left to do.

The model classes come from the real vLLM in the image (a subprocess, because conftest.py shadows `vllm` with a
source-tree shim); without vLLM those two tests are skipped.
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "sly" / "inkling2"))

PROBE = textwrap.dedent('''
    import json, sys, types
    try:
        import vllm.models.inkling2.nvidia.moe as moe
        from vllm.models.inkling2.quant_config import Inkling2QuantConfig
    except Exception:
        sys.exit(77)
    moe.get_tensor_model_parallel_rank = lambda: 0
    moe.get_tensor_model_parallel_world_size = lambda: 1
    moe.get_current_vllm_config_or_none = lambda: None
    moe.use_sm100_kernels = lambda: False
    cfg = types.SimpleNamespace(n_routed_experts=128, num_experts_per_tok=8, mlp_gate_softcap=1.0,
                                mlp_up_softcap=1.0, hidden_size=2304, intermediate_size=1152)
    names = lambda i: [f"model.llm.layers.{i}.mlp.experts.{w}_weight" for w in ("w13", "w2")]
    def hfq(coda):  # layers 0-19 NVFP4; the coda layers as `coda`
        return {"model": {"parameter_groups": [
            {"compute_dtype": "nvfp4", "tensors": [n for i in range(20) for n in names(i)]},
            {"compute_dtype": coda, "tensors": [n for i in range(20, 24) for n in names(i)]},
            {"compute_dtype": "bfloat16", "tensors": ["model.llm.unembed.weight"]}]}}
    out = {}
    for coda in ("nvfp4", "mxfp8"):
        q = Inkling2QuantConfig.from_config(hfq(coda))
        fmt = {i: ("mxfp8" if q.is_mxfp8_layer(i) else "nvfp4") for i in (0, 19, 20, 23)}
        specs = {}
        for i in (0, 20):
            e = moe.Inkling2Experts(cfg, fmt[i])
            specs[i] = {n: [list(p.shape), str(p.dtype)] for n, p in e.named_parameters()}
        out[coda] = {"fmt": fmt, "nvfp4": [moe.Inkling2Experts(cfg, fmt[i]).nvfp4 for i in (0, 20)], "specs": specs}
    print("PROBE" + json.dumps(out))
''')


@pytest.fixture(scope="module")
def probe():
    env = {k: v for k, v in os.environ.items() if k != "INKLING_VLLM_SRC"}
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=env)
    if r.returncode == 77:
        pytest.skip("no importable vLLM with models/inkling2")
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(next(l for l in r.stdout.splitlines() if l.startswith("PROBE"))[5:])


def test_hf_quant_config_decides_which_coda_format_the_model_builds(probe):
    assert set(probe["nvfp4"]["fmt"].values()) == {"nvfp4"}           # L20-23 listed as nvfp4
    assert probe["mxfp8"]["fmt"] == {"0": "nvfp4", "19": "nvfp4", "20": "mxfp8", "23": "mxfp8"}  # stock checkpoint
    assert probe["nvfp4"]["nvfp4"] == [True, True]


def test_prequantized_coda_experts_expect_the_tensors_of_layers_0_to_19(probe):
    spec = probe["nvfp4"]["specs"]
    assert spec["20"] == spec["0"]
    assert spec["20"] == {
        "w13_weight": [[128, 2304, 1152], "torch.uint8"],
        "w13_weight_scale": [[128, 2304, 144], "torch.float8_e4m3fn"],
        "w13_weight_amax": [[128], "torch.float32"],
        "w13_weight_outer_scale_denominator": [[1], "torch.float32"],
        "w2_weight": [[128, 2304, 576], "torch.uint8"],
        "w2_weight_scale": [[128, 2304, 72], "torch.float8_e4m3fn"],
        "w2_weight_amax": [[128], "torch.float32"],
        "w2_weight_outer_scale_denominator": [[1], "torch.float32"],
    }


def test_coda_fp4_is_a_noop_for_experts_that_are_nvfp4_already(monkeypatch):
    monkeypatch.setenv("RADIANCE_INKLING2_CODA_FP4", "1")
    import radiance_inkling2_coda_fp4 as cf

    class Experts(torch.nn.Module):
        nvfp4, rad_requant = True, True  # even when something flagged it

    e = Experts()
    e.w13_weight = torch.nn.Parameter(torch.full((2, 8, 8), 7, dtype=torch.uint8), requires_grad=False)
    before, n = e.w13_weight.data.clone(), cf._PROOF_N
    cf.requant_experts(e)
    assert torch.equal(e.w13_weight.data, before) and cf._PROOF_N == n


def test_coda_patch_marks_only_mxfp8_layers():
    src = os.environ.get("INKLING_VLLM_SRC")
    if not src or not Path(src, "models/inkling2/nvidia/model.py").exists():
        pytest.skip("INKLING_VLLM_SRC not set")
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(Path(src, "models/inkling2"), Path(d, "vllm/models/inkling2"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(os.environ, RADIANCE_PATCH_TARGET_DIR=d, PYTHONPATH=str(REPO))
        r = subprocess.run([sys.executable, str(REPO / "sly" / "patch_inkling2_coda_fp4.py")],
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        tree = ast.parse(Path(d, "vllm/models/inkling2/nvidia/model.py").read_text())
    marks = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "rad_requant" in ast.dump(n)]
    assert len(marks) == 1 and "expert_format" in ast.unparse(marks[0].test) and "mxfp8" in ast.unparse(marks[0].test)

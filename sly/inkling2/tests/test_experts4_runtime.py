"""CPU tests: runtime side of the 4-bit layer 20-23 experts (radiance_inkling2_experts4.py, RADIANCE_INKLING2_EXPERTS4=<dir>)
and its patch (sly/patch_inkling2_experts4.py).

Knob off (unset / "0") must leave both hooks inert: the checkpoint iterator is returned as is and no layer is
reported as 4-bit.
"""
import ast
import importlib
import os
import shutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch

MOD = "radiance_inkling2_experts4"
REPO = Path(__file__).resolve().parents[3]
L20 = "model.llm.layers.20.mlp.experts."
L22 = "model.llm.layers.22.mlp.experts."


def load(knob=None):
    os.environ.pop("RADIANCE_INKLING2_EXPERTS4", None)
    if knob is not None:
        os.environ["RADIANCE_INKLING2_EXPERTS4"] = str(knob)
    sys.modules.pop(MOD, None)
    return importlib.import_module(MOD)


def artifact(tmp_path, layers=(20,)):
    from safetensors.torch import save_file
    flat = {}
    for l in layers:
        for proj in ("w13", "w2"):
            b = f"model.llm.layers.{l}.mlp.experts.{proj}_"
            flat[b + "weight"] = torch.full((2, 16, 8), l, dtype=torch.uint8)
            flat[b + "weight_scale"] = torch.ones(2, 16, 1, dtype=torch.float8_e4m3fn)
            flat[b + "weight_amax"] = torch.full((2,), 0.5)
            flat[b + "weight_outer_scale_denominator"] = torch.full((1,), 2688.0)
    save_file(flat, str(tmp_path / "experts4.safetensors"), metadata={"format": "inkling2-experts-nvfp4-v1"})
    return tmp_path


def checkpoint(layers=(19, 20, 22)):
    """What the vLLM loader yields: (name, tensor) pairs; layers 20 and 22 are MXFP8 (e4m3 / e8m0)."""
    for l in layers:
        b = f"model.llm.layers.{l}.mlp.experts."
        if l >= 20:
            yield b + "w13_weight", torch.zeros(2, 16, 16, dtype=torch.float8_e4m3fn)
            yield b + "w13_weight_scale", torch.zeros(2, 16, 1, dtype=torch.uint8)
            yield b + "w2_weight", torch.zeros(2, 16, 16, dtype=torch.float8_e4m3fn)
            yield b + "w2_weight_scale", torch.zeros(2, 16, 1, dtype=torch.uint8)
        else:
            yield b + "w13_weight", torch.zeros(2, 16, 8, dtype=torch.uint8)
    yield "model.llm.embed.weight", torch.zeros(4, 4, dtype=torch.bfloat16)


def test_covers_exactly_the_layers_in_the_artifact(tmp_path):
    m = load(artifact(tmp_path, layers=(20, 21)))
    assert m.covers(L20 + "w13_weight") and m.covers("model.llm.layers.21.mlp.experts.w13_weight")
    assert not m.covers(L22 + "w13_weight") and not m.covers("model.llm.layers.0.mlp.experts.w13_weight")


def test_weights_swap_the_covered_tensors_and_add_the_nvfp4_only_ones_once(tmp_path):
    m = load(artifact(tmp_path, layers=(20,)))
    plain = dict(checkpoint())
    got = list(m.weights(iter(checkpoint())))
    names = [n for n, _ in got]
    assert len(names) == len(set(names))                                    # nothing twice
    by = dict(got)
    for proj in ("w13", "w2"):
        assert by[L20 + f"{proj}_weight"].dtype == torch.uint8             # NVFP4 codes, not MXFP8
        assert by[L20 + f"{proj}_weight_scale"].dtype == torch.float8_e4m3fn
        assert float(by[L20 + f"{proj}_weight_outer_scale_denominator"]) == 2688.0
        assert tuple(by[L20 + f"{proj}_weight_amax"].shape) == (2,)
    # layers the artifact does not hold, and everything else, pass through untouched
    for n in ("model.llm.layers.19.mlp.experts.w13_weight", L22 + "w13_weight", "model.llm.embed.weight"):
        assert torch.equal(by[n], plain[n]) and by[n].dtype == plain[n].dtype
    assert set(names) == set(plain) | {L20 + s for s in ("w13_weight_amax", "w13_weight_outer_scale_denominator",
                                                         "w2_weight_amax", "w2_weight_outer_scale_denominator")}


@pytest.mark.parametrize("knob", [None, "", "0"])
def test_knob_off_is_inert(knob, tmp_path):
    m = load(knob)
    it = iter(checkpoint())
    assert m.weights(it) is it                                              # the very same iterator
    assert not m.covers(L20 + "w13_weight")


def test_missing_artifact_fails_at_import_of_the_hook(tmp_path):
    m = load(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="EXPERTS4"):
        m.covers(L20 + "w13_weight")


def test_foreign_format_is_refused(tmp_path):
    from safetensors.torch import save_file
    save_file({"x": torch.zeros(1)}, str(tmp_path / "experts4.safetensors"), metadata={"format": "nope"})
    m = load(tmp_path)
    with pytest.raises(ValueError, match="format"):
        m.covers(L20 + "w13_weight")


# ---- the patch -----------------------------------------------------------------------------------

GFX12 = REPO / "sly" / "patch_inkling2_gfx12.py"
DENSE = REPO / "sly" / "patch_inkling2_mxfp4dense.py"
PATCH = REPO / "sly" / "patch_inkling2_experts4.py"


@pytest.fixture()
def tree(tmp_path):
    src = os.environ.get("INKLING_VLLM_SRC")
    if not src or not Path(src, "models/inkling2").exists():
        pytest.skip("INKLING_VLLM_SRC not set")
    shutil.copytree(src, tmp_path / "vllm", ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def run(script, target):
    env = dict(os.environ, RADIANCE_PATCH_TARGET_DIR=str(target), PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env)


def patched(tree):
    for s in (GFX12, DENSE):
        assert run(s, tree).returncode == 0
    r = run(PATCH, tree)
    assert r.returncode == 0, r.stdout + r.stderr
    return tree / "vllm/models/inkling2"


def method(source, cls, name):
    for c in ast.walk(ast.parse(source)):
        if isinstance(c, ast.ClassDef) and c.name == cls:
            for f in c.body:
                if isinstance(f, ast.FunctionDef) and f.name == name:
                    return ast.get_source_segment(source, f)


def test_hooks_land_and_parse(tree):
    root = patched(tree)
    qc, model = (root / "quant_config.py").read_text(), (root / "nvidia/model.py").read_text()
    ast.parse(qc), ast.parse(model)
    load_w = method(model, "Inkling2ForConditionalGeneration", "load_weights")
    assert "weights = _experts4_weights(weights)" in load_w
    # the swap happens before the first read of `weights`
    assert load_w.index("_experts4_weights(weights)") < load_w.index("for name, weight in weights")
    assert "radiance_inkling2_experts4" in method(qc, "Inkling2QuantConfig", "is_mxfp8_layer")


def test_is_mxfp8_layer_behaviour(tree):
    """Run the patched method: a covered layer is NVFP4, everything else answers as before."""
    src = method((patched(tree) / "quant_config.py").read_text(), "Inkling2QuantConfig", "is_mxfp8_layer")
    covered = {"model.llm.layers.20.mlp.experts.w13_weight"}
    stub = types.ModuleType(MOD)
    stub.covers = lambda name: name in covered
    sys.modules[MOD] = stub
    try:
        for hip, layer, want in ((True, 20, False), (True, 21, True), (True, 3, False), (False, 20, True)):
            ns = {"torch": types.SimpleNamespace(version=types.SimpleNamespace(hip="6" if hip else None))}
            exec(textwrap.dedent(src), ns)
            cfg = types.SimpleNamespace(mxfp8_weights={f"model.llm.layers.{l}.mlp.experts.w13_weight"
                                                       for l in (20, 21)})
            assert ns["is_mxfp8_layer"](cfg, layer) is want, (hip, layer)
    finally:
        sys.modules.pop(MOD, None)


def test_idempotent(tree):
    root = patched(tree)
    first = {f: (root / f).read_text() for f in ("quant_config.py", "nvidia/model.py")}
    r2 = run(PATCH, tree)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "NOOP" in r2.stdout and "  OK  " not in r2.stdout
    for f, text in first.items():
        assert (root / f).read_text() == text


def test_noop_without_inkling2(tmp_path):
    (tmp_path / "vllm").mkdir()
    r = run(PATCH, tmp_path)
    assert r.returncode == 0 and "NOOP" in r.stdout

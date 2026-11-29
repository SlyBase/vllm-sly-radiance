#!/usr/bin/env python3
"""CPU regression test: prefix-cache checkpoint steps must be declined to the
upstream Triton/FLA path, which exports the checkpoint states.

Without this, ``radiance_gdn``'s R4D chunked-prefill kernels run on a checkpoint
step and never write the checkpoint buffers, so a later prefix-cache hit samples
garbage logits (the agent/tool collapse reported in issue #282).

In lazy mode with a spec group the step is NOT declinable: the 2-column lazy
window has no state slots for the FLA checkpoint writer, so it must raise with
a message pointing at the workarounds. A checkpoint step without a spec group
declines normally.

Run:  python3 sly/tests/test_prefix_cache_checkpoint_cpu.py
"""
import os
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Other test modules put `sly/` on sys.path, where the directory sly/r4d imports as an empty
# namespace package named `r4d` and shadows the (absent on CPU) native library. Mask it so
# radiance_gdn takes its documented "no r4d" branch whatever the collection order is.
_saved_r4d = sys.modules.get("r4d")
sys.modules["r4d"] = None  # `import r4d` raises ImportError
try:
    import radiance_gdn  # noqa: E402
finally:
    if _saved_r4d is None:
        sys.modules.pop("r4d", None)
    else:
        sys.modules["r4d"] = _saved_r4d


def _stub_layer():
    """Minimal layer-shaped object that satisfies every check in ``_plan`` up to the
    prefix-cache decline, without touching any vLLM or libr4d symbol."""
    conv_w = torch.zeros(1, dtype=torch.bfloat16)
    conv_state = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
    ssm_state = torch.zeros(1, 1, 128, 128, dtype=torch.float32)  # [V, H, head_k, head_v], fp32
    return types.SimpleNamespace(
        head_k_dim=128,               # HEAD_K when r4d is not loaded
        head_v_dim=128,               # HEAD_V when r4d is not loaded
        conv_kernel_size=4,
        prefix="test",
        conv1d=types.SimpleNamespace(weight=conv_w, bias=None),
        kv_cache=[conv_state, ssm_state],
        num_v_heads=128,
        tp_size=1,
    )


def _fake_md(**over):
    kv = dict(
        checkpoint=None,
        spec_sequence_masks=None,
        num_spec_decodes=0,
        num_actual_tokens=8,
        num_prefills=1,
        num_decodes=0,
        radiance_stash_indices=None,
    )
    kv.update(over)
    return types.SimpleNamespace(**kv)


class _Patches:
    """Restore patched module globals after a test."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.originals = []

    def set(self, obj, name, value):
        self.originals.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def rollback(self):
        for obj, name, value in self.originals:
            setattr(obj, name, value)


def _patch_plan(layer, md, monkeypatch):
    """Route ``_metadata`` at the layer at test time and capture ``_fb``."""
    patches = _Patches(monkeypatch)
    patches.set(radiance_gdn, "_metadata", lambda self: md)
    patches.set(radiance_gdn, "_geometry_ok", lambda self: True)
    patches.set(radiance_gdn, "_conv_state_dim_first", lambda: False)
    calls = []
    patches.set(radiance_gdn, "_fb", lambda why: calls.append(why))
    try:
        return radiance_gdn._plan(
            layer,
            torch.zeros(1, dtype=torch.bfloat16),  # mixed_qkv
            torch.zeros(1, dtype=torch.bfloat16),  # b
            torch.zeros(1, dtype=torch.bfloat16),  # a
            None,                                  # core_attn_out
        ), calls
    finally:
        patches.rollback()


def _lazy():
    return os.environ.get("RADIANCE_GDN_LAZY", "0") == "1"


def _run(layer, md, monkeypatch):
    return _patch_plan(layer, md, monkeypatch)


def test_plan_declines_checkpoint_step(monkeypatch):
    layer = _stub_layer()
    md = _fake_md(checkpoint=object(), num_actual_tokens=8)
    plan, calls = _run(layer, md, monkeypatch)
    assert plan is None, plan
    assert calls == ["prefix-cache checkpoint step: upstream path exports the state"], calls


def test_lazy_checkpoint_step_without_spec_declines(monkeypatch):
    # Lazy + prefix caching, no spec group: decline to the stock path.
    layer = _stub_layer()
    md = _fake_md(checkpoint=object(), num_actual_tokens=8, num_prefills=1)
    monkeypatch.setattr(radiance_gdn, "LAZY", True)
    try:
        plan, calls = _run(layer, md, monkeypatch)
    finally:
        monkeypatch.setattr(radiance_gdn, "LAZY", False)
    assert plan is None, plan
    assert calls == ["prefix-cache checkpoint step: upstream path exports the state"], calls


def test_lazy_spec_checkpoint_step_raises_with_workaround(monkeypatch):
    # Lazy + prefix caching + drafter: the 2-column lazy window has no state slots
    # for FLA to write checkpoints into and no GPU has ever run that combination,
    # so the step must raise with a message pointing at the workarounds -- never
    # silently decline (the stock FLA prefill would run in a window it cannot
    # export from). The raise must happen before any cache mutation.
    layer = _stub_layer()
    layer.kv_cache[1] = torch.full((1, 1, 128, 128), 1.0, dtype=torch.float32)
    md = _fake_md(
        checkpoint=object(),
        num_actual_tokens=8,
        num_prefills=1,
        num_decodes=0,
        num_spec_decodes=1,  # drafter is on
        spec_sequence_masks=torch.zeros(1, dtype=torch.bool),
        radiance_stash_indices=torch.zeros(1, dtype=torch.int32),
    )
    monkeypatch.setattr(radiance_gdn, "LAZY", True)
    try:
        try:
            _run(layer, md, monkeypatch)
        except RuntimeError as e:
            assert "--no-enable-prefix-caching" in str(e), e
            assert "RADIANCE_GDN_LAZY=0" in str(e), e
        else:
            raise AssertionError("checkpoint step with a spec group must raise in lazy mode")
    finally:
        monkeypatch.setattr(radiance_gdn, "LAZY", False)
    # no state mutation may happen before the raise (no stash invalidation)
    assert torch.all(layer.kv_cache[1] == 1.0), "lazy+spec checkpoint raise must not mutate the state"


if __name__ == "__main__":
    class _Mono:
        def setattr(self, obj, name, value):
            setattr(obj, name, value)

        def setenv(self, key, value):
            os.environ[key] = value

        def delenv(self, key, raising=True):
            os.environ.pop(key, None)

    mono = _Mono()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(mono)
            print("PASS", name)

"""radiance_entrypoint.sh: a DFlash2 drafter shipped inside the checkpoint (<model>/dflash2/config.json).

`--speculative-config` with method dflash and NO "model" (or "model" == the target itself) drafts with that
subfolder; anything else is passed through byte for byte. CPU only, fake `vllm` on PATH (see
test_entrypoint_defaults.py).
"""
import json

import pytest

from test_entrypoint_defaults import serve  # noqa: F401  (fixture)


@pytest.fixture()
def ckpt(tmp_path):
    d = tmp_path / "swift"
    (d / "dflash2").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": "inkling2_loop", "architectures": ["Inkling2LoopForConditionalGeneration"]}))
    (d / "dflash2" / "config.json").write_text("{}")
    return d


def spec_of(env, form):
    a = env["_ARGS"]
    if form == "equals":
        return next(x.split("=", 1)[1] for x in a if x.startswith("--speculative-config="))
    return a[a.index("--speculative-config") + 1]


def args(ckpt, cfg, form, model_form="flag"):
    spec = ["--speculative-config", cfg] if form == "split" else [f"--speculative-config={cfg}"]
    return ([str(ckpt)] if model_form == "positional" else ["--model", str(ckpt)]) + spec + ["--max-model-len", "65536"]


@pytest.mark.parametrize("form", ["split", "equals"])
@pytest.mark.parametrize("model_form", ["flag", "positional"])
@pytest.mark.parametrize("cfg", [
    {"method": "dflash", "num_speculative_tokens": 7},
    {"method": "DFlash", "num_speculative_tokens": 7},
    {"method": "dflash", "model": None, "num_speculative_tokens": 7},
])
def test_dflash_without_a_model_uses_the_checkpoints_dflash2_folder(serve, ckpt, cfg, form, model_form):
    env = serve(args(ckpt, json.dumps(cfg), form, model_form))
    got = json.loads(spec_of(env, form))
    assert got["model"] == f"{ckpt}/dflash2"
    assert {k: v for k, v in got.items() if k != "model"} == {k: v for k, v in cfg.items() if k != "model"}
    assert env["_ARGS"].count("--max-model-len") == 1 and "65536" in env["_ARGS"]  # other args survive


@pytest.mark.parametrize("own", ["{ckpt}", "{ckpt}/", "{ckpt}/../swift"])
def test_dflash_whose_model_is_the_target_uses_the_folder_too(serve, ckpt, own):
    cfg = {"method": "dflash", "model": own.format(ckpt=ckpt), "num_speculative_tokens": 7}
    got = json.loads(spec_of(serve(args(ckpt, json.dumps(cfg), "split")), "split"))
    assert got["model"] == f"{ckpt}/dflash2"


@pytest.mark.parametrize("form", ["split", "equals"])
def test_an_explicit_other_drafter_is_left_alone(serve, ckpt, form):
    raw = '{"method": "dflash",  "model": "/m/other-drafter", "num_speculative_tokens": 7}'
    assert spec_of(serve(args(ckpt, raw, form)), form) == raw


@pytest.mark.parametrize("raw", ['{"method": "dspark", "num_speculative_tokens": 7}', '{"method":"mtp"}', "{not json"])
def test_other_methods_and_garbage_pass_through_byte_for_byte(serve, ckpt, raw):
    assert spec_of(serve(args(ckpt, raw, "split")), "split") == raw


def test_without_the_folder_nothing_changes(serve, tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    raw = '{"method": "dflash", "num_speculative_tokens": 7}'
    assert spec_of(serve(args(d, raw, "split")), "split") == raw


def test_a_hub_id_target_is_not_probed(serve):
    raw = '{"method": "dflash", "num_speculative_tokens": 7}'
    env = serve(["--model", "thinkingmachines/Inkling-2-Mini", "--speculative-config", raw])
    assert spec_of(env, "split") == raw

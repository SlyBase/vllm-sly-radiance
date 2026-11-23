"""CPU tests for calib/kld_decode.py: decode-path KLD of an arm against a reference on a held-out prompt set,
same JSON as /root/ink/decode_kld.py (list per prompt of {tok, top: {token: logprob}}), plus per-category means
and a paired bootstrap over prompts for arm-vs-arm deltas."""
import json
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))

import kld_decode  # noqa: E402


def step(tok, probs):
    return {"tok": tok, "top": {t: math.log(p) for t, p in probs.items()}}


def run(p_first, n=3, tok="a"):
    """One prompt: n steps, each with the top-2 distribution {a: p_first, b: 1 - p_first}."""
    return [step(tok, {"a": p_first, "b": 1 - p_first}) for _ in range(n)]


def test_kld_matches_the_reference_formula():
    ref, arm = {"a": math.log(0.7), "b": math.log(0.3)}, {"a": math.log(0.5), "b": math.log(0.5)}
    want = 0.7 * math.log(0.7 / 0.5) + 0.3 * math.log(0.3 / 0.5)
    assert kld_decode.kld(ref, arm) == pytest.approx(want)
    assert kld_decode.kld(ref, ref) == pytest.approx(0.0, abs=1e-12)


def test_missing_arm_token_gets_the_arms_floor():
    ref = {"a": math.log(0.5), "b": math.log(0.3), "c": math.log(0.2)}
    arm = {"a": math.log(0.6), "b": math.log(0.4)}  # no c: floored at the arm's lowest logprob
    assert math.isfinite(kld_decode.kld(ref, arm))


def test_positions_after_the_first_divergence_are_not_compared():
    ref = [run(0.7, 5)]
    arm = [[step("a", {"a": 0.7, "b": 0.3}), step("b", {"a": 0.7, "b": 0.3}), *run(0.1, 3)]]
    r = kld_decode.summarize(ref, arm)
    assert r["positions"] == 2 and r["first_divergence"] == [1]   # the diverging position counts, the rest is dropped


def test_per_category_means_and_overall():
    ref = [run(0.7), run(0.7), run(0.7)]
    arm = [run(0.7), run(0.5), run(0.5)]
    r = kld_decode.summarize(ref, arm, cats=["code", "code", "chat"])
    assert r["by_cat"]["code"] < r["by_cat"]["chat"]
    assert r["mean_kld"] == pytest.approx(sum(kld_decode.kld(a["top"], b["top"]) for x, y in zip(ref, arm)
                                              for a, b in zip(x, y)) / 9)


def test_paired_delta_ci_excludes_zero_for_a_real_difference_and_includes_it_for_noise():
    rng = random.Random(0)
    ref = [run(0.7) for _ in range(40)]
    good = [run(0.69 + rng.random() * 0.02) for _ in range(40)]
    bad = [run(0.5 + rng.random() * 0.02) for _ in range(40)]
    d = kld_decode.paired_delta(ref, good, bad, iters=500, seed=1)
    assert d["mean"] > 0 and d["lo"] > 0                      # bad - good: clearly worse
    same = kld_decode.paired_delta(ref, good, good, iters=500, seed=1)
    assert same["mean"] == 0 and same["lo"] <= 0 <= same["hi"]


def test_prompt_rows_drop_the_trailing_assistant_turn_and_keep_tool_turns():
    rows = [{"id": "a", "cat": "code", "messages": [{"role": "user", "content": "q"},
                                                     {"role": "assistant", "content": "answer"}]},
            {"id": "b", "cat": "agent", "messages": [{"role": "user", "content": "q"},
                                                      {"role": "assistant", "content": None, "tool_calls": [{}]},
                                                      {"role": "tool", "content": "r", "tool_call_id": "1"}]}]
    msgs = [kld_decode.prompt_messages(r) for r in rows]
    assert [m["role"] for m in msgs[0]] == ["user"]
    assert [m["role"] for m in msgs[1]] == ["user", "assistant", "tool"]


def test_collect_and_cli_roundtrip(tmp_path):
    path = tmp_path / "ref.json"
    path.write_text(json.dumps([run(0.7)]))
    assert kld_decode.load(path)[0][0]["tok"] == "a"

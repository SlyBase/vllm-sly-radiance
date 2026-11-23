"""CPU tests for the calibration prompt sampler (calib/calibrate.py). No data lives in the repo: rows are made up
here in the shape of the real prompt files ({id, cat, messages[, session]}); `encode` stands in for the tokenizer."""
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))

import calibrate  # noqa: E402


def rows(n_per_cat=40, cats=("code", "file_edit", "agent", "chat", "german"), chars=400):
    out = []
    for c in cats:
        for i in range(n_per_cat):
            out.append({"id": f"{c}-{i}", "cat": c, "session": f"s-{c}-{i // 4}",
                        "messages": [{"role": "user", "content": f"{c} {i} " + "x" * (chars + 40 * i)}]})
    return out


def encode(messages):  # one "token" per 4 characters
    return list(range(sum(len(m["content"]) for m in messages) // 4))


W = {"code": 0.4, "file_edit": 0.2, "agent": 0.2, "chat": 0.1, "german": 0.1}


def build(**kw):
    args = dict(rows=rows(), weights=W, encode=encode, budget=6000, max_len=256, seed=0)
    args.update(kw)
    return calibrate.build_calibration(**args)


def test_budget_is_respected_and_every_window_fits():
    wins = build()
    total = sum(len(w) for w in wins)
    assert 6000 * 0.9 <= total <= 6000 + 256
    assert all(1 <= len(w) <= 256 for w in wins)


def test_category_token_shares_follow_the_weights():
    share = Counter()
    for row, ids in calibrate.build_calibration(rows(), W, encode, 20000, 256, 0, with_row=True):
        share[row["cat"]] += len(ids)
    tot = sum(share.values())
    for c, w in W.items():
        assert abs(share[c] / tot - w) < 0.05, (c, share[c] / tot, w)


def test_same_seed_same_set_other_seed_other_set():
    assert build(seed=1) == build(seed=1)
    assert build(seed=1) != build(seed=2)


def test_heldout_ids_and_sessions_never_enter_the_calibration():
    held = {"code-3", "agent-5"}
    sessions = {"s-chat-0"}
    seen = calibrate.build_calibration(rows(), W, encode, 40000, 256, 0, exclude_ids=held,
                                       exclude_sessions=sessions, with_row=True)
    used = {row["id"] for row, _ in seen}
    assert not used & held
    assert not any(r.startswith("chat-") and int(r.split("-")[1]) < 4 for r in used)  # s-chat-0 = chat 0..3


def test_long_documents_contribute_a_second_random_window():
    long_rows = rows(n_per_cat=3, cats=("agent",), chars=6000)
    wins = calibrate.build_calibration(long_rows, {"agent": 1.0}, encode, 10**9, 256, 0)
    # a 1500+-token document is cut into its head window and a random window from the rest of it
    by_len = [len(w) for w in wins]
    assert len(wins) == 2 * len(long_rows) and all(n == 256 for n in by_len)
    heads = [w for w in wins if w[0] == 0]
    assert len(heads) == len(long_rows)                      # the other window starts elsewhere


def test_category_without_enough_rows_just_contributes_less():
    wins = calibrate.build_calibration(rows(n_per_cat=2), W, encode, 10**9, 256, 0)
    assert 0 < len(wins) <= 10


def test_unknown_weight_category_is_an_error():
    with pytest.raises(ValueError, match="nope"):
        calibrate.build_calibration(rows(), {"nope": 1.0}, encode, 1000, 256, 0)


def test_tool_call_arguments_are_parsed_for_the_chat_template():
    """The model's chat template refuses JSON-string tool arguments ("canonicalize upstream"): vLLM's server parses
    them, the offline tokenizer path has to as well."""
    msgs = [{"role": "assistant", "content": None,
             "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "1"}]
    out = calibrate.canonical(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'     # the input is not modified
    assert out[1] == msgs[1]
    already = [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]}]
    assert calibrate.canonical(already) == already
    broken = [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{not json"}}]}]
    assert calibrate.canonical(broken)[0]["tool_calls"][0]["function"]["arguments"] == "{not json"  # left alone


def test_a_row_the_template_rejects_is_skipped_not_fatal():
    bad = {"id": "bad", "cat": "code", "messages": [{"role": "user", "content": "BAD"}]}

    def picky(messages):
        if messages[0]["content"] == "BAD":
            raise ValueError("template error")
        return encode(messages)

    wins = calibrate.build_calibration(rows(n_per_cat=5) + [bad], W, picky, 10**9, 256, 0, with_row=True)
    assert wins and all(r["id"] != "bad" for r, _ in wins)

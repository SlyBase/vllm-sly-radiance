"""CPU test for calib/run/report.py: one markdown summary of the ink-gptq arms (KLD, paired deltas, speed,
acceptance) from the files the window scripts leave in <dir>/<arm>/."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calib" / "run"))

import report  # noqa: E402


def steps(p, n=4, tok="a"):
    return [{"tok": tok, "top": {"a": math.log(p), "b": math.log(1 - p)}} for _ in range(n)]


def bb(tps_code, tpu_code):
    mk = lambda t, u: [{"ok": True, "decode_tps": t, "tokens_per_update": u}] * 3  # noqa: E731
    return {"single_stream": {c: mk(tps_code if c == "code" else 100.0, tpu_code if c == "code" else 2.0)
                              for c in ("code", "reasoning", "prose", "json", "file_edit", "summarization")}}


def arm(d: Path, name, p, tps, tpu, starts=(1, 2)):
    (d / name).mkdir()
    (d / name / "kld-held.json").write_text(json.dumps([steps(p) for _ in range(6)]))
    (d / name / "kld8.json").write_text(json.dumps([steps(p) for _ in range(2)]))
    for s in starts:
        (d / name / f"bb-{s}.json").write_text(json.dumps(bb(tps, tpu)))


def test_report_tables(tmp_path):
    arm(tmp_path, "ref", 0.7, 0, 0, starts=())
    arm(tmp_path, "rtn", 0.6, 150.0, 3.0)
    arm(tmp_path, "gptq", 0.68, 151.0, 3.1)
    (tmp_path / "heldout.jsonl").write_text("\n".join(json.dumps({"id": i, "cat": "code" if i < 3 else "chat",
                                                                  "messages": []}) for i in range(6)))
    text = report.render(tmp_path, tmp_path / "heldout.jsonl")
    assert "| rtn |" in text and "| gptq |" in text
    rtn_line = next(l for l in text.splitlines() if l.startswith("| rtn |") and "held-out" in l)
    gptq_line = next(l for l in text.splitlines() if l.startswith("| gptq |") and "held-out" in l)
    mean = lambda l: float(l.split("|")[4])  # noqa: E731
    assert mean(gptq_line) < mean(rtn_line)                         # the closer arm has the lower KLD
    assert "gptq - rtn" in text                                      # paired delta against the control
    assert "151.0" in text and "3.10" in text                         # speed and tokens per update by arm
    assert "ref" not in [l.split("|")[1].strip() for l in text.splitlines() if "speed" in l]  # no speed row for ref

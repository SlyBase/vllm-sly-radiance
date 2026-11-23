"""Markdown summary of the ink-gptq arms: python report.py <dir> <heldout-eval.jsonl>

<dir>/<arm>/{kld8.json, kld-held.json, bb-<start>.json} as the window scripts leave them; arm `ref` (bf16, no knob)
is the KLD reference. KLD: decode path, positions up to the first token divergence; paired deltas (per-prompt means,
bootstrap over prompts) of every arm against the control `rtn`. Speed: BetterBench decode medians per start and
the DSpark acceptance as tokens per update (accepted drafts + 1 per verify step), prod category weights.
"""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kld_decode  # noqa: E402

W = {"code": .3, "reasoning": .2, "prose": .15, "json": .15, "file_edit": .1, "summarization": .1}
ARMS = ("rtn", "gptq", "gptq-e4")


def bb_stats(path):
    d = json.load(open(path))["single_stream"]
    tps = {k: st.median([r["decode_tps"] for r in v if r.get("ok")] or [0]) for k, v in d.items()}
    tpu = {k: st.median([r["tokens_per_update"] for r in v if r.get("ok")] or [0]) for k, v in d.items()}
    return tps, tpu


def render(d: Path, heldout) -> str:
    d = Path(d)
    cats = [r["cat"] for r in kld_decode.read_rows(heldout)]
    out = ["| arm | set | positions | mean KLD | median | p99 | top-1 |", "|---|---|---:|---:|---:|---:|---:|"]
    runs = {}
    for name, f, label, c in (("kld-held.json", "kld-held", "held-out", cats), ("kld8.json", "kld8", "8 prompts", None)):
        ref = d / "ref" / name
        if not ref.exists():
            continue
        r = kld_decode.load(ref)
        for arm in ARMS:
            if (d / arm / name).exists():
                a = kld_decode.load(d / arm / name)
                runs[(label, arm)] = (r, a)
                s = kld_decode.summarize(r, a, c)
                out.append(f"| {arm} | {label} | {s['positions']} | {s['mean_kld']:.5f} | {s['median_kld']:.5f} | "
                           f"{s['p99_kld']:.4f} | {s['top1'] * 100:.1f} % |")
    out += ["", "| paired delta (mean per-prompt KLD) | set | prompts | delta | 95 % CI |", "|---|---|---:|---:|---|"]
    for (label, arm), (r, a) in runs.items():
        if arm == "rtn" or (label, "rtn") not in runs:
            continue
        base = runs[(label, "rtn")][1]
        p = kld_decode.paired_delta(r, base, a)
        out.append(f"| {arm} - rtn | {label} | {p['prompts']} | {p['mean']:+.5f} | [{p['lo']:+.5f}, {p['hi']:+.5f}] |")
    out += ["", "| arm | speed (BetterBench decode) | weighted tok/s | code tok/s | weighted tok/update | code tok/update |",
            "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for f in sorted((d / arm).glob("bb-*.json")):
            tps, tpu = bb_stats(f)
            out.append(f"| {arm} | start {f.stem.split('-')[1]} | {sum(W[k] * tps.get(k, 0) for k in W):.1f} | "
                       f"{tps.get('code', 0):.1f} | {sum(W[k] * tpu.get(k, 0) for k in W):.2f} | {tpu.get('code', 0):.2f} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(render(Path(sys.argv[1]), sys.argv[2]))

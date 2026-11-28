#!/usr/bin/env python3
"""Tables from out/<arm>/{pfx,conc,ctx,mia}.json. usage: summarize.py OUT_DIR ARM [ARM...]"""
import json, os, sys

out, arms = sys.argv[1], sys.argv[2:]


def load(arm, name):
    p = os.path.join(out, arm, name)
    return json.load(open(p)) if os.path.exists(p) else None


def row(title, vals):
    print("| " + title + " | " + " | ".join(vals) + " |")


def table(title, head, rows):
    print(f"\n**{title}**\n\n| | " + " | ".join(head) + " |\n|---|" + "---|" * len(head))
    for t, vals in rows:
        row(t, vals)


pf = {a: load(a, "pfx.json") for a in arms}
depths = sorted({r["depth"] for a in arms if pf[a] for r in pf[a]["results"]})
table("cold prefill TTFT s (pp tok/s)", [str(d) for d in depths],
      [(a, [next((f"{r['ttft_s']:.2f} ({r['pp_tps']:.0f})" for r in pf[a]["results"] if r["depth"] == d), "-") for d in depths])
       for a in arms if pf[a]])
cc = {a: load(a, "conc.json") for a in arms}
table("concurrency agg tok/s (median of reps) / median stream tok/s", ["c1", "c2", "c4", "c8"],
      [(a, [f"{r['agg_tok_s']:.0f} / {r['median_stream_tok_s']:.0f}" for r in cc[a]]) for a in arms if cc[a]])
cx = {a: load(a, "ctx.json") for a in arms}
table("ctx decode tok/s (steps/s, AL)", ["8k", "64k", "150k"],
      [(a, [f"{r['tok_s']} ({r['steps_s']}, {r['AL']})" for r in cx[a]]) for a in arms if cx[a]])
mi = {a: load(a, "mia.json") for a in arms}
table("MIA decode tok/s", ["prose", "code"],
      [(a, [str(next(j["median_decode_tps"] for j in mi[a]["jobs"] if j["type"] == t)) for t in ("prose", "code")]) for a in arms if mi[a]])

# multi-prompt decode at depth and the quality gates
import re
cm = {a: load(a, "ctxm.json") for a in arms}
table("multi-prompt decode tok/s (steps/s, mean AL), 3 prompts per depth", ["64k", "150k"],
      [(a, [f"{r['tok_s']} ({r['steps_s']}, {r['AL']})" for r in cm[a]]) for a in arms if cm[a]])


def gsm(arm):
    p = os.path.join(out, arm, "gsm660.txt")
    if not os.path.exists(p):
        return "-"
    m = re.search(r"flexible-extract\s*\|\s*0\|exact_match\|.\s*\|\s*([0-9.]+)\|±\s*\|\s*([0-9.]+)", open(p, errors="ignore").read())
    return f"{m.group(1)} ± {m.group(2)}" if m else "?"


def lc(arm, n):
    d = load(arm, f"lc{n}.json")
    if not d:
        return "-"
    res = d["res"]
    return f"{sum(1 for x in res if x['ok'])}/{len(res)}"


table("quality gates (greedy)", ["GSM8K-660 flexible", "lc64 exact", "lc150 exact"],
      [(a, [gsm(a), lc(a, 64), lc(a, 150)]) for a in arms])

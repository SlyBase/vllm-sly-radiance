#!/usr/bin/env python3
"""Cold prefills with clock marks for analyze_prefill_trace.py. usage: profmark.py URL MODEL PROMPTS.json MARKS.json DEPTH"""
import json, sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import pfx

url, model, prompts, out, depth = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4], sys.argv[5]


def mark():
    return {"mono_ns": time.monotonic_ns(), "boot_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME), "wall": time.time()}


for d in ("2000", "8000"):  # unmarked: first-call JIT
    pfx.one(url, model, prompts[d])
wins = []
for rep in range(2):
    a = mark(); r = pfx.one(url, model, prompts[depth]); b = mark()
    print("REQ", depth, rep, r, flush=True)
    wins.append({"name": f"pp{depth}_r{rep}", "ctx": int(depth), "start": a, "end": b, "ttft_s": r["ttft_s"],
                 "prompt_tokens": r["prompt_tokens"]})
json.dump({"windows": wins}, open(out, "w"), indent=1)

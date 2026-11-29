#!/usr/bin/env python3
"""Decode speed at depth over SEVERAL different prompts (ctxbench uses one prompt per depth, and a different summation
order flips its acceptance length either way). Each prompt: own nonce, own question, cold prefill, 300 forced tokens, greedy.
usage: ctxm.py URL OUT.json MODEL PROMPTS.json [--depths 64000,150000] [--n 3]"""
import argparse, json, statistics as S, sys, time, urllib.request as U
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import pfx

QS = ["explain how a hash table handles collisions", "describe how a B-tree keeps itself balanced",
      "explain how garbage collection finds unreachable objects", "describe how TCP congestion control reacts to loss"]


def question(i):
    return f"\n\nTask: {QS[i % len(QS)]} in about 300 words."


def accept_length(drafts, accepted):
    return round(1 + accepted / drafts, 3) if drafts else None


def summarize(rows):
    return {"tok_s": S.median(r["tok_s"] for r in rows), "steps_s": S.median(r["steps_s"] for r in rows),
            "AL": round(S.mean(r["AL"] for r in rows), 3)}


def spec(url):
    return pfx.counter(url, "vllm:spec_decode_num_drafts_total"), pfx.counter(url, "vllm:spec_decode_num_accepted_tokens_total")


def one(url, model, body, i):
    text = pfx.nonce() + "\n\n" + body + question(i)
    b = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 300, "min_tokens": 300,
         "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    d0, a0 = spec(url); tf = tl = None; n = 0
    for raw in pfx.post(url, "/v1/chat/completions", b):
        l = raw.decode().strip()
        if not l.startswith("data: {"):
            continue
        j = json.loads(l[6:])
        if j.get("usage"):
            n = j["usage"]["completion_tokens"]
        ch = (j.get("choices") or [None])[0]
        if ch and any(v for k, v in (ch.get("delta") or {}).items() if k != "role"):
            now = time.perf_counter(); tf = tf or now; tl = now
    d1, a1 = spec(url)
    return {"tok_s": round((n - 1) / (tl - tf), 1), "steps_s": round((d1 - d0) / (tl - tf), 1), "AL": accept_length(d1 - d0, a1 - a0)}


def main():
    a = argparse.ArgumentParser(); a.add_argument("url"); a.add_argument("out"); a.add_argument("model"); a.add_argument("prompts")
    a.add_argument("--depths", default="64000,150000"); a.add_argument("--n", type=int, default=3); o = a.parse_args()
    P = json.load(open(o.prompts)); res = []
    for d in o.depths.split(","):
        rows = [one(o.url.rstrip("/"), o.model, P[d], i) for i in range(o.n)]
        r = {"depth": int(d), "runs": rows, **summarize(rows)}; print(json.dumps(r), flush=True); res.append(r)
    json.dump(res, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()

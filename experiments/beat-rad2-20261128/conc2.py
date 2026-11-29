#!/usr/bin/env python3
"""Concurrency c1/c2/c4/c8: 400 forced tokens per stream, a different prompt per stream and repetition.
usage: conc2.py URL OUT.json MODEL [--reps 3]; one uncounted warm-up rep per level (prompt rep -1)."""
import argparse, json, statistics as S, sys, time, urllib.request as U
from concurrent.futures import ThreadPoolExecutor

TASKS = ["an LRU cache", "a rate limiter", "a trie", "a priority queue", "an event bus", "a retry decorator",
         "a ring buffer", "a bloom filter"]


def prompt(rep, i):
    return f"[run {rep}.{i}] Write a Python class implementing {TASKS[i % len(TASKS)]}. Explain your design choices as you go."


def body(model, text, n):  # same sampling as the mia decode probe
    return {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": n, "min_tokens": n,
            "ignore_eos": True, "stop": [], "temperature": 0.7, "top_p": 1, "top_k": 20, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True, "thinking": True, "thinking_mode": "enabled"}}


def stream(url, b):
    t0 = time.perf_counter(); tf = tl = None; usage = {}; chunks = 0
    req = U.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    with U.urlopen(req, timeout=600) as r:
        for raw in r:
            l = raw.decode("utf-8", "replace").strip()
            if not l.startswith("data: {"):
                continue
            j = json.loads(l[6:])
            if isinstance(j.get("usage"), dict):
                usage = j["usage"]
            d = ((j.get("choices") or [{}])[0].get("delta")) or {}
            if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                now = time.perf_counter(); tf = tf or now; tl = now; chunks += 1
    ct = usage.get("completion_tokens") or chunks
    ms = (tl - tf) * 1000 if tf and tl and tl > tf else 0
    return {"completion_tokens": ct, "decode_tps": round((ct - 1) / ms * 1000, 2) if ms and ct > 1 else 0}


def rep_stats(res, wall):
    ok = [r for r in res if r.get("completion_tokens")]
    return {"agg_tok_s": round(sum(r["completion_tokens"] for r in ok) / wall, 1), "wall_s": round(wall, 2),
            "stream_tok_s": [r["decode_tps"] for r in ok], "streams_ok": len(ok)}


def summarize(reps):
    return {"agg_tok_s": S.median(r["agg_tok_s"] for r in reps),
            "median_stream_tok_s": S.median(x for r in reps for x in r["stream_tok_s"]),
            "agg_range": [min(r["agg_tok_s"] for r in reps), max(r["agg_tok_s"] for r in reps)]}


def pair_ratio(a, b):
    """b/a per repetition: the same rep index is the same prompt, so the pair compares like with like."""
    return [round(y["agg_tok_s"] / x["agg_tok_s"], 3) for x, y in zip(a, b)]


def run_level(url, model, c, rep):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as ex:
        res = list(ex.map(lambda i: stream(url, body(model, prompt(rep, i), 400)), range(c)))
    return rep_stats(res, time.perf_counter() - t0)


def main():
    a = argparse.ArgumentParser(); a.add_argument("url"); a.add_argument("out"); a.add_argument("model")
    a.add_argument("--reps", type=int, default=3); a.add_argument("--levels", default="1,2,4,8"); o = a.parse_args(); url = o.url.rstrip("/")
    stream(url, {**body(o.model, "Say hi.", 32), "min_tokens": 1, "ignore_eos": False})  # warm-up
    rows = []
    for c in map(int, o.levels.split(",")):
        run_level(url, o.model, c, -1)  # uncounted warm-up: first use of a batch shape can JIT / run eager
        reps = []
        for rep in range(o.reps):
            time.sleep(2); reps.append(run_level(url, o.model, c, rep))
        row = {"c": c, "reps": reps, **summarize(reps)}
        print(json.dumps({k: v for k, v in row.items() if k != "reps"}), flush=True); rows.append(row)
    json.dump(rows, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()

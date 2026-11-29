#!/usr/bin/env python3
"""Cold-prefill TTFT per depth. Every request starts with its own random nonce, so no prefix-cache hit is
possible (first KV block differs). Depth texts are disjoint slices (no 8k inside 64k inside 150k).
usage: pfx.py URL OUT.json MODEL [--prompts P.json] [--depths 2000,8000,...] [--runs 2]
P.json (depth -> text) is built from the server's /tokenize when missing, so both engines get identical text."""
import argparse, glob, json, os, random, statistics as S, sys, time, urllib.request as U

Q = "\n\nTask: explain in about 300 words how a hash table handles collisions."
DEPTHS = (2000, 8000, 32000, 64000, 150000)


def nonce():
    r = random.SystemRandom()
    return " ".join("".join(r.choices("abcdefghijklmnopqrstuvwxyz", k=r.randint(4, 9))) for _ in range(32))


def make_prompt(body):
    return nonce() + "\n\n" + body + Q


def slice_text(src, idx, n):
    """Depth i starts after the slice of depth i-1: slices never nest."""
    start = (idx * len(src)) // 6
    return src[start:start + n]


def is_first_token(j):
    ch = (j.get("choices") or [None])[0]
    if not ch:
        return False
    d = ch.get("delta") or {}
    return bool(ch.get("finish_reason")) or any(v for k, v in d.items() if k != "role")


def summarize(rows):
    t = S.median(r["ttft_s"] for r in rows)
    return {"ttft_s": round(t, 3), "pp_tps": round(S.median(r["prompt_tokens"] for r in rows) / t, 1)}


def post(url, path, d, timeout=1800):
    return U.urlopen(U.Request(url + path, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=timeout)


def count(url, model, text):
    return json.load(post(url, "/tokenize", {"model": model, "prompt": text}))["count"]


def build_prompts(url, model, depths):
    src = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))[:6000])
    out = {}
    for i, n in enumerate(depths):
        lo, hi = 0, min(len(src) - (i * len(src)) // 6, int(n * 6))
        base = slice_text(src, i, hi)
        while hi - lo > 500:  # binary search chars for n tokens (nonce adds ~100 tokens, ignored)
            mid = (lo + hi) // 2
            c = count(url, model, base[:mid] + Q)
            lo, hi = (mid, hi) if c < n else (lo, mid)
        out[str(n)] = base[:lo]
    return out


def counter(url, name):
    t = 0.0
    for l in U.urlopen(url + "/metrics", timeout=10).read().decode().splitlines():
        if l.startswith(name) and not l.startswith("#"):
            t += float(l.rsplit(" ", 1)[1])
    return t


def one(url, model, body):
    b = {"model": model, "messages": [{"role": "user", "content": make_prompt(body)}], "max_tokens": 1,
         "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); tf = None; pt = None
    for raw in post(url, "/v1/chat/completions", b):
        l = raw.decode().strip()
        if not l.startswith("data: {"):
            continue
        j = json.loads(l[6:])
        if j.get("usage"):
            pt = j["usage"]["prompt_tokens"]
        if tf is None and is_first_token(j):
            tf = time.perf_counter()
    return {"ttft_s": round(tf - t0, 3), "prompt_tokens": pt}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("url"); a.add_argument("out"); a.add_argument("model")
    a.add_argument("--prompts"); a.add_argument("--runs", type=int, default=2)
    a.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    a.add_argument("--vllm-metrics", action="store_true", help="assert prefix_cache_hits delta == 0")
    o = a.parse_args(); url = o.url.rstrip("/"); depths = [int(x) for x in o.depths.split(",")]
    if o.prompts and os.path.exists(o.prompts):
        P = json.load(open(o.prompts))
    else:
        P = build_prompts(url, o.model, DEPTHS)
        if o.prompts:
            json.dump(P, open(o.prompts, "w"))
    hit = "vllm:prefix_cache_hits_total"
    h0 = counter(url, hit) if o.vllm_metrics else None
    res = []
    for n in depths:
        body = P[str(n)]
        one(url, o.model, body)  # warm-up, own nonce
        rows = [one(url, o.model, body) for _ in range(o.runs)]
        r = {"depth": n, "runs": rows, **summarize(rows)}
        print(json.dumps(r), flush=True); res.append(r)
    out = {"results": res}
    if o.vllm_metrics:
        out["prefix_cache_hits_delta"] = counter(url, hit) - h0
        print("prefix_cache_hits_delta", out["prefix_cache_hits_delta"], flush=True)
    json.dump(out, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Decode-path KLD of Inkling-2-Mini arms on a held-out prompt set (same JSON as /root/ink/decode_kld.py).

  collect OUT.json [--url http://127.0.0.1:8001] [--data heldout-eval.jsonl] [--max-tokens 256]
      greedy decode of every held-out prompt on a running server, top-20 logprobs per generated token
  compare REF.json ARM.json [ARM2.json ...] [--data heldout-eval.jsonl]
      per arm: positions, mean / median / p99 KLD, top-1, mean KLD per category; every further arm also as a paired
      delta against the first one (per-prompt mean KLD, bootstrap over prompts)

KLD is over the reference's top-20 (renormalised on both sides, a token the arm does not list gets the arm's lowest
logprob). Positions after the first token divergence are not compared (the contexts differ): the diverging position
itself counts. Decode path, not prompt_logprobs: it runs the M <= 16 GEMV kernels the speed numbers use.
"""
import argparse
import json
import math
import random
import sys
import urllib.request


def kld(ref: dict, arm: dict) -> float:
    keys = list(ref)
    floor = min(arm.values())
    p = [math.exp(ref[k]) for k in keys]
    q = [math.exp(arm.get(k, floor)) for k in keys]
    sp, sq = sum(p), sum(q)
    return sum(pi / sp * math.log((pi / sp) / (qi / sq)) for pi, qi in zip(p, q))


def prompt_klds(ref_run, arm_run):
    """KLD per compared position of one prompt, and the index of the first token divergence (len if none)."""
    ks, div = [], len(ref_run)
    for i, (x, y) in enumerate(zip(ref_run, arm_run)):
        ks.append(kld(x["top"], y["top"]))
        if x["tok"] != y["tok"]:
            div = i
            break
    return ks, div


def summarize(ref, arm, cats=None) -> dict:
    allk, top1, div, per_cat = [], 0, [], {}
    for i, (r, a) in enumerate(zip(ref, arm)):
        ks, d = prompt_klds(r, a)
        allk += ks
        top1 += sum(x["tok"] == y["tok"] for x, y in zip(r, a[:len(ks)]))
        div.append(d)
        if cats is not None and ks:
            per_cat.setdefault(cats[i], []).extend(ks)
    s = sorted(allk)
    out = {"positions": len(allk), "mean_kld": sum(allk) / len(allk), "median_kld": s[len(s) // 2],
           "p99_kld": s[int(len(s) * 0.99)], "top1": top1 / len(allk), "first_divergence": div}
    if cats is not None:
        out["by_cat"] = {c: sum(v) / len(v) for c, v in sorted(per_cat.items())}
    return out


def paired_delta(ref, a, b, iters: int = 2000, seed: int = 0) -> dict:
    """mean KLD(b) - KLD(a) over prompts, per-prompt means, 95 % bootstrap interval over prompts."""
    d = []
    for r, x, y in zip(ref, a, b):
        ka, kb = prompt_klds(r, x)[0], prompt_klds(r, y)[0]
        if ka and kb:
            d.append(sum(kb) / len(kb) - sum(ka) / len(ka))
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(iters))
    return {"prompts": len(d), "mean": sum(d) / len(d), "lo": means[int(0.025 * iters)],
            "hi": means[int(0.975 * iters) - 1]}


def prompt_messages(row: dict) -> list:
    """The conversation up to the last user / tool turn: the model answers that."""
    msgs = list(row["messages"])
    while msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    return msgs


def load(path):
    with open(path) as f:
        return json.load(f)


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def collect(out, url, data, max_tokens):
    res = []
    for i, row in enumerate(read_rows(data)):
        body = {"model": "inkling", "messages": prompt_messages(row), "max_tokens": max_tokens, "temperature": 0,
                "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"reasoning_effort": 0.0}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=600))
            steps = [{"tok": c["token"], "top": {t["token"]: t["logprob"] for t in c["top_logprobs"]}}
                     for c in d["choices"][0]["logprobs"]["content"]]
        except Exception as e:  # noqa: BLE001  an over-long prompt must not lose the other 119
            sys.stderr.write(f"prompt {i} ({row.get('id')}): {e!r}\n")
            steps = []
        res.append(steps)
        print(i, len(steps), flush=True)
    json.dump(res, open(out, "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("out")
    c.add_argument("--url", default="http://127.0.0.1:8001")
    c.add_argument("--data", required=True)
    c.add_argument("--max-tokens", type=int, default=256)
    k = sub.add_parser("compare")
    k.add_argument("ref")
    k.add_argument("arms", nargs="+")
    k.add_argument("--data")
    a = ap.parse_args()
    if a.cmd == "collect":
        return collect(a.out, a.url, a.data, a.max_tokens)
    ref = load(a.ref)
    cats = [r["cat"] for r in read_rows(a.data)] if a.data else None
    arms = [load(p) for p in a.arms]
    for name, arm in zip(a.arms, arms):
        print(name, json.dumps({k: v for k, v in summarize(ref, arm, cats).items() if k != "first_divergence"}))
    for name, arm in zip(a.arms[1:], arms[1:]):
        print(f"{name} - {a.arms[0]}", json.dumps(paired_delta(ref, arms[0], arm)))


if __name__ == "__main__":
    main()

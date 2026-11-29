#!/usr/bin/env python3
"""Greedy gate: 4 code prompts, temperature 0, 300 tokens, c1. usage: gg.py URL OUT.json MODEL"""
import json, sys, urllib.request as U

P = ["Write a Python function that merges overlapping intervals.", "Implement a binary search tree with insert and delete in Python.",
     "Write a Rust function that parses a CSV line respecting quotes.", "Write a bash script that rotates log files and keeps seven."]
url, out, model = sys.argv[1:4]
res = []
for p in P:
    b = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 400, "temperature": 0, "stream": False}
    r = json.load(U.urlopen(U.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
    m = r["choices"][0]["message"]
    res.append("|".join(str(m.get(k) or "") for k in ("reasoning_content", "reasoning", "content")))
json.dump(res, open(out, "w"))
print("gg ok", [len(x) for x in res])

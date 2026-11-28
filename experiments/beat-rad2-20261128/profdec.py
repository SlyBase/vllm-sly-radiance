#!/usr/bin/env python3
"""Decode phases for a rocprofv3 trace: c = 1,2,4,8 streams x 300 forced tokens, 4 s idle between phases.
usage: profdec.py URL MODEL OUT.json    (analysis: decphases.py kernel_trace.csv OUT.json)"""
import json, sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import conc2
from concurrent.futures import ThreadPoolExecutor

url, model, out = sys.argv[1:4]
conc2.stream(url, {**conc2.body(model, "Say hi.", 32), "min_tokens": 1, "ignore_eos": False})
for c in (1, 2, 4, 8):  # warm every batch shape first (bursts before the measured 7 are ignored by the analysis)
    conc2.run_level(url, model, c, -1); time.sleep(4)
phases = []
for c in (1, 2, 4, 8, 4, 2, 1):
    time.sleep(4); a = time.time()
    with ThreadPoolExecutor(max_workers=c) as ex:
        res = list(ex.map(lambda i: conc2.stream(url, conc2.body(model, conc2.prompt(len(phases), i), 300)), range(c)))
    phases.append({"c": c, "tokens": sum(r["completion_tokens"] for r in res), "wall_s": round(time.time() - a, 2)})
    print(phases[-1], flush=True); time.sleep(4)
json.dump(phases, open(out, "w"))

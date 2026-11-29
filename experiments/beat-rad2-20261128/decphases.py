#!/usr/bin/env python3
"""rocprofv3 kernel_trace.csv + profdec.py output -> per decode phase: GPU busy / span / idle per generated token, top kernels.
usage: decphases.py kernel_trace.csv PHASES.json   (phases = kernel bursts separated by > 2 s; the last len(PHASES) bursts)"""
import csv, json, sys
from collections import defaultdict

GAP_NS = 2_000_000_000


def bursts(ks):
    """ks sorted by start; a new burst starts when the next kernel begins > GAP_NS after the running max end."""
    out, cur, end = [], [], 0
    for k in ks:
        if cur and k[0] - end > GAP_NS:
            out.append(cur); cur = []
        cur.append(k); end = max(end, k[1])
    return out + ([cur] if cur else [])


def stats(ph):
    busy, end = 0, ph[0][0]
    per = defaultdict(int)
    for s, e, n in ph:
        busy += max(0, e - max(s, end)); end = max(end, e); per[n] += e - s
    span = max(e for _, e, _ in ph) - ph[0][0]
    return busy / 1e6, span / 1e6, sorted(per.items(), key=lambda x: -x[1])[:5]


if __name__ == "__main__":
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in csv.DictReader(open(sys.argv[1], newline="")))
    meta = json.load(open(sys.argv[2]))
    ph = bursts(ks)[-len(meta):]
    print("| c | tokens | kernels | busy ms/tok | span ms/tok | idle % | top kernels (ms per phase) |\n|---|---|---|---|---|---|---|")
    for m, p in zip(meta, ph):
        busy, span, top = stats(p); t = max(m["tokens"], 1)
        print(f"| {m['c']} | {m['tokens']} | {len(p)} | {busy / t:.2f} | {span / t:.2f} | {100 * (span - busy) / max(span, 1e-9):.1f} | "
              + "; ".join(f"{n[:38]} {ns / 1e6:.0f}" for n, ns in top) + " |")

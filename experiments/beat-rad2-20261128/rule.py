#!/usr/bin/env python3
"""Pre-set H5 adoption rule. usage: rule.py OUT_DIR
c4 AND c8: mean of both H5 starts above the max of both K starts; c1, MIA prose/code: H5 mean >= 0.97 * K mean."""
import json, statistics as S, sys

out = sys.argv[1]
HA = (sys.argv[2] if len(sys.argv) > 2 else "H5,H5b").split(",")
KA = (sys.argv[3] if len(sys.argv) > 3 else "K,K2").split(",")


def conc(a):
    return {r["c"]: r["agg_tok_s"] for r in json.load(open(f"{out}/{a}/conc.json"))}


def mia(a):
    return {j["type"]: j["median_decode_tps"] for j in json.load(open(f"{out}/{a}/mia.json"))["jobs"]}


KC = [conc(a) for a in KA]; HC = [conc(a) for a in HA]
ok = True
for l in (4, 8):
    hm = S.mean(h[l] for h in HC); hi = max(k[l] for k in KC)
    print(f"c{l}: H5 mean {hm:.1f} vs K band {min(k[l] for k in KC):.1f}-{hi:.1f}")
    ok &= hm > hi
hm, km = S.mean(h[1] for h in HC), S.mean(k[1] for k in KC)
print(f"c1: H5 {hm:.1f} K {km:.1f}"); ok &= hm >= 0.97 * km
for t in ("prose", "code"):
    hm = S.mean(mia(a)[t] for a in HA); km = S.mean(mia(a)[t] for a in KA)
    print(f"mia {t}: H5 {hm:.1f} K {km:.1f}"); ok &= hm >= 0.97 * km
print("RULE", "PASS" if ok else "FAIL")

"""Per-category summary of a BetterBench decode JSON: median decode tok/s, median tokens per update (= the DSpark
acceptance as the client sees it: accepted drafts + 1 per verify step) and the prod weighting of the tok/s."""
import json
import statistics as st
import sys

W = {"code": .3, "reasoning": .2, "prose": .15, "json": .15, "file_edit": .1, "summarization": .1}
d = json.load(open(sys.argv[1]))
rows = {k: [r for r in v if r.get("ok")] for k, v in d["single_stream"].items()}
tps = {k: st.median([r["decode_tps"] for r in v] or [0]) for k, v in rows.items()}
tpu = {k: st.median([r["tokens_per_update"] for r in v] or [0]) for k, v in rows.items()}
print("decode tok/s", {k: round(v, 1) for k, v in tps.items()}, "weighted", round(sum(W[k] * tps.get(k, 0) for k in W), 1))
print("tok/update  ", {k: round(v, 2) for k, v in tpu.items()}, "weighted", round(sum(W[k] * tpu.get(k, 0) for k in W), 2))

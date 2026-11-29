"""Offline driver (CPU, no model load): shipped Inkling-2-Mini checkpoint + calibration Hessians -> bcq4 artifact.

  python build_bcq.py --model /model --hessians hessians.safetensors --out DIR [--tables bcq_tables.pt] [--only REGEX]

Reads the dense bf16 weights straight from the checkpoint (qkvr = the loader's fused row order wq_du, wr_du, gate_attn,
attn_sink_proj, wk_dv, wv_dv), fits the 240 learned BCQ tables on a sample of their blocks (rows 0..15 stay the kernel's
OCP rows), runs GPTQ on the BCQ grid per weight with the Hessians (same keys as gptq_mx4.py), writes
<out>/dense.safetensors + bcq_tables.pt + report.json (relH of the GPTQ and the RTN codes in the calibration metric).
A weight without Hessians is left out: the loader quantizes it RTN (OCP) at load.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gptq_bcq  # noqa: E402
import radiance_inkling2_mxfp4dense as dense  # noqa: E402

QKVR_PARTS = ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv")  # models/inkling2 qkvr shard ids 0..5
SAVE_EVERY = 8


def dense_weights(model_dir):
    """(target name, bf16 [N, K]) of every dense projection the loader quantizes, names as in the Hessian file."""
    from safetensors import safe_open
    with safe_open(str(next(Path(model_dir).glob("model-*.safetensors"))), framework="pt") as f:
        keys = set(f.keys())
        for k in sorted(keys, key=lambda s: [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", s)]):
            m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.attn\.wq_du\.weight", k)
            if m:
                i = m.group(1)
                yield (f"model.layers.{i}.attn.qkvr.weight",
                       torch.cat([f.get_tensor(f"model.llm.layers.{i}.attn.{p}.weight") for p in QKVR_PARTS]))
                yield f"model.layers.{i}.attn.wo_ud.weight", f.get_tensor(f"model.llm.layers.{i}.attn.wo_ud.weight")
        yield "lm_head.weight", f.get_tensor("model.llm.unembed.weight")


def _klass(name):
    return "lm_head" if name == "lm_head.weight" else name.split(".")[-2]


def rtn_rows(w, tables, rows=512):
    """gptq_bcq.rtn_bcq in row chunks (its block-by-table distance tensor is too big for the whole weight)."""
    parts = [gptq_bcq.rtn_bcq(w[a:a + rows], tables) for a in range(0, w.shape[0], rows)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts], 1), torch.cat([p[2] for p in parts])


def sample_blocks(weights, n_blocks, seed=0):
    """[<= n_blocks, 32] row-normalised magnitudes drawn evenly over the weights (the kernel's pow2 row scale)."""
    g = torch.Generator().manual_seed(seed)
    per = max(1, n_blocks // len(weights))
    out = []
    for w in weights:
        w = w.float()
        rs, _ = gptq_bcq._row_scale(w)
        x = (w / rs[:, None]).abs().reshape(-1, gptq_bcq.GROUP)
        out.append(x[torch.randperm(x.shape[0], generator=g)[:per]])
    return torch.cat(out)


def build(model_dir, hessian_file, out, tables=None, only=None, fit_blocks=100_000, fit_iters=12, damp=0.01):
    out = Path(out)
    todo = [(n, w) for n, w in dense_weights(model_dir) if not only or re.search(only, n)]
    hess = dense.load_hessians(hessian_file)
    todo = [(n, w) for n, w in todo if hess.get(n)]
    if tables is None:
        t0 = time.time()
        tables = gptq_bcq.make_tables(gptq_bcq.fit_tables(sample_blocks([w for _, w in todo], fit_blocks), iters=fit_iters))
        sys.stderr.write(f"build_bcq: fitted 240 tables on {fit_blocks} blocks in {time.time() - t0:.0f}s\n")
    tensors, per_weight = {}, {}
    for i, (name, w) in enumerate(todo):
        t0 = time.time()
        codes = gptq_bcq.gptq_bcq_weight(w, hess[name], tables, damp=damp)
        rtn = rtn_rows(w, tables)
        per_weight[name] = {"relH_gptq": gptq_bcq.h_error_bcq(w, *codes, tables, hess[name]),
                            "relH_rtn": gptq_bcq.h_error_bcq(w, *rtn, tables, hess[name])}
        tensors[name] = tuple(c.cpu() for c in codes)
        sys.stderr.write(f"build_bcq: {name} {tuple(w.shape)} relH gptq {per_weight[name]['relH_gptq']:.4f} "
                         f"rtn {per_weight[name]['relH_rtn']:.4f} ({time.time() - t0:.0f}s)\n")
        if (i + 1) % SAVE_EVERY == 0:
            gptq_bcq.save_bcq(out, tensors, tables)
    gptq_bcq.save_bcq(out, tensors, tables)
    per_class = {}
    for name, r in per_weight.items():
        c = per_class.setdefault(_klass(name), {"n": 0, "relH_gptq": 0.0, "relH_rtn": 0.0})
        c["n"] += 1
        c["relH_gptq"] += r["relH_gptq"]
        c["relH_rtn"] += r["relH_rtn"]
    for c in per_class.values():  # mean per weight of the class
        c["relH_gptq"] /= c["n"]
        c["relH_rtn"] /= c["n"]
    report = {"per_weight": per_weight, "per_class": per_class,
              "total_relH": {k: sum(r[k] for r in per_weight.values()) for k in ("relH_gptq", "relH_rtn")}}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--hessians", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", help="reuse a bcq_tables.pt instead of fitting")
    ap.add_argument("--only", help="regex on the weight name (smoke / timing)")
    ap.add_argument("--fit-blocks", type=int, default=100_000)
    ap.add_argument("--fit-iters", type=int, default=12)
    a = ap.parse_args()
    build(a.model, a.hessians, a.out, tables=torch.load(a.tables) if a.tables else None, only=a.only,
          fit_blocks=a.fit_blocks, fit_iters=a.fit_iters)

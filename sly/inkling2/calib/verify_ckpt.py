#!/usr/bin/env python3
"""Verify a checkpoint built by pack_ckpt.py against its inputs (CPU only, offline). Exit 1 on any mismatch.

  verify_ckpt.py OUT SRC [--codes ...] [--coda ...] [--drafter DIR] [--rtn-fallback] [--clip rtn|mse]
                 [--layers 0,20] [--shard-gb 2.0]

Pass the same flags the packer got. The expected tensor set, dtypes and shapes are re-derived from the headers of SRC
(+ codes/coda); then for EVERY tensor the bytes in OUT must equal the bytes of its source: SRC for verbatim tensors,
the codes input for dense codes, the coda input for NVFP4 coda, a fresh run of the runtime quantizer for RTN ones.
Also checked: index covers exactly the shard files and expected tensors, tensor-to-shard mapping, header dtype/shape,
file sizes, total_size, shard limit, aux files + drafter byte-identical, `radiance_prequant` in both configs.
"""
import argparse
import filecmp
import json
import sys
from pathlib import Path

import pack_ckpt as P

MAX_SHOWN = 50


def _same(a: Path, b: Path):
    return a.is_file() and b.is_file() and filecmp.cmp(a, b, shallow=False)


def _tree(root: Path):
    return [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())


def verify(out, src, codes=None, coda=None, drafter=None, rtn_fallback=False, clip="rtn", layers=None,
           shard_gb=2.0):
    out, src = Path(out), Path(src)
    errs = []
    items = P.build_plan(src, codes, coda, rtn_fallback, clip, layers)
    exp = {o.name: (o, it) for it in items for o in it.outs}
    idx_path = out / "model.safetensors.index.json"
    if not idx_path.is_file():
        return ["model.safetensors.index.json: missing"]
    idx = json.loads(idx_path.read_text())
    wm = idx["weight_map"]
    errs += [f"{n}: expected tensor is missing from the index" for n in sorted(set(exp) - set(wm))]
    errs += [f"{n}: in the index but not expected" for n in sorted(set(wm) - set(exp))]
    total = sum(o.nbytes for o, _ in exp.values())
    if idx.get("metadata", {}).get("total_size") != total:
        errs.append(f"index total_size {idx.get('metadata', {}).get('total_size')} != expected {total}")
    listed, on_disk = set(wm.values()), {p.name for p in out.glob("model-*.safetensors")}
    errs += [f"{f}: listed in the index but the file is missing" for f in sorted(listed - on_disk)]
    errs += [f"{f}: shard file that the index does not list" for f in sorted(on_disk - listed)]

    where, limit = {}, int(shard_gb * 1e9)
    for f in sorted(listed & on_disk):
        try:
            hdr, base = P.read_header(out / f)
        except Exception as e:  # noqa: BLE001
            errs.append(f"{f}: unreadable header ({e})")
            continue
        mapped = {n for n, v in wm.items() if v == f}
        errs += [f"{f}: holds {n}, the index maps it elsewhere" for n in sorted(set(hdr) - mapped)]
        errs += [f"{f}: the index says it holds {n}, the header does not" for n in sorted(mapped - set(hdr))]
        end = 0
        for n, m in hdr.items():
            a, b = m["data_offsets"]
            end = max(end, b)
            if n not in exp:
                continue
            o = exp[n][0]
            if m["dtype"] != o.dtype or tuple(m["shape"]) != tuple(o.shape):
                errs.append(f"{n}: header {m['dtype']} {m['shape']}, expected {o.dtype} {list(o.shape)}")
            elif b - a != o.nbytes:
                errs.append(f"{n}: {b - a} bytes, expected {o.nbytes}")
            else:
                where[n] = (out / f, base + a)
        if (out / f).stat().st_size != base + end:
            errs.append(f"{f}: file size {(out / f).stat().st_size} != header end {base + end}")
        if end > limit and len({id(exp[n][1]) for n in hdr if n in exp}) > 1:
            errs.append(f"{f}: {end} bytes exceed the shard limit {limit}")

    for it in items:  # every tensor's bytes against its source
        if any(o.name not in where for o in it.outs):
            continue
        pos = [0] * len(it.outs)
        for i, chunk in it.produce():
            path, start = where[it.outs[i].name]
            with open(path, "rb") as f:
                f.seek(start + pos[i])
                if f.read(len(chunk)) != chunk:
                    errs.append(f"{it.outs[i].name}: bytes differ from the {it.cls} source near byte {pos[i]}")
                    break
            pos[i] += len(chunk)

    for p in P.aux_entries(src):
        for q in _tree(p):
            rel = q.relative_to(src)
            if not _same(q, out / rel):
                errs.append(f"{rel}: missing or differs from SRC")
    if drafter:
        for q in _tree(Path(drafter)):
            rel = q.relative_to(drafter)
            if not _same(q, out / "dflash2" / rel):
                errs.append(f"dflash2/{rel}: missing or differs from the drafter")

    want = P.quant_summary(items, clip, layers)
    for name in ("config.json", "hf_quant_config.json"):
        if (src / name).is_file():
            try:
                got = json.loads((out / name).read_text())
            except Exception as e:  # noqa: BLE001
                errs.append(f"{name}: unreadable ({e})")
                continue
            if got.get("radiance_prequant") != want:
                errs.append(f"{name}: radiance_prequant {got.get('radiance_prequant')} != expected {want}")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("src")
    ap.add_argument("--codes")
    ap.add_argument("--coda")
    ap.add_argument("--drafter")
    ap.add_argument("--rtn-fallback", action="store_true")
    ap.add_argument("--clip", choices=("rtn", "mse"), default="rtn")
    ap.add_argument("--layers")
    ap.add_argument("--shard-gb", type=float, default=2.0)
    a = ap.parse_args(argv)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    errs = verify(a.out, a.src, a.codes, a.coda, a.drafter, a.rtn_fallback, a.clip, layers, a.shard_gb)
    if errs:
        print("\n".join(errs[:MAX_SHOWN]))
        print(f"VERIFY FAILED: {len(errs)} problems" + (f" (first {MAX_SHOWN} shown)" if len(errs) > MAX_SHOWN else ""))
        return 1
    items = P.build_plan(a.src, a.codes, a.coda, a.rtn_fallback, a.clip, layers)
    print(f"VERIFY OK: {sum(len(i.outs) for i in items)} tensors, {sum(i.nbytes for i in items) / 1e9:.3f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

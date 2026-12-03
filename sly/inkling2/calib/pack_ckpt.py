#!/usr/bin/env python3
"""Offline packer: Swift-Inkling-2-Mini -> sharded pre-quantized checkpoint (CPU only, not shipped in the image).

  pack_ckpt.py SRC OUT [--codes DIR_OR_FILE] [--coda FILE_OR_DIR] [--drafter DIR] [--shard-gb 2.0]
               [--rtn-fallback] [--clip rtn|mse] [--layers 0,20] [--dry-run]

What OUT holds (see PACK_CKPT.md for the byte-exact spec):
  * dense MXFP4: every `model.llm.layers.N.attn.{wq_du,gate_attn,wk_dv,wv_dv,wr_du,wo_ud}.weight` and
    `model.llm.unembed.weight` (bf16, N >= 256, K % 64 == 0) becomes `<base>.weight_packed` u8 [N, K/2] +
    `<base>.weight_scale` u8 [N, K/32] (E8M0, bias 127). Source of the codes: --codes (GPTQ), else with
    --rtn-fallback the runtime's own quantizer (radiance_inkling2_mxfp4dense.quantize_mxfp4), else bf16 kept.
  * native NVFP4 experts (layers 0-19), router, norms, controllers, embeddings, vision, mtp: byte-identical.
  * coda (layers whose experts are MXFP8 in SRC, 20-23): NVFP4 tensors from --coda (calib/experts4.py output),
    else the MXFP8 tensors verbatim.
  * shards <= --shard-gb (decimal GB), tensors grouped by layer in a fixed order, model.safetensors.index.json,
    config.json + hf_quant_config.json with `radiance_prequant`, the non-weight files of SRC, DRAFTER in dflash2/.
Streams: the largest RAM use is one dense weight being RTN-quantized (the 201024 x 2304 unembed, ~1.2 GB).
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

sys.path.append(str(Path(__file__).resolve().parents[1]))  # radiance_inkling2_mxfp4dense, if not installed

MIN_N, K_MULT = 256, 64  # the runtime's _eligible(): rows >= MIN_N, K % MX_GROUP (a test pins both to the module)
CHUNK = 64 << 20
DENSE = re.compile(r"^model\.llm\.(layers\.\d+\.attn\.(wq_du|gate_attn|wk_dv|wv_dv|wr_du|wo_ud)|unembed)\.weight$")
LAYERED = re.compile(r"^model\.llm\.layers\.(\d+)\.")
EXPERTS = re.compile(r"^(model\.llm\.layers\.(\d+)\.mlp\.experts\.(?:w13|w2))_weight(_scale|_amax|_outer_scale_denominator)?$")
NOT_PAYLOAD = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"}


# ------------------------------------------------------------------ safetensors reading

@dataclass(frozen=True)
class T:
    """one tensor inside a safetensors file"""
    path: str
    start: int  # absolute byte offset
    nbytes: int
    dtype: str
    shape: tuple


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def scan(paths) -> dict:
    res = {}
    for p in paths:
        hdr, base = read_header(p)
        for name, m in hdr.items():
            a, b = m["data_offsets"]
            if name in res:
                raise ValueError(f"tensor {name} appears in {res[name].path} and {p}")
            res[name] = T(str(p), base + a, b - a, m["dtype"], tuple(m["shape"]))
    return res


def src_files(src: Path):
    idx = src / "model.safetensors.index.json"
    if idx.is_file():
        return sorted({src / f for f in json.loads(idx.read_text())["weight_map"].values()})
    return sorted(src.glob("model*.safetensors"))


def input_files(path):
    p = Path(path)
    return sorted(p.glob("*.safetensors")) if p.is_dir() else [p]


def copy_range(path, start, nbytes) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        left = nbytes
        while left:
            b = f.read(min(CHUNK, left))
            if not b:
                raise EOFError(f"{path}: short read")
            left -= len(b)
            yield b


def _chunks(arr) -> Iterator[bytes]:
    mv = memoryview(arr.contiguous().view(-1).numpy())  # uint8
    for a in range(0, len(mv), CHUNK):
        yield bytes(mv[a:a + CHUNK])


# ------------------------------------------------------------------ plan

@dataclass
class Out:
    name: str
    dtype: str
    shape: tuple
    nbytes: int


@dataclass
class Item:
    """one source weight -> 1 (copy) or 2 (packed + scale) output tensors that always share a shard"""
    cls: str
    layer: int  # -1: not part of a decoder layer
    outs: list
    produce: Callable[[], Iterator]  # yields (index into outs, bytes), outputs in order

    @property
    def nbytes(self):
        return sum(o.nbytes for o in self.outs)

    @property
    def key(self):
        return self.outs[0].name


def layer_of(name):
    m = LAYERED.match(name)
    return int(m.group(1)) if m else -1


def eligible(name, t):
    return bool(DENSE.match(name)) and t.dtype == "BF16" and len(t.shape) == 2 \
        and t.shape[0] >= MIN_N and t.shape[1] % K_MULT == 0


def _copy(cls, name, t):
    return Item(cls, layer_of(name), [Out(name, t.dtype, t.shape, t.nbytes)],
                lambda: ((0, c) for c in copy_range(t.path, t.start, t.nbytes)))


def _packed_scale_outs(base, n, k):
    return [Out(f"{base}.weight_packed", "U8", (n, k // 2), n * (k // 2)),
            Out(f"{base}.weight_scale", "U8", (n, k // 32), n * (k // 32))]


def _codes(name, t, pk, sc):
    base = name[:-len(".weight")]
    n, k = t.shape
    for x, shape in ((pk, (n, k // 2)), (sc, (n, k // 32))):
        if x.dtype != "U8" or x.shape != shape:
            raise ValueError(f"codes: {base} wants U8 {list(shape)}, {x.path} has {x.dtype} {list(x.shape)}")

    def produce():
        for i, x in enumerate((pk, sc)):
            yield from ((i, c) for c in copy_range(x.path, x.start, x.nbytes))
    return Item("dense_mxfp4_codes", layer_of(name), _packed_scale_outs(base, n, k), produce)


def _rtn(name, t, clip):
    base = name[:-len(".weight")]
    n, k = t.shape

    def produce():
        import torch
        import radiance_inkling2_mxfp4dense as MD  # the runtime's quantizer: same codes as the load-time knob
        buf = bytearray(t.nbytes)
        with open(t.path, "rb") as f:
            f.seek(t.start)
            f.readinto(buf)
        p, s, _ = MD.quantize_mxfp4(torch.frombuffer(buf, dtype=torch.bfloat16).reshape(n, k), clip=clip)
        del buf
        yield from ((0, c) for c in _chunks(p))
        yield from ((1, c) for c in _chunks(s.T))  # in memory [K/32, N]; the checkpoint stores [N, K/32]
    return Item("dense_mxfp4_rtn", layer_of(name), _packed_scale_outs(base, n, k), produce)


def _check_codes(tensors, codes_t):
    ok = {n[:-len(".weight")]: t for n, t in tensors.items() if eligible(n, t)}
    for key in codes_t:
        m = re.match(r"^(.*)\.weight_(packed|scale)$", key)
        if not m or m.group(1) not in ok:
            raise ValueError(f"codes: unexpected tensor {key} (not <dense weight>.weight_packed/.weight_scale)")
    for base in ok:
        has = [f"{base}.weight_{s}" in codes_t for s in ("packed", "scale")]
        if any(has) and not all(has):
            raise ValueError(f"codes: {base} has only one of weight_packed/weight_scale")


def _coda_expect(tensors, layer):
    """the NVFP4 tensors the MXFP8 experts of `layer` are replaced by: name -> (dtype, shape)"""
    exp = {}
    for proj in ("w13", "w2"):
        pre = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
        e, n, k = tensors[pre].shape
        exp.update({pre: ("U8", (e, n, k // 2)), pre + "_scale": ("F8_E4M3", (e, n, k // 16)),
                    pre + "_amax": ("F32", (e,)), pre + "_outer_scale_denominator": ("F32", (1,))})
    return exp


def _check_coda(tensors, coda_t, mx_layers):
    layers = set()
    for key in coda_t:
        m = EXPERTS.match(key)
        if not m or int(m.group(2)) not in mx_layers:
            raise ValueError(f"coda: unexpected tensor {key} (not an MXFP8 expert tensor of the source)")
        layers.add(int(m.group(2)))
    for layer in sorted(layers):
        for name, (dt, shape) in _coda_expect(tensors, layer).items():
            t = coda_t.get(name)
            if t is None:
                raise ValueError(f"coda: {name} is missing")
            if (t.dtype, t.shape) != (dt, shape):
                raise ValueError(f"coda: {name} wants {dt} {list(shape)}, has {t.dtype} {list(t.shape)}")
    return layers


def build_plan(src, codes=None, coda=None, rtn_fallback=False, clip="rtn", layers=None):
    """header-only: the ordered output items. Raises ValueError for codes/coda that do not fit the source."""
    tensors = scan(src_files(Path(src)))
    codes_t = scan(input_files(codes)) if codes else {}
    coda_t = scan(input_files(coda)) if coda else {}
    mx_layers = {int(m.group(2)) for n, t in tensors.items()
                 if (m := EXPERTS.match(n)) and n.endswith("w13_weight") and t.dtype == "F8_E4M3"}
    _check_codes(tensors, codes_t)
    coda_layers = _check_coda(tensors, coda_t, mx_layers)
    items = []
    for name, t in tensors.items():
        m = EXPERTS.match(name)
        if m and int(m.group(2)) in coda_layers:
            continue  # replaced by the coda NVFP4 tensors
        if eligible(name, t):
            base = name[:-len(".weight")]
            if f"{base}.weight_packed" in codes_t:
                items.append(_codes(name, t, codes_t[f"{base}.weight_packed"], codes_t[f"{base}.weight_scale"]))
            elif rtn_fallback:
                items.append(_rtn(name, t, clip))
            else:
                items.append(_copy("dense_bf16", name, t))
        elif m:
            items.append(_copy("coda_mxfp8" if int(m.group(2)) in mx_layers else "experts_nvfp4", name, t))
        else:
            items.append(_copy("other", name, t))
    items += [_copy("coda_nvfp4", n, t) for n, t in coda_t.items()]
    if layers is not None:
        items = [i for i in items if i.layer in set(layers)]
    items.sort(key=lambda i: (i.layer, i.key))  # layer-less tensors first, then layer 0, 1, ...
    names = [o.name for i in items for o in i.outs]
    assert len(names) == len(set(names)), "duplicate output tensor name"
    return items


def shard_items(items, limit):
    shards, cur, size = [], [], 0
    for it in items:
        if cur and size + it.nbytes > limit:
            shards.append(cur)
            cur, size = [], 0
        cur.append(it)
        size += it.nbytes
    return shards + [cur] if cur else shards


def shard_name(i, n):
    return f"model-{i:05d}-of-{n:05d}.safetensors"


def quant_summary(items, clip="rtn", layers=None):
    """the `radiance_prequant` field: what kind of checkpoint this is (dense, coda, codes)"""
    cls = {i.cls for i in items}
    quant = bool(cls & {"dense_mxfp4_codes", "dense_mxfp4_rtn"})
    s = {"version": 1,
         "dense": ("mixed" if "dense_bf16" in cls else "mxfp4") if quant else "bf16",
         "coda": "nvfp4" if "coda_nvfp4" in cls else "mxfp8" if "coda_mxfp8" in cls else "none",
         "codes": "+".join(k for k, c in (("gptq", "dense_mxfp4_codes"), ("rtn", "dense_mxfp4_rtn")) if c in cls) or "none"}
    if "dense_mxfp4_rtn" in cls:
        s["clip"] = clip
    if layers is not None:
        s["layers"] = sorted(layers)
    return s


def describe(items, limit, src=""):
    shards = shard_items(items, limit)
    lines = [f"plan for {src}: {len(shards)} shards, limit {limit / 1e9:.2f} GB"]
    for i, its in enumerate(shards, 1):
        ls = sorted({x.layer for x in its})
        span = "misc" if ls == [-1] else f"L{ls[0] if ls[0] >= 0 else ls[1]}-{ls[-1]}" + (" +misc" if ls[0] < 0 else "")
        lines.append(f"shard {i}/{len(shards)} {shard_name(i, len(shards))} {sum(x.nbytes for x in its) / 1e9:.3f} GB "
                     f"{sum(len(x.outs) for x in its)} tensors {span}")
    lines.append("class weights tensors GB")
    for c in sorted({i.cls for i in items}):
        sel = [i for i in items if i.cls == c]
        lines.append(f"{c} {len(sel)} {sum(len(i.outs) for i in sel)} {sum(i.nbytes for i in sel) / 1e9:.3f}")
    lines.append(f"total {sum(len(i.outs) for i in items)} tensors {sum(i.nbytes for i in items) / 1e9:.3f} GB")
    return "\n".join(lines)


# ------------------------------------------------------------------ writing

def write_shard(path: Path, items):
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    for it in items:
        for o in it.outs:
            hdr[o.name] = {"dtype": o.dtype, "shape": list(o.shape), "data_offsets": [off, off + o.nbytes]}
            off += o.nbytes
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for it in items:
            sent = [0] * len(it.outs)
            for i, chunk in it.produce():
                f.write(chunk)
                sent[i] += len(chunk)
            if sent != [o.nbytes for o in it.outs]:
                raise RuntimeError(f"{it.key}: wrote {sent}, planned {[o.nbytes for o in it.outs]}")
    os.replace(tmp, path)


def aux_entries(src: Path):
    """the files of SRC that are neither weights nor rewritten configs (tokenizer, template, LICENSE, mtp, ...)"""
    skip = NOT_PAYLOAD | {p.name for p in src_files(src)} | {"__pycache__"}
    return [p for p in sorted(src.iterdir()) if not p.name.startswith(".") and p.name not in skip]


def _mxfp4_marker(summary):
    return {"format": f"e2m1 codes + e8m0 scales, group 32, {summary['codes']}",
            "scale_layout": "[N, K/32] uint8 biased 127", "packed_layout": "[N, K/2] uint8, low nibble = even k",
            "tensors": "attn wq_du/gate_attn/wk_dv/wv_dv/wr_du/wo_ud + unembed (those with N >= 256)"}


def write_configs(src: Path, out: Path, items, clip, layers):
    summary = quant_summary(items, clip, layers)
    if (src / "config.json").is_file():
        cfg = json.loads((src / "config.json").read_text())
        cfg["radiance_prequant"] = summary
        if summary["dense"] != "bf16":
            cfg["mxfp4_dense"] = _mxfp4_marker(summary)
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if (src / "hf_quant_config.json").is_file():
        hq = json.loads((src / "hf_quant_config.json").read_text())
        hq["radiance_prequant"] = summary
        moved = {i.key for i in items if i.cls == "coda_nvfp4" and i.key.endswith("_weight")}
        groups = hq.get("model", {}).get("parameter_groups", [])
        by = {g.get("compute_dtype"): g for g in groups}
        if moved and "nvfp4" in by and "mxfp8" in by:  # the coda layers are NVFP4 now: same group as layers 0-19
            by["mxfp8"]["tensors"] = [n for n in by["mxfp8"]["tensors"] if n not in moved]
            by["nvfp4"]["tensors"] = sorted(set(by["nvfp4"]["tensors"]) | moved)
            hq["model"]["parameter_groups"] = [g for g in groups if g.get("tensors")]
        (out / "hf_quant_config.json").write_text(json.dumps(hq, indent=2) + "\n")


def pack(src, out, codes=None, coda=None, drafter=None, shard_gb=2.0, rtn_fallback=False, clip="rtn",
         layers=None, log=lambda *_: None):
    src, out = Path(src), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    if drafter and not Path(drafter).is_dir():
        raise FileNotFoundError(f"drafter dir {drafter}")
    items = build_plan(src, codes, coda, rtn_fallback, clip, layers)
    shards = shard_items(items, int(shard_gb * 1e9))
    out.mkdir(parents=True, exist_ok=True)
    wm, total = {}, 0
    for i, its in enumerate(shards, 1):
        name = shard_name(i, len(shards))
        write_shard(out / name, its)
        wm.update({o.name: name for it in its for o in it.outs})
        total += sum(it.nbytes for it in its)
        log(f"{name}: {sum(it.nbytes for it in its) / 1e9:.3f} GB, {sum(len(it.outs) for it in its)} tensors")
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=2) + "\n")
    write_configs(src, out, items, clip, layers)
    for p in aux_entries(src):
        shutil.copytree(p, out / p.name) if p.is_dir() else shutil.copyfile(p, out / p.name)
    if drafter:
        shutil.copytree(drafter, out / "dflash2")
    return {"shards": len(shards), "total_size": total, "summary": quant_summary(items, clip, layers)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--codes", help="dir or file: <base>.weight_packed / <base>.weight_scale (see PACK_CKPT.md)")
    ap.add_argument("--coda", help="file or dir: calib/experts4.py output (NVFP4 experts of the MXFP8 layers)")
    ap.add_argument("--drafter", help="DFlash2 drafter dir (config.json + model.safetensors) -> OUT/dflash2/")
    ap.add_argument("--shard-gb", type=float, default=2.0)
    ap.add_argument("--rtn-fallback", action="store_true", help="quantize dense weights missing from --codes (else bf16)")
    ap.add_argument("--clip", choices=("rtn", "mse"), default="rtn")
    ap.add_argument("--layers", help="partial build: only these decoder layers, e.g. 0,20")
    ap.add_argument("--dry-run", action="store_true", help="header-only: print shards and sizes, write nothing")
    a = ap.parse_args(argv)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    if a.dry_run:
        items = build_plan(a.src, a.codes, a.coda, a.rtn_fallback, a.clip, layers)
        print(describe(items, int(a.shard_gb * 1e9), a.src))
        return 0
    r = pack(a.src, a.out, a.codes, a.coda, a.drafter, a.shard_gb, a.rtn_fallback, a.clip, layers,
             log=lambda m: print(m, flush=True))
    print(f"done: {r['shards']} shards, {r['total_size'] / 1e9:.3f} GB, {json.dumps(r['summary'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

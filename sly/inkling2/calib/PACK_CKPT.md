# pack_ckpt.py / verify_ckpt.py: sharded pre-quantized Swift-Inkling-2-Mini checkpoint

Offline tools (CPU only, not shipped in the image). `pack_ckpt.py` writes the checkpoint, `verify_ckpt.py` checks
every tensor of it against the inputs. Tests: `../tests/test_pack_ckpt.py`.

```
python3 pack_ckpt.py SRC OUT [--codes DIR_OR_FILE] [--coda FILE_OR_DIR] [--drafter DIR] [--shard-gb 2.0]
                     [--rtn-fallback] [--clip rtn|mse] [--layers 0,20] [--dry-run]
python3 verify_ckpt.py OUT SRC [same --codes/--coda/--drafter/--rtn-fallback/--clip/--layers] [--shard-gb 2.0]
```

`--shard-gb` is decimal GB (1e9 bytes). `--layers` builds a partial checkpoint (only those decoder layers; `-1` = the
layer-less tensors: embeddings, unembed, vision, final norm, attn_res); pass the same `--layers` to the verifier.
`--dry-run` reads headers only and prints shards, GB per class and the total.

## Tensor classes (what OUT contains)

| class | source tensors | OUT tensors |
|---|---|---|
| `dense_mxfp4_codes` / `dense_mxfp4_rtn` | `model.llm.layers.N.attn.{wq_du,gate_attn,wk_dv,wv_dv,wr_du,wo_ud}.weight`, `model.llm.unembed.weight` (BF16, 2-D, N >= 256, K % 64 == 0) | `<base>.weight_packed` U8 `[N, K/2]` (low nibble = even k, bit 3 = sign, E2M1) + `<base>.weight_scale` U8 `[N, K/32]` (E8M0, bias 127) |
| `dense_bf16` | the same tensors when neither `--codes` nor `--rtn-fallback` covers them | unchanged `<base>.weight` BF16 |
| `experts_nvfp4` | `...mlp.experts.{w13,w2}_weight` U8, `_weight_scale` F8_E4M3, `_weight_amax` F32 `[E]`, `_weight_outer_scale_denominator` F32 `[1]` | byte-identical |
| `coda_nvfp4` (with `--coda`) | the layers whose experts are MXFP8 in SRC (F8_E4M3 `w13_weight`; layers 20-23) | same names and layout as `experts_nvfp4`: `w13_weight` U8 `[E,2I,H/2]`, `w13_weight_scale` F8_E4M3 `[E,2I,H/16]`, `w2_weight` U8 `[E,H,I/2]`, `w2_weight_scale` F8_E4M3 `[E,H,I/16]`, `*_weight_amax` F32 `[E]`, `*_weight_outer_scale_denominator` F32 `[1]` |
| `coda_mxfp8` (no `--coda`) | the same layers | byte-identical (F8_E4M3 weights + U8 E8M0 scales) |
| `other` | router `mlp.gate.{weight,bias}`, norms, sconv, controllers, sink/rel projections, `embed`, `attn_res`, `middle_cycle_*`, all of `model.visual.*`, `wr_du` with N < 256 | byte-identical |

The eligibility rule (`N >= 256`, `K % 64 == 0`, name list) is the runtime's (`radiance_inkling2_mxfp4dense._eligible`,
`MIN_N`, `MX_GROUP`); a test pins the constants. Only the name list is local to the packer: the visual projections
and the embedding are never quantized.

RTN/MSE codes come from the runtime's own `quantize_mxfp4(w, clip)`; its `[K/32, N]` scale is stored transposed as
`[N, K/32]` (the layout `patch_inkling2_mxfp4dense` transposes back at load).

Order: tensors with no layer first (embed, norms, unembed, visual), then layer 0, 1, ..., names sorted inside a layer;
a dense weight's `weight_packed` and `weight_scale` always share a shard. Shards are filled greedily in that order;
a single weight larger than the limit gets its own shard. Names: `model-00001-of-000NN.safetensors`.
`model.safetensors.index.json`: `{"metadata": {"total_size": <sum of tensor bytes>}, "weight_map": {...}}`.

Everything else in SRC that is not a weight shard, the index, `config.json` or `hf_quant_config.json` and does not
start with `.` (tokenizer, chat template, processor, LICENSE, NOTICE, README, `tiktoken/`, `mtp.safetensors`) is
copied byte-identical. `--drafter DIR` is copied to `OUT/dflash2/`.

## Codes input (`--codes`, GPTQ output)

A directory (every `*.safetensors` in it) or a single file, any split across files. Per dense weight, exactly these keys,
named like the output (checkpoint naming, not the runtime's fused `qkvr` module path):

```
<base>.weight_packed   U8 [N, K/2]
<base>.weight_scale    U8 [N, K/32]     # [N, K/32], NOT the in-memory [K/32, N]
```

`<base>` is the weight name without `.weight`, e.g. `model.llm.layers.3.attn.wq_du`, `model.llm.unembed`. A weight
with both keys is written bit-exact; one without them uses `--rtn-fallback` (else stays bf16). Unknown keys, a key for
a weight that is not a dense target, a lone `packed` or `scale`, or a wrong dtype/shape raise `ValueError: codes: ...`.
The `dense.safetensors` that `RADIANCE_INKLING2_MXFP4_DENSE_CODES` reads (keys `<module path>.packed/.scale`,
scale `[K/32, N]`, fused `qkvr`) is a different format and needs a converter first.

## Coda input (`--coda`)

The file/dir that `experts4.py` writes (`experts4.safetensors`, the checkpoint's own tensor names, see the table).
Every MXFP8 layer present must carry all 8 tensors with the exact dtype and shape derived from the source; a layer
that is already NVFP4 in SRC, an unknown key or a wrong shape raises `ValueError: coda: ...`. MXFP8 layers absent from
the coda input stay MXFP8.

## Config fields

* `config.json` and `hf_quant_config.json`: new top-level `radiance_prequant`
  `{"version": 1, "dense": "mxfp4"|"bf16"|"mixed", "coda": "nvfp4"|"mxfp8"|"none", "codes": "gptq"|"rtn"|"gptq+rtn"|"none", "clip": "rtn"|"mse" (only with rtn), "layers": [...] (only partial builds)}`.
* `config.json`: the marker `mxfp4_dense` (the key `patch_inkling2_mxfp4dense` / the loader detects), unless `dense` is `bf16`.
* `hf_quant_config.json`: with `--coda` the coda experts' `w13_weight` / `w2_weight` names move from the `mxfp8`
  parameter group to the `nvfp4` group (the `mxfp8` group is dropped when empty). The dense tensors are NOT regrouped
  (the earlier dense conversion shipped the same stale entries and loads fine).
* Everything else is copied unchanged.

## Verifier

Re-derives the expected tensors from SRC (+ codes/coda), then checks: index keys == expected names; every listed shard
exists and no unlisted `model-*.safetensors` is there; header dtype/shape per tensor; tensor-to-shard mapping; file
size == header end; `total_size`; no multi-weight shard above `--shard-gb`; EVERY tensor's bytes against its source
(SRC range, codes range, coda range, or a fresh RTN run); aux files and the drafter byte-identical; `radiance_prequant`
in both configs. Exit 1 and a list of problems on any mismatch.

# Changelog

Every image version (`VERSION`, image tag `vllm-sly-radiance:<version>-rocm10.1`) has a section here.
The section of a version is the body of its GitHub release: `ci/release_tag.sh` publishes it when the
`v<version>` tag is cut, and `ci/check_consistency.py` fails a PR that bumps `VERSION` without one.
Measurements are on one AMD Radeon AI PRO R9700 with `amd/Qwen3.8-27B-Quark-AWQ-MXFP4` + the DFlash2
W4A16 drafter and the production arguments; deep dives are in [docs/TECHNICAL.md](docs/TECHNICAL.md),
full benchmark tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions before 0.1.0 belong to the
upstream repositories (StillDeadcode/vllm-radiance, ggz14/radiance-vllm-mxfp4).

## [Unreleased]

### Added
- **Inkling-2-Mini: serve a pre-quantized checkpoint (dense MXFP4 codes, NVFP4 coda experts, DFlash2 drafter inside).** Nothing is requantized at load, so GPTQ codes survive bit for bit.
  - Dense: `<module>.weight_packed` u8 `[N, K/2]` + `<module>.weight_scale` u8 E8M0 `[N, K/32]` (bias 127) for the 6 shards of every `qkvr` (`wq_du, wr_du, gate_attn, attn_sink_proj, wk_dv, wv_dv`), `wo_ud` and `model.llm.unembed`. `sly/patch_inkling2_mxfp4dense.py` intercepts them in `load_weights`, moves each tensor to the GPU as the safetensors iterator yields it (one shard file at a time, no bf16/fp32 copy of the dense weights), and registers them straight into the MXFP4 entries. A `qkvr` with only some shards packed is a load error (a missing shard shifts every later row). The knob is not needed (the path turns the dispatch on); tensors left bf16 stay bf16. TP=1.
  - Fixed on the way: the k/v row slices of a prequantized `qkvr` in `gemv` mode (start rows not a multiple of 16) sliced the scale by columns.
  - Coda experts: layers 20-23 stored as NVFP4 (same tensors as layers 0-19) are served as NVFP4 by the stock model once `hf_quant_config.json` lists them under `compute_dtype: nvfp4`; `RADIANCE_INKLING2_CODA_FP4` only touches MXFP8 layers and is a no-op for them.
  - DFlash2: with `<model>/dflash2/config.json` present, `--speculative-config` with `method: dflash` and no `model` (or `model` = the target path) drafts with `<model>/dflash2` (`radiance_entrypoint.sh`); every other config passes through unchanged.
  - Offline tools (`sly/inkling2/calib/`, not in the image): `gptq_mx4.py` (GPTQ on the MXFP4 grid), `calibrate.py` (Hessian collection, `RADIANCE_INKLING2_HESSIAN=1`), `experts4.py` (MXFP8 -> NVFP4 layout), `kld_decode.py` (held-out decode KLD).

## [1.15.6] - 2026-12-02

### Fixed
- **Prefix-cache checkpoint steps now decline to the upstream Triton/FLA prefill** (issue #282): R4D's `_plan()` no longer runs chunked-prefill kernels on a checkpoint step, so a later cache hit samples valid logits instead of garbage. Under `RADIANCE_GDN_LAZY=1` with a spec group such a step is not declinable (the 2-column lazy window has no state slots for the FLA checkpoint writer) and `_plan()` raises with a message pointing at `--no-enable-prefix-caching` / `RADIANCE_GDN_LAZY=0` instead of silently running the stock path.

## [1.15.5] - 2026-12-01

### Fixed
- **Inkling-2 tool calls came back as plain text, without reasoning, on 1.15.4 (regression of the #285 grammar).** The 1.15.4 grammar put the `{"name": string, "args": object}` JSON schema on the **whole** turn of every request with `tools`, so the only legal output was a bare JSON object: no thinking block, no text answer, and the tool call arrived as text in `content` instead of `tool_calls` (an agent turn that should end in `[SILENT]` or a prose answer was forced into a tool-shaped object, too). The grammar is now a `TokenTriggeredTagsFormat`: thinking, text and the stop token stay free; only after `<|content_invoke_tool_json|>` and up to `<|end_message|>` the payload must match the schema, which keeps the #285 guarantee (no unescaped quote in a tool-call string value). The schema only has to make the payload well-formed, so key order and extra keys stay free; the first draft was stricter (fixed order, no extra keys) and blocked a legitimate `{"args":...,"name":...}` turn. `sly/patch_inkling2_tool_grammar.py`; anchors and the Dockerfile loop are unchanged. *Measured* on a production container (Inkling-2-Mini, 1.15.4 image with only the patched `vllm/parser/inkling.py` mounted), 8 requests with a `terminal` tool: 1.15.4 `tool_calls` 0/8, reasoning 0 characters; fixed 8/8, reasoning 216-605 characters. A text-only answer with tools present returns `content` + reasoning; a tool call whose argument contains `"` is escaped correctly; streaming delivers `tool_calls` and `reasoning`. Test `sly/inkling2/tests/test_patch_tool_grammar.py` applies the patch to the pinned `vllm/parser/inkling.py` and walks the grammar with xgrammar (thinking + text, tool call, rejected unescaped quote). 1.15.3 and earlier are unaffected; 1.15.4 is the only broken image.

## [1.15.4] - 2026-11-30

### Fixed
- **Inkling-2 tool-call grammar (issue #285):** when `tools` are present and no client `response_format` is set, `InklingParser.adjust_request` now constrains the tool-call envelope with a `StructuralTag(format=JSONSchemaFormat({type: object, properties: {name: string, args: object}, required: [name, args], additionalProperties: false}))` grammar on `request.structured_outputs` and returns early — the decoder can no longer emit an unescaped double quote inside a tool-call string value (e.g. a raw `"` in the `query` argument, which vLLM's tool-call parser cannot parse). The existing structured-outputs branch is untouched (inert for `response_format` clients); inert without `tools`. `sly/patch_inkling2_tool_grammar.py`, no GPU required.

## [1.15.2] - 2026-11-28

### Fixed
- **Inkling-2-Mini: long-context decode is fast again — the global decode tile now ships `(BLOCK_N=32, warps=2)` instead of `(32, 8)`.** 1.15.0 chose warps=8 for a zero-spill ISA; end-to-end the kernel is bandwidth-bound and warps=8 halves the load parallelism per split: at 150k context one global-layer call took 1651 µs at warps=8 vs 744 µs at warps=2 (offline tile sweep, 8 global calls per engine step). *Measured* on one R9700, 210 W, production arguments, thinking=medium, medians, same `ctxbench` harness in both arms (1.15.1 control measured twice, candidate twice):

  | context | 1.15.1 (32,8) | 1.15.2 (32,2) | delta tok/s |
  |---|---|---|---|
  | 7942 | 127.0 tok/s · 45.4 steps/s · AL 2.79 | 130.6 · 45.5 · 2.91 | +2.8 % |
  | 63696 | 98.5 · 36.6 · 2.72 | 125.3 · 41.1 · 3.05 | +27.2 % |
  | 149881 | 71.3 · 27.9 · 2.56 | 109.4 · 35.5 · 3.09 | +53.4 % |

  Single-stream MIA (400 tokens, median of 3): prose 193.4 → 183.9 tok/s (−4.9 %), code 264.0 → 250.5 (−5.1 %). The loss appears at any warps<8 (warps=4 loses the same), while the kernel micro is faster at warps=2 even at 2k context; the trade buys +27 % / +53 % at depth. warps=2 spills 143 VGPRs (image triton 3.8, gfx1201; 154 on triton 3.9) — accepted deliberately: the spills stay in L2 on a bandwidth-bound kernel and it wins end-to-end at every measured depth. The ISA gate now budgets spills per configuration (warps=8 and the local SWA tile must stay at 0).
- **Acceptance length did not regress between 1.14.2 and 1.15.1.** A 1.14.2 control on the same harness gives AL 2.79 / 2.75 / 2.56 at 8k / 64k / 150k vs 1.15.1's 2.79 / 2.72 / 2.56 — the earlier "2.88 → 2.72" compared two different harnesses. The 1.14.2 control ran `--enforce-eager` (its released `FULL_AND_PIECEWISE` graphs OOM at capture with a fresh compile cache on this host, and `FULL_DECODE_ONLY` hits the mxfp4-dense compile bug that 1.15.1 fixed), so its AL is valid but its speed is not comparable.
- Quality gate on the published image (1.15.1 control measured first and last, candidate on its second start): lc64 100/100 and lc150 99/100 in all three arms (the single lc150 miss is the same item in every arm), GSM8K-660 greedy 0.897 → 0.8879 → 0.897 (−0.9 pp, within the ±1.2 pp standard error); control spread ≤ 1.3 %. Sampled GSM8K-200 (temp 0.7 / top_p 0.8 / top_k 20 / seed 1234, same 200 items, 700-token cap): control 0.895 / 0.885 first-and-last, candidate 0.880 — 1.0 pp below the control mean, inside the 1.0 pp control spread. Not measured for this change: BetterBench per-category decode and the multi-turn chat replay.

### Changed
- `RADIANCE_INKLING2_DECODE_WARPS` default 8 → 2. The knob is unchanged; `8` restores the 1.15.0/1.15.1 tile without a rebuild.

## [1.15.1] - 2026-11-28

### Fixed
- **DFlash2 drafter with `RADIANCE_DFLASH_MXFP4=1` (the 1.15.0 default with `RADIANCE_INKLING2_MXFP4_DENSE=1`) crashed at engine start** (`released 6144x2304 weight has no MXFP4 entry`; with a compile cache from 1.14.x: `AssertionError: expected size 6144==6144, stride 1==2304`). *Cause:* the drafter runs inside `torch.compile`; the MXFP4 lookup read `data_ptr()` of the traced weight, so dynamo saw the released NaN stub as a real weight. The drafter linears and the fused context-KV projection now go through the custom op `radiance::mxfp4_draft_linear` (fake impl: shape only). Test `sly/inkling2/tests/test_dflash_mxfp4.py::test_drafter_linear_compiles_without_graph_break`.
- Upgrading from 1.14.x: use a fresh `torch_compile_cache` mount once; a graph compiled with bf16 drafter weights is replayed by key and fails the stride assert.

## [1.15.0] - 2026-11-28

### Changed
- **Inkling-2-Mini: vectorized 16-byte `global_load_b128` KV loads + zero-spill decode attention tile (global + local SWA layers).** Offline `gfx1201` ISA analysis showed `_rel_attention_kernel` emitted 1-byte `global_load_u8` gathers and spilled 149-662 VGPRs per thread. `sly/patch_inkling2_decode_attn.py` (`RADIANCE_INKLING2_VEC_KV=1`) adds scalar page lookup (`PAGE % BLOCK_N == 0`) and 16B/128B alignment hints (`_load_fp8_kv_block`) for both the unmasked bulk loop and the masked SWA/tail loop, paired with `(BLOCK_N=32, warps=8)` on global decode and `(BLOCK_N=32, warps=4, 33 splits)` on local SWA: 0 VGPR spills and 4 x `global_load_b128`.
- **DFlash / DFlash2 drafter: MXFP4 Transformer linears (`RADIANCE_DFLASH_MXFP4=1`), shared bf16 `lm_head` release (`RADIANCE_INKLING2_FREE_DFLASH_HEAD=1`), and bf16/fp16 split-KV drafter attention (`radiance_attn_drafter.py`).** Unquantized bf16 DFlash/DFlash2 Transformer projections (`qkv/o/gate_up/down`, `fc`, `_fused_kv_weight`) quantize at load to MXFP4 on `gemv_mx4` while keeping grouped convs and candidate selector in bf16; the dead shared bf16 `lm_head` (883 MiB) is released before KV sizing once drafter head processors route through `_apply_head`; `radiance_attn_drafter.py` now dispatches split-KV SWA for unquantized bf16/fp16 drafter KV caches (`kv_cache_dtype="auto"`) and GQA ratios 1..16.
- **Model-agnostic `RADIANCE_ADAPTIVE_K` + symmetric W4A16 HIP WMMA GEMV (`RADIANCE_W4A16_HIP_GEMV`).** `sly/patch_inkling2_adaptive.py` honors `RADIANCE_ADAPTIVE_K` across any target (Inkling-2-Mini and Qwen3.8-27B). `sly/w4a16/radiance_w4a16_gemv.hip` (`sly/patch_w4a16_hip_gemv.py`) adds a pre-tiled wave32 WMMA W4A16 GEMV for M 1..16 (`q = n - 8`, bf16 group scales G in {32,64,128}).

## [1.15.3] - 2026-11-28

### Changed
- **Inkling-2-Mini: the 4096-token prefill chunk is now the entrypoint default for an explicit `--max-model-len` up to 307200 (was 131072); cold prefill is 9-11 % faster at the production context.** Before, the production flags (307200 / 0.92 / fp8 KV) ran vLLM's spec-decode chunk of 2048 because an older stack refused to start at 202752 with 4096. On the current stack 4096 starts at the production flags, so the limit moves to the largest context that was started and measured. *Cause, MEASURED* (rocprofv3, cold 64k prefill, chunk 2048): the expert GEMM is 37 % of the prefill and runs 47 TF/s; with 4096 tokens per chunk each expert gets twice the rows and the kernel reaches ~61 TF/s (microbench, same shapes). `RADIANCE_INKLING2_CHUNK=<N>` still sets any size, `0` restores 2048, an explicit `--max-num-batched-tokens` still wins.

  *Measured* (R9700, 210 W, production flags and prompts that start with a random nonce, so no prefix-cache hit: `vllm:prefix_cache_hits` delta 0; median of 3 runs, window 3, control 1.15.2 first and the candidate image second; the relative gain of the other two windows agrees within 2 points):

  | cold prefill, TTFT s (tok/s) | 8k | 64k | 150k |
  |---|---|---|---|
  | 1.15.2 (chunk 2048) | 2.29 (3,549) | 23.21 (2,762) | 71.52 (2,096) |
  | this change (chunk 4096) | 2.04 (3,973) | 20.83 (3,078) | 65.37 (2,294) |
  | independent C++/HIP engine, same card, 210 W (reference, not part of this repo) | 1.45 (5,596) | 15.43 (4,156) | 50.18 (2,988) |

  The reference engine is still 1.3-1.4x faster at every depth. The remaining gap is kernel time (expert GEMM 37 %, attention 38 % of a cold 64k prefill); see `docs/NOT-ADOPTED.md` for what was measured against it.

  *Cost, MEASURED:* **KV memory 13.14 -> 12.65 GiB (5160 -> 4856 blocks, -6 %)** and 0.6 GiB more transient activations. vLLM's token figure falls 470,231 -> 353,414 (1.53x -> 1.15x of one 307200 request) because each sliding-window group needs window + chunk; the engine still starts with prefix caching on. Chunk 8192 does not start at these flags (11.56 GiB needed, 11.53 available).

  *Quality gate, candidate image against the 1.15.2 control (greedy, same window):* GSM8K-660 0.8939 / 0.8939, lc64 100/100 / 100/100, lc150 99/100 / 99/100. Decode is unchanged: steps/s 40.5 / 40.5 at 64k and 35.5 / 35.7 at 150k over three prompts per depth (tok/s 111.2 -> 109.1 and 97.4 -> 95.8, within the spread of the acceptance length across prompts); MIA 400 tokens 175.2 / 259.3 -> 174.9 / 259.0 (prose / code); concurrency c1/c2/c4/c8 within the start-to-start spread (window 2: 181/219/276/356 -> 181/219/279/354 tok/s). Not measured: 300 W, contexts other than 307200 for the startup limit, the effect on prefix-cache retention under real traffic (6 % less KV memory).

- **Inkling-2-Mini: the 64-row MoE plan tile is an entrypoint default; 2-8 concurrent streams decode 4-11 % faster (c4 +9 %, c8 +11 %).** `RADIANCE_INKLING2_HIP_MOE_TILE=64` (Inkling targets only; `0` / empty = vLLM's tile 16, an explicit value wins). The tile-16..64 expert GEMV (`moe_gemv`) takes one CTA per expert tile, so the 17..64-row steps of 2-8 streams of spec-verify rows stream each expert's weights once (new `passes` loop in `radiance_inkling2_moe.hip`, gfx12 hunk 4n in `patch_inkling2_gfx12.py`). Taken from the closed PRs #273 and #268.

  *Measured* (R9700, 210 W, production arguments, warm compile cache, one window, interleaved; every arm = a fresh start; aggregate tok/s, median of 3 reps after one warm-up rep, 400 forced tokens per stream, a different prompt per stream; 1.15.3 candidate K = chunk 4096 only, T = K + tile 64):

  | arm | c1 | c2 | c4 | c8 | MIA prose / code | cold prefill 8k / 64k s |
  |---|---|---|---|---|---|---|
  | K, K2, K3 (control) | 232 / 231 / 231 | 236 / 234 / 234 | 299 / 304 / 298 | 355 / 357 / 346 | 185.8 / 258.6 (K) | 1.95 / 20.28 (K) |
  | T, T2 (this change) | 232 / 232 | 243 / 291 | 324 / 333 | 395 / 397 | 185.4 / 257.9 (mean) | 1.95 / 20.34 (T) |

  Single stream, MIA, cold prefill and the 4-prompt greedy gate (byte-identical to the control in both starts) are unchanged. The independent reference engine on the same card measures c4 301 / c8 442, so c8 is still ~10 % behind it.

  *Quality gate, same window, tile 64 against the control (greedy, GSM8K-660 `gsm8k_cot_zeroshot`, concurrency 8):* 0.9015 / 0.9015, **0 of 660 items differ**; concurrency 1: 0.8909 (control c16 in the earlier window: 0.8939); lc150 99/100 (control 99/100). Concurrency 1 and 8 both ran on the new batch path, since the tile only changes steps of 17..64 rows.

  *Measured, not adopted:* `VLLM_USE_BREAKABLE_CUDAGRAPH=1` as a default (it was part of the old PR #273): with the tile on both sides it cost **c1 -5.9 %** (232 -> 218 tok/s, 2 starts, rule: <= 3 %) and MIA code -2.3 % for c8 +10 % beyond the tile alone; its one-off cold-start win (first request 4.2 s -> 72 ms) stays available as the opt-in `VLLM_USE_BREAKABLE_CUDAGRAPH=1`. The tile with the graphs on gave c4 315 / c8 393, the tile alone 328 / 396.

### Fixed
- The dynamic MTP draft controller logs `dynamic draft intentionally inactive on vLLM >= 0.34 / DFlash` once instead of `install failed (dynamic draft disabled): No module named ...` when the MTP proposer module does not exist (V2 runner / DFlash); other install errors are still reported. DOCKERHUB.md / docker-compose.yml no longer claim the controller is "baked ON".

### Measured, not adopted
- Batch-keyed verify width (`num_speculative_tokens_per_batch_size`, upstream-native; k 7/4/3 at 1-2 / 3-4 / 5-8 streams): starts cleanly, c8 aggregate +12 % in one start, but the same-image control moves up to 10 % between starts (MIA prose 193 / 190 / 175 tok/s in three starts) and c1, where k is unchanged, read +28 %. Not distinguishable from start-to-start noise; the byte arithmetic (98 % of the experts are read at 64 verify rows, 87 % at 32) predicts about 0. Details in `docs/NOT-ADOPTED.md`.

## [1.14.2] - 2026-11-28

### Changed
- **Inkling-2-Mini: decode step time no longer grows with context (150k: 73 -> 31 ms per step, 37.7 -> 97.3 tok/s).** *Cause, MEASURED* (microbench of the real kernels + rocprofv3 trace, R9700 210 W): `plan_decode_attention` sized the split-KV grid from `num_sms // 8`, a count tuned for 188 NVIDIA SMs. `torch` reports 32 compute units for the R9700, so one sequence launched 32 programs, each walking ~37k keys serially at 150k context (6.7 ms and 46 GB/s per call, 8 global-layer calls per step). `sly/patch_inkling2_decode_attn.py` plans `16 * num_sms // work` splits on ROCm, uses BLOCK_N 64 on the decode launch of full layers and runs key blocks older than the relative-bias extent without masks or bias gather: 0.95 ms per call at 150k. *MEASURED* ctxbench 8k / 64k / 150k (temp 0, median of 3, control arm repeated, same 210 W cap): 99.0 / 66.2 / 37.7 -> 121.9 / 107.8 / 97.3 tok/s, steps/s 38.7 / 22.1 / 13.6 -> 42.0 / 37.5 / 31.9. Knobs `RADIANCE_INKLING2_DECODE_CTAS_PER_SM` (0 = stock plan) and `RADIANCE_INKLING2_ATTN_BULK` (0 = stock tile and masked loop). Summation order changes (greedy text diverges after 4-113 tokens, coherent). Test `sly/inkling2/tests/test_patch_decode_attn.py`, bench `sly/inkling2/bench_decode_attn.py`.
- **Inkling-2-Mini: cold long-context prefill 25 % faster (150k prompt: 66.3 -> 47.8-50.6 s TTFT).** *Cause, MEASURED* (rocprofv3, cold 150k prompt, R9700 210 W): `_rel_attention_kernel` was 48.6 s of 69.8 s GPU time (70 %; 12.2 of 27.3 s at 64k) because the prefill launch kept the masked loop over every key block. `sly/patch_inkling2_prefill_attn.py` runs the unmasked bulk loop of the decode patch in the prefill launch too (key blocks older than the relative-bias extent need no mask or bias) and sets the tile to BLOCK_N 16 / 4 warps (sweep of 16 variants, `sly/inkling2/bench_prefill_attn.py`; microbench chunk 2048 at 150k keys 173 -> ~110 ms, out/lse within 1.4e-4 of the stock launch). Knobs `RADIANCE_INKLING2_PREFILL_BULK=0` (stock loop), `RADIANCE_INKLING2_PREFILL_BLOCK_N` / `_BLOCK_M` / `_WARPS`. Summation order changes. Quality A/B on the release image set (stock vs this, temp 0): GSM8K n = 660 -0.45 pp (95 % CI -2.00 .. +1.09, McNemar p 0.70); 100 key retrieval questions in one 64k / 150k haystack: 99 -> 99 / 93 -> 99 correct.

## [1.14.1] - 2026-11-26

### Changed
- **Inkling-2-Mini: `RADIANCE_INKLING2_MXFP4_DENSE=1` is now the entrypoint default (any drafter, Inkling targets only).** The 1.14.0 default was
  `0` (lossless bf16 dense weights), but every campaign measurement ran with `1`. *MEASURED* 2026-11-26, R9700 210 W, 1.14.0 prod config:
  Mia decode prose / code 140 / 191 -> 186 / 261 tok/s (prod re-run 178 / 241), KV pool 387,121 -> 414,824 tokens. Paired quality A/B
  (D1 = DENSE=1 vs D0 = bf16): GSM8K-150 -1.3 pp (p 0.50), HumanEval+ 164 -1.2 pp (p 0.75), dNLL +0.0091 +-0.0064; pass rule (no significant
  drop, >= -2 pp on both) met, CI not narrow (n = 150 / 164, one run per arm). `RADIANCE_INKLING2_MXFP4_DENSE=0` (or empty) restores the
  lossless dense weights; an explicit value always wins. Tests `sly/inkling2/tests/test_entrypoint_defaults.py`, docs `docs/INKLING2-MINI.md`.

## [1.14.0] - 2026-11-26

### Changed
- **Inkling-2-Mini with 2-8 streams: aggregate 107/140/191 -> 214/257/333 tok/s at 2/4/8 streams (1 stream unchanged, 230 tok/s per stream).**
  *Cause, MEASURED* (rocprofv3 kernel trace, 1/2/4 streams): (1) from 2 streams the spec-verify step has 16-64 rows, the plan picks MoE
  token tile 16..64 and the HIP GEMV (tile 8 only) was skipped for the Triton prefill GEMM: `_expert_gemm` 7.8 ms/token against
  3.8 ms/token of `moe_gemv` at one stream. (2) The recipe `cudagraph_capture_sizes [1..8]` captured ONE decode graph (vLLM derives
  the request counts from the token sizes: `ceil(size / (1 + k))`), so every 2+ stream step ran eager. Fix: `hip_tile_view` runs a tile-T
  launch (T = 16, 24 ... 64) as T/8 tile-8 CTAs of the same expert (same rows, one device op each, graph safe; `RADIANCE_INKLING2_HIP_MOE_SPLIT=0` = old route),
  and the entrypoint defaults the decode graph sizes to `1..8,16,24,...,64` (`RADIANCE_INKLING2_CUDAGRAPH_SIZES`; `0`/empty = vLLM's own; an explicit
  `--compilation-config` wins; +0.4 GiB, KV 54 643 -> 53 608 tokens). Greedy gate 4/4 identical to before, single stream unchanged.
  Tests `sly/inkling2/tests/test_moe_hip_host.py`, `test_moe_hip.py` (GPU), `test_entrypoint_defaults.py`.
- **Inkling-2-Mini prefill 2.8-3.1x faster (P0 1192/1298/1288/1245 -> 3584-3713 / 4217-4366 / 4007-4113 / 3828-3900 pp/s at 1.6k/6.3k/12.6k/25k tokens, two runs).**
  *MEASURED* 2026-11-26, R9700 210 W, BetterBench `--prefill`, DFlash2, cold prefix cache, max-model-len 32768, image `ink-200c` as control.
  Four steps, each with its own arm: (1) the launch table of the NVFP4 expert GEMM is the default (`RADIANCE_INKLING2_MOE_PREFILL_CFG`,
  +64..71 %, dNLL +0.0000); (2) prefill chunk 4096 from the entrypoint for an explicit `--max-model-len` <= 131072 (`RADIANCE_INKLING2_CHUNK`, +14..16 %,
  0.8 GiB less KV; **at `--max-model-len 202752` and utilisation 0.92 chunk 4096 no longer starts**, so longer contexts keep 2048; `=0` restores 2048); (3) new expert GEMM `_expert_gemm_v2` for token tiles >= 128
  (`RADIANCE_INKLING2_MOE_PREFILL_V2`; expert GEMMs 19.7 -> 8.5 ms per layer visit; greedy gate 4/4 identical, rep 0/4);
  (4) rel-attention BLOCK_N 32 on ROCm (+7..13 %; greedy gate 2/4 identical because the summation order changed, both texts coherent,
  dNLL -0.0001, GSM8K-50 T=0 0.88 vs 0.84 control). Decode is unchanged: code tok/s over four seeds 225.2 (control) vs 227.0 (mean of
  per-run values), step 22.69 ms both. Tests `sly/inkling2/tests/test_nvfp4_expert_gemm_v2.py`, `test_prefill_cfg.py`,
  `test_entrypoint_defaults.py`, `test_patch_gfx12.py`.
- **Inkling entrypoint defaults key on the target model only, not the whole argv.** `radiance_entrypoint.sh` looked for
  `*inkling*` in every argument, so a Qwen target with an `inkling` drafter path got `RADIANCE_INKLING2_CODA_FP4=1` (and SLAK +
  adaptive k without DFlash). Now `--model X` / `--model=X` / a first positional decides; the drafter path, `--tokenizer` and
  `--served-model-name` are ignored; a local target is also Inkling when its `config.json` `model_type`/`architectures` say so (the `/model` mount) and `--reasoning-parser inkling` is a fallback signal. DFlash2 drafter pinned in [docs/INKLING2-MINI.md](docs/INKLING2-MINI.md#recommended-decode-config-dflash2-drafter-k--7)
  (`incoai/Inkling-2-Mini-DFlash2` @ `4f9088ea`, Apache-2.0, sha256 `217980ab...`). Test `sly/inkling2/tests/test_entrypoint_defaults.py`.
- **Inkling default: coda experts NVFP4 (`RADIANCE_INKLING2_CODA_FP4=1`) from `radiance_entrypoint.sh`, for every drafter.**
  Lossy, user-approved on a measured gate (<= 0.010 nats): *MEASURED* 2026-11-25, R9700 210 W, vs the exact MXFP8 run,
  KLD mean 0.0033 nats (CI 0.0026-0.0042), median 0.00025, p99 0.053, top-1 98.46 %, dPPL +0.26 %; DFlash2 code decode
  224.4 -> 233.0 tok/s (+3.9 %), step 23.26 -> 22.70 ms, greedy text diverges after ~110-220 characters.
  An explicit `RADIANCE_INKLING2_CODA_FP4=0` (or empty) restores the exact experts; other models are untouched; the
  `--entrypoint vllm` override of a harness bypasses it. Test `sly/inkling2/tests/test_entrypoint_defaults.py`.
- **The Inkling entrypoint defaults (SLAK 4096 + adaptive k 3,5,7) are drafter-aware: not set with the DFlash2 drafter.**
  `radiance_entrypoint.sh` skips them when `--speculative-config` contains `"method":"dflash"` (JSON with or without
  spaces); DSpark and no speculative config keep them, explicit env still wins. *Why, MEASURED* 2026-11-25 (image
  `ink-200`, R9700 210 W, BetterBench code): DFlash2 without the knobs 223.97 / 223.95 tok/s (5.13 tokens per update), via the
  entrypoint with them 221.46 (4.86, -1 %); with DSpark they help (173.57 vs 161.8, +7.3 %, gate 4/4). Docs: recommended
  table in [docs/INKLING2-MINI.md](docs/INKLING2-MINI.md#recommended-decode-config-dflash2-drafter-k--7). Test
  `sly/inkling2/tests/test_entrypoint_defaults.py`.
- **Recommended Inkling 2 Mini decode config: the DFlash2 drafter at k = 7** (arguments in
  [docs/INKLING2-MINI.md](docs/INKLING2-MINI.md#recommended-decode-config-dflash2-drafter-k--7)): +38 % code decode
  over DSpark, *MEASURED* 2026-11-25 on one R9700 at 210 W (BetterBench code, T 0.7, seed 42): 224.16 vs 161.96 tok/s,
  5.13 vs 3.90 tokens per update, weighted 210.70 vs 157.01, greedy gate 4/4 byte-identical. DSpark stays the fallback when
  the DFlash2 model directory is not present; the image defaults are unchanged (the drafter is a serving flag).
- **A bf16 DFlash drafter keeps its conv projections bf16 (`radiance_w4a16_postload`).** The hook requantized the 10
  `DFlashGroupedConv.kernel_projection` weights to int4 g128 whenever `RADIANCE_DFLASH_CONV_W4` was unset; the bf16
  Inkling-2-Mini-DFlash2 lost acceptance for it (5.13 -> 3.65 tokens per update, 224.16 -> 159.76 tok/s, MEASURED).
  Unset now means "only if the drafter has W4A16 layers" (the Qwen DFlash2-W4A16 drafter is unchanged); `=1` / `=0`
  still win. Check: `sly/check_w4a16_fuse.py`. This also corrects the earlier reading that DFlash2 does not win on
  Inkling: that was the int4-requantized arm.
- **Inkling 2 Mini decodes with the shortlisted drafter + adaptive k by default; NSD is opt-in again.**
  `radiance_entrypoint.sh` exports `RADIANCE_INKLING2_DRAFT_SHORTLIST=4096` and `RADIANCE_INKLING2_ADAPTIVE_K=3,5,7`
  when a serve argument names an Inkling model; explicit values (an empty one too) win, other models are untouched.
  It no longer exports `RADIANCE_NSD`, `RADIANCE_NSD_THETA`, `RADIANCE_CACTUS_DELTA`. *Why:* the earlier five-knob
  default (+5.1 %, 170.49 vs 162.2 tok/s, W2) **degrades output quality**: W3 2026-11-25, greedy gate on 4 code
  prompts, control 4/4 identical across starts, NSD profile 2/4 with visibly broken text ("binary binary in Python
  and Python and..."). Probable cause: NSD is OR-ed into the acceptance of greedy and masked draft slots whose nucleus-mass buffer
  is never written (`sly/patch_nsd.py`), so its speed gain may be partly bogus (code reading, not yet proven). Which knob costs what is measured by
  the NQ chain (not yet run). Test `sly/inkling2/tests/test_entrypoint_defaults.py`.

### Added
- **`RADIANCE_INKLING2_CODA_FP4` (opt-in, lossy): Inkling-2-Mini coda experts MXFP8 -> NVFP4 at load.** Layers 20-23 are the only
  MXFP8 tensors in the checkpoint (experts; attention and router stay bf16 / MXFP4-dense). Serving them as NVFP4 cuts 0.44 GB
  per decode step (29.6 unique experts x 4 layers x 3.73 MB; RECHNUNG ~0.7-0.8 ms of a 19.7 ms step). Quality gate
  (KLD <= 0.010 nats) and tok/s not yet measured on GPU.
- `RADIANCE_INKLING2_HIP_CTRL` / `RADIANCE_INKLING2_FOLD_INT8` log a proof line on first use (and once why they
  fall back); `FOLD_INT8` with a drafter shortlist is logged as inert. A silent knob could not be told from a dead one.
- **Inkling 2 Mini with vLLM's native DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`), opt-in by serving flag.**
  `sly/patch_inkling2_dflash2.py` carries the four Inkling points of the vendor's SGLang patch into vLLM's own
  `dflash2` speculator: capture ids are the target's layer visits ending at the final-norm visit (no DFlash `+1`),
  `selector_softcap_mode: after_correction` caps unary + edge score, and the candidate logits run through
  Inkling's logits processor (MXFP4 dense head) with the target's `embed_norm` on the draft input
  (`RADIANCE_INKLING2_DFLASH2_EMBED_NORM=0` = raw embedding). Serve with `method: dflash`, the draft dir
  (its name must contain `dflash2`), `attention_backend: TRITON_ATTN`, `kv_cache_dtype: auto`. The DSpark default
  is untouched. *Measured* (R9700 210 W, code, k = 7): 224.16 tok/s vs DSpark 161.96, see Recommended above; vendor card (H200, SGLang): acceptance length 4.80 vs 3.66 on HumanEval.
- **Inkling 2 Mini step-time knobs, both opt-in (default off, not yet measured end to end).**
  `RADIANCE_INKLING2_HIP_CTRL=1`: the loop message controllers' two `torch.bmm` per sublayer visit (hipBLASLt,
  0.92 ms per verify step in the 2026-11-23 kernel trace) run on a new batched variant of the HIP bf16 GEMV
  (`gemv_bf16_batched`, stream = grid.y); same weights, fp32 accumulation. `RADIANCE_INKLING2_FOLD_INT8=1`:
  the DSpark Markov fold weight is read as int8 + a fp32 row scale (103 -> 51 MB per Markov step, 7 per verify
  step); lossy for the draft only, the target verifies every token. Micro-benchmarks `bench_ctrl.py`,
  `bench_fold.py`. *Measured*: CPU tests only so far; projected -0.4..-0.5 ms and -0.6 ms of the 23.1 ms step.
- **Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`) on gfx1201.** `sly/patch_inkling2_gfx12.py` runs
  the model's sm120 (Triton) path on ROCm: capability gates, PDL removed, hot-path PTX rewritten to
  Triton math, hip libdevice gaps, 64 KB LDS tiles, flashinfer-free DSpark drafter (torch RMSNorm,
  Triton KV scatter). NOOP on a vLLM without `models/inkling2`.
  Recipe (DSpark k=7 `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`,
  `--reasoning-parser inkling`, `--no-async-scheduling`, graph sizes 1-8, `GPU_MAX_HW_QUEUES=1`), knobs and numbers:
  [docs/INKLING2-MINI.md](docs/INKLING2-MINI.md). The model is in no vLLM release (see *Changed*).
- **HIP expert GEMV for decode / spec-verify tiles** (`sly/inkling2/radiance_inkling2_moe.hip`, tile 8 =
  up to 8 tokens): one pass over each routed expert's weights for all its rows, NVFP4 codes as e4m3
  through `v_dot4_f32_fp8_fp8` (exact), MXFP8 unchanged. Micro-bench (rotated >300 MB pool):
  529-648 GB/s, NVFP4 3.1-3.4x and MXFP8 6.0-6.8x faster than the Triton dequant kernels; NVFP4 output
  bit-identical. `RADIANCE_INKLING2_HIP_MOE=0` = Triton.
- **HIP bf16 GEMV for the dense low-M projections, default on** (`RADIANCE_INKLING2_HIP_GEMV=0` = Triton;
  `gemv_bf16` in `sly/inkling2/radiance_inkling2_gemv.hip`): lossless (bf16 weights, fp32 accumulate), M 1..16
  alike (one `v_wmma_f32_16x16x16_bf16` per 16 weight rows x 16 K, activation rows as columns), weights
  streamed as whole cache lines through LDS with non-temporal loads, no scratch, graph-capture safe.
  Rotated-pool micro-bench at M=8: 558-596 GB/s on the big projections (Triton 547-595), 502-529 on
  wo/down/kv_ctx (Triton 482-484), 1.5x on the rnn_proj; the unembed ties (570 vs 572).
- **Inkling 2 Mini: no cooperative launch for the fused route kernel on ROCm.** A cooperative launch
  gets its own HIP hardware queue; the route kernel then alternated with the main queue 48x per step
  and on ~2/3 of the container starts every small kernel of the step hit a ~17 us duration floor
  (62 vs 31 ms per DSpark verify step, ~67 vs ~135 tok/s). The grid (<= 28 programs) is co-resident
  on any idle gfx12, which is all its spin-wait needs; asserted before the launch. Measured 4/4 fast
  starts (128-153 tok/s on a 2000-token code request) vs 4/12 before.
- **Inkling 2 Mini DSpark: launch folding, same math in fewer launches** (`sly/inkling2/radiance_inkling2_draft.py`,
  patch hooks 4j in `sly/patch_inkling2_gfx12.py`): draft RMSNorm 10 torch
  launches -> 1 (27.8 -> 3.3 us, bit exact), Markov step (cat + embedding + addmm + gate) and fold GEMM +
  softcap each in one kernel (draft Markov tail 200 -> 177 us per step), dynamic sconv taps on the low-M GEMV
  (7.8 -> 5.1 us). Verify step 30.3 -> 29.55 ms (2 starts per arm,
  gfx1201, graphs, k=7).
- **Optional drafter shortlist for Inkling 2 Mini** (`RADIANCE_INKLING2_DRAFT_SHORTLIST=<k>`, default off): Markov correction on
  the top-k base logits of each draft row only (-inf elsewhere, target output unchanged); measured -1.7 ms
  per step but fewer accepted tokens on code (acc/step 3.43 -> 2.97 at k=4096), so not enabled.
- **Opt-in int8 (Q8_0) weight GEMV for the dense projections** (`RADIANCE_INKLING2_W8=1`,
  `sly/inkling2/radiance_inkling2_gemv.hip`): lazy per-32 int8 copy of attention / output / LM-head /
  drafter projections, bf16 activations, fp32 accumulation, **M 1..16 (a DSpark k=7 verify step is M=8)**.
  The K sum runs on the matrix unit like the bf16 kernel (the old ALU kernel lost beyond M=4): the int8
  codes are widened to bf16 exactly, a wave reads a pre-tiled copy (16 rows x 64 K, one 512 B coalesced
  load per wave, no LDS) and applies each block's fp32 scale to the exact K=32 partial sum. Rotated-pool
  micro-bench at M=8: 533-585 GB/s of int8 bytes on the big projections (wo 479, kv_ctx 440: launch
  bound), 1.56-1.73x faster than the bf16 HIP GEMV for every routed shape and every M 1..16, 1.5x on the
  rnn_proj. `RADIANCE_INKLING2_W8_HEAD=0` keeps the 201024-row LM head on bf16. Default behaviour is unchanged.
  Model level (eager, no drafter, greedy top-20 logprobs, 32 prompts x 256 tokens, KLD on the reference's top-20
  up to the first token divergence): mean 0.0081, median 0.0007, p99 0.080, top-1 97.3 % for both Q8 variants
  (the lossless bf16 HIP kernels vs Triton measure 0.0148 / 0.0006 / 0.218 / 96.5 % on the 8-prompt set, so Q8
  costs no more than switching bf16 kernels); the LM head in Q8 changes nothing measurable (top-1 identical,
  KLD 3.4e-6 vs the head-in-bf16 arm). Graphs + DSpark k=7, 2000-token code request, 2 requests per start:
  109.8 tok/s at W8=1 on 3/3 starts vs 97.6 and 90.4 at W8=0 (acceptance 1.91 tokens/draft in both arms).
  Decode A/B on the final image (BetterBench, two starts each): code 151.1 / 145.9 vs 127.3 / 124.4 default, weighted 148.5 / 145.7 vs 128.1 / 126.6. One of four W8 starts died with `ILLEGAL_INSTRUCTION` at graph capture
  (a foreign 512-thread kernel, cause unexplained), hence opt-in.
- **Opt-in MXFP4 (4-bit) dense projections + lm_head for Inkling 2 Mini**
  (`RADIANCE_INKLING2_MXFP4_DENSE=1`, `sly/inkling2/radiance_inkling2_mxfp4dense.py` +
  `sly/patch_inkling2_mxfp4dense.py`). Default stays lossless bf16. Inkling keeps its dense
  projections + lm_head in bf16 (only the MoE experts are 4-bit), streaming ~4x the dense weight
  bytes of the fully-4-bit prod Qwen; this quantizes them at load time to the compressed-tensors
  MXFP4 grid (group-32 E2M1 + E8M0, RTN or a small MSE exponent search) and routes the matmul to the
  hand-written HIP W4A16 GEMV `sly/inkling2/radiance_inkling2_mx4.hip` (`RADIANCE_INKLING2_MXFP4_DENSE_MODE=gemv`,
  the default): e2m1 codes widened exactly to bf16 (byte-LUT `v_perm`), the E8M0 scale on the exact K=32 fp32
  partial sum, a pre-tiled copy read in whole 512 B wave loads, K split over waves, one launch per call, bf16
  activations (no fp8 activation quantization), no scratch, graph safe; M > 16 (prefill) dequantizes the tiles
  to bf16 per call. Only the tiles are kept (no [N, K/2] copy). `_MODE=w4a8` keeps the radiance MXFP4 W4A8
  fp8-WMMA kernel (`radiance_mxfp4_fp8.so`), `_MODE=w4a16` the fake-quant quality arm. Memory: the weights are
  quantized in `process_weights_after_loading` and the bf16 originals are released right there, before
  vLLM sizes the KV cache (2.74 GB bf16 of the attention, draft and head projections become 751 MiB of MXFP4
  tiles, the load-time proof line counts them, including the unaligned k/v slices' own tile copies; only the lm_head stays bf16 until the DSpark draft has folded it, then it is freed too).
  `RADIANCE_INKLING2_MXFP4_DENSE_MODE=w4a16` dequantizes the codes back to bf16 to isolate the
  weight-quantization quality cost. The MoE router and tiny projections (N < 256) stay bf16; the loop
  message controllers (~4% of dense bytes, batched bmm) stay bf16. A quality trade-off like Qwen's own
  4-bit, NOT lossless. Load-time quantizer on the real weights (`sly/inkling2/check_mxfp4dense_cpu.py`,
  CPU-only): 0.115 relRMS RTN / 0.112 MSE, dequant bit-exact against the format grid; the quantizable
  dense reads drop from 4.77 to 1.27 GB per step (3.76x fewer weight bytes).
  Measured (R9700 gfx1201, 210 W, graphs + DSpark k=7): kernel per call at M = 8 in a replayed CUDA graph
  (rotated > 300 MB pool) 4.5 / 6.0 / 10.3 / 10.6 / 18.6 / 22.4 us at N = 384 / 1024 / 3072 / 2304 (K 3072) /
  6552 / 8600 (105-469 GB/s of codes + scales; 1.4-2.7x the W4A8 kernel, 1.3-1.8x the int8 GEMV), lm_head
  (N = 201024) 394-452 us (544-624 GB/s, 3.0-3.5x W4A8, 2.1-2.4x int8). The old W4A8 route's flat ~29 us per call was host time
  in the eager micro-bench; in a graph it is 12.5-31.7 us. Model KLD mean 0.0176 / p99 0.179 / top-1 95.7 %
  (W4A8 0.026 / 0.34 / 96.6 %, int8 0.008): 4-bit dense stays opt-in. BetterBench code 162.4 / 161.6 tok/s (weighted 157.2 / 156.8, two starts each) vs int8 151.1 / 145.9, default 127.3 / 124.4, prod Qwen 155.
- **Opt-in adaptive DSpark verify window for Inkling 2 Mini**
  (`RADIANCE_INKLING2_ADAPTIVE_K`, `sly/inkling2/radiance_inkling2_adaptive_k.py` +
  `sly/patch_inkling2_adaptive.py`). The DSpark checkpoint's block size fixes the MAX verify window at
  k = 7 (a verify step is M = 8 rows); a shorter window (k in {3, 5}) verifies exactly the same way —
  rejection sampling is exact for any k — and reads fewer distinct MoE experts + less dense attention per
  step, so the step is cheaper (the MoE part scales with rows, the dense GEMV is weight-bound). The
  scheduler picks k per step from a running acceptance EMA (accepted tokens per step) with hysteresis +
  cooldown (no oscillation), through the native per-step `num_spec_tokens_to_schedule` seam; the override
  runs after the batch-size `dynamic_sd_lookup`, so it wins. The target's FULL decode cudagraph is captured
  only for the config verify width (q=8); the patch also captures the adaptive widths (q=4/6) so a shorter
  window replays a FULL graph instead of falling to the ~2x slower PIECEWISE route. The knob is a comma list
  of k's, each in {3, 5, 7}, at most three entries (`"3,5,7"` adaptive, `"5"` fixed); default off = k = 7
  unchanged. NOOP on a vLLM without `models/inkling2`.

### Changed
- **vLLM base moved to main@1bdc437 for Inkling 2 Mini support.** No release up to v0.34.0 carries
  `KVCacheLayerConfig` / `MambaManager.layer_config` (`v1/kv_cache_interface.py`), which Inkling 2 Mini
  needs, so the image builds that commit (merged upstream PR #69028) instead of a tag. `ARG VLLM_REF`
  is the official pin (Renovate `git-refs` digest); `VLLM_VERSION=0.34.0` stays as the last release the
  commit descends from and still stamps the wheel and the image labels. Every CI consumer (patch dry
  run, constraints replay, stack resolver, aiter contract) reads the same ref through
  `ci/read_pins.py --vllm-ref`. A release image keeps the plain `<version>-rocm10.1` tag; only a
  `vllm_ref` dispatch override of the pin gets the `-vllm<sha9>` spike suffix.
- **aiter 0.1.28.post1 -> 0.1.29.post1** (the new base's sanctioned stand, derived by
  `ci/resolve_stack.py`), flydsl 0.4.2 -> 0.5.0 with it. The torch/triton/torchvision trio is unchanged
  (2.13.0 / 3.8.0+git669b31ac / 0.28.0). `constraints.txt` resolves against main's requirements and the
  generated Renovate caps follow (compressed-tensors 0.20.1, tensorizer 2.12.1,
  mooncake-transfer-engine-rocm 0.3.14 now exact-pinned). vLLM's own ROCm base builds on python 3.14;
  this image stays on 3.12, which main's `requires-python = ">=3.11,<3.15"` allows — the resolver now
  gates on that instead of on the base image's interpreter (warning, not a red check).
- **Eight production patches re-anchored to main@1bdc437, behaviour unchanged** (dry run: 191 hunks
  apply, pass 2 all NOOP, no loop patch skipped; three more apply again as a cascade, last bullet):
  - `patch_skinny_gemm`: the ROCm platform import gained `on_rdna4`; the hook keeps its place ahead of
    upstream's skinny branches (which now include an M 5..8 swmmac path on RDNA4).
  - `patch_gdn_lazy`: `get_kv_cache_spec` became `get_kv_cache_config` + `MambaManager.layer_config`;
    the lazy stash count hooks the same argument. The GDN builder now passes `num_speculative_blocks`
    to `mamba_get_block_table_tensor` explicitly (0.34 read it off the KV spec), so it follows the lazy
    count too — otherwise the block table is sliced 1+k wide while the cache reserves 1+1 and column 1
    is no longer the stash. Inert unless `RADIANCE_GDN_LAZY=1`. The mamba_utils kernel anchors only
    changed a comment / docstring wording.
  - `sly/patch_quark_mxfp4`: the MXFP4 kernel list gained a CUDA batch-invariance filter; the aiter fp4
    GEMM import moved from `kernels/linear/mxfp4/aiter.py` into `_aiter_ops.py`. The op-registration
    gate hunk is native upstream now (`register_ops_once` gates on CDNA **or** RDNA) and reports SKIP.
  - `sly/patch_w4a16_tiles`: the skinny limit became `_max_skinny_batch_size()`; the apply op gained a
    scale/zp carrier argument.
  - `sly/patch_fused_norm_quant` / `sly/patch_w4a16_fuse`: upstream deleted `qwen2_moe.py` and
    `qwen2.py` — `Qwen3NextMLP` is now `Qwen3MoeMLP` (qwen3_moe.py) and the drafter's `Qwen3MLP` lives in
    qwen3.py; the hooks follow the classes (same forward bodies). The V2 runner's drafter block gained
    `free_unused_weights()`; the post-load hook keeps its original scope.
  - `sly/patch_embed_host`: the loader's weight-processing tail is wrapped in a try/except now; the
    offload still runs after it, before `gc.collect()` / `model.eval()`.
  - `sly/patch_adaptive_width`: the scheduler inlined `num_draft_tokens` into `num_rejected`; the
    observe hook reads the same locals. **Not dropped**: `RADIANCE_ADAPTIVE_WIDTH=perseq` is in the
    production launch. The NOT-ADOPTED entry of 2026-11-20 (avab) rejects vLLM's *native*
    `enable_adaptive_verification`, a different mechanism.
  - `sly/patch_embed_int8`, `sly/patch_nvfp4_compile_key`, `sly/patch_graph_knob_keys` apply again once
    the two patches above install their `compile_factors` lines (they were cascade failures).

### Fixed
- **NSD (`RADIANCE_NSD=1`) no longer accepts wrong tokens on greedy rows and masked draft slots (all models).** The
  nucleus-mass kernel never writes the buffer entries of greedy rows and `-1` placeholder slots (`new_empty`), but the
  rejection kernel OR-ed `mass <= theta` into `accepted` for them anyway, so uninitialised memory could accept a
  token that is not the target argmax (greedy) or sit behind a placeholder. Fix in `sly/patch_nsd.py`: the OR only
  applies to sampled rows with a real draft (`& is_valid_draft & (temp != 0.0)`), and the buffer starts at `+inf` (never in the
  nucleus). The patch upgrades a tree that carries the old NSD hunks. Tests: `sly/tests/nsd_garbage_check.py` (Triton
  interpreter; fails on the old code, 4 mutants checked). Any earlier NSD measurement (tok/s, acceptance, output text) is
  suspect and needs a re-run; NSD stays opt-in.
- **Qwen production profile crashed at KV-cache init on the vLLM main base** (`AttributeError:
  'MambaSpecDecodeGPUContext' object has no attribute '_radiance_kv_cfg'`, `mamba_utils.py
  initialize_from_forward_context`): main declares the context with `@dataclass(slots=True)`, so the lazy-GDN
  glue (`patch_gdn_lazy.py`, runs on every start, not only with `RADIANCE_GDN_LAZY=1`) could not store its five
  attributes. They are now declared as dataclass fields (idempotent hunk). Found by the acceptance gate of PR #259
  (run 45237859572, ink-k8) right after the `apply_flattened` crash below; CPU test
  `sly/tests/test_gdn_lazy_ctx_slots_cpu.py` runs the patch on verbatim copies of the three upstream files.
- **Qwen production profile crashed in `profile_run` on the vLLM main base** (`AttributeError: 'tuple' object
  has no attribute 'ndim'`, `Qwen3MoeMLP.down_proj`): main routes every linear layer through
  `apply_flattened(fn, x)`, which reads `x.ndim` before the quant method runs, and the
  `RADIANCE_FUSED_NORM_QUANT=1` hooks hand the W4A8 GEMMs a `(q, scale)` tuple. New
  `sly/patch_linear_carrier.py` passes the tuple (always a 2D token batch) straight to the kernel; NOOP on a
  vLLM without `apply_flattened`. Found by the acceptance gate of PR #259 (run 45225663768, ink-k7); the
  patch dry run only checks anchors and could not see it. Tensor inputs are unchanged.
- **Qwen on the vLLM main base: decode -3..-5 % (four categories) and prefill -6 % (8k/16k) against 1.13.4, fixed** (`sly/patch_qwen35_legacy.py`).
  *Cause, MEASURED* (1.14.0 release check; same-window control `1.13.4` twice: noise <= 0.3 %): vLLM main@1bdc437 routes Qwen3.5 on ROCm to a new
  eager model (`vllm/models/qwen3_5/amd`, own decoder `forward` and `Qwen3_5RMSNorm`) and lists the architecture in
  `default_breakable_cudagraph_architectures()`, which turns `torch.compile` off (engine `mode NONE`). Every radiance hook sits in the legacy
  `qwen3_next.py` layer, so `radiance::add_rms_quant` never ran and the A-tiled prefill GEMMs lost their tiled inputs; the greedy gate was
  0/4 identical to 1.13.4. The patch keeps the legacy model and `torch.compile` for Qwen3.5 on ROCm (`RADIANCE_QWEN35_AMD=1` = upstream model).
  With the patch (overlay on the same image, one change): decode per category -0.1..+0.3 %, prefill 2k/8k/16k +6.2/+0.3/+0.5 %, greedy gate 4/4
  identical to 1.13.4, GSM8K-50 49/50 = prod. NOOP on a vLLM without `vllm/models/qwen3_5`. Tests `sly/tests/test_qwen35_legacy_patch_cpu.py`.
- **The MXFP4 aiter fallback op name** (`sly/mxfp4/radiance_mxfp4.py`): main renamed
  `torch.ops.vllm.gemm_with_dynamic_quant` to `rocm_aiter_mxfp4_gemm_dynamic_quant`. The dispatch
  resolves whichever name the installed vLLM registers, so the sub-MIN_M / non-W4A8-layer fallback
  keeps working on both bases instead of raising inside the custom op. TDD:
  `sly/tests/test_mxfp4_aiter_op_name_cpu.py` (RED against the old name only, GREEN here).

- **`patch_adaptive_width`: graph start no longer dies with `NameError: max_decode_tokens`** on the
  main base. The re-anchored hunk still passed the old `_init_candidates` local, which main removed;
  every start with CUDA graphs and `RADIANCE_ADAPTIVE_WIDTH` (production) failed at engine init. The
  cap is now `max_num_reqs * decode_query_len`. New gate in the patch dry run,
  `ci/check_new_names.py`: a patched file may not read a name its scope cannot resolve (stdlib
  `symtable`; only names a patch introduced are reported).

### Removed
- **KVCACHE=ram/disk (KV tiering) is unsupported on this base until ported.** main@1bdc437 rewrote the
  offloading connector scheduler (the per-group `SchedulerOffloadConfig` / `RequestGroupState` classes
  are gone, 2671 -> 1748 lines) and removed the eagle-group annotation from `kv_cache_utils.py`; 9 of
  the 14 launcher patches need a port, not a re-anchor. They are listed in `ci/kv_dryrun_skip.txt` and
  the dry run reports them as SKIP. Production is unaffected: `KVCACHE` defaults to `off` and the
  docker-vllm7 launch does not set it. A tiering launch fails loudly at container start (those patches
  are fatal there) instead of running half-patched.

*Measured, Inkling 2 Mini (one R9700, 210 W, vLLM main@1bdc437, BetterBench single-stream decode, 65,536 context, prefix caching
off, graphs, k=7, seed 42, image `ink-k3`, two container starts): weighted 126.7 / 126.6 tok/s; chat 90.3 / 90.1, code 125.6 / 125.3,
file_edit 154.5 / 154.4, json 152.6 / 152.3, math 140.5 / 140.2, prose 91.3 / 91.3, reasoning 110.7 / 110.7, summarization 148.8 / 148.8;
step ~30 ms in every category, code 3.74 tokens per update. Before the cooperative-launch fix (`ink-k2`): code 62.9, weighted 62.0.
Per-category table (default and W8 on `ink-k5`) and the pending MXFP4 dense run: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#inkling-2-mini-on-gfx1201-2026-11).*

*Measured, production Qwen on this base: not yet — CPU CI only (patch dry run 191 hunks / pass 2 all NOOP, constraints 212 packages
resolved, CPU suite 246 passed / 595 skipped, aiter + attention-metadata contracts green, resolve green). No GPU window has run the
Qwen production launch on main@1bdc437, so no throughput / tokens-per-update / per-category numbers exist for it; the accept gate is
the next step before a release.*

## [1.13.4] - 2026-11-19

### Fixed
- **Two vLLM 0.34 request-time drifts that the accept gate flags (found by the marker audit of the
  1.13.3 prod startup, after the owner-ordered release-readiness check):**
  - **Lookup draft self-disabled** (`sly/radiance_lookup_draft.py`): 0.34's `speculator.draft_logits`
    is a `DraftLogitsCache` object (`.values` in head_dtype bf16, `.row_mapping` None for replicated
    TP=1), not the float32 tensor 0.32 exposed -> `dl.dtype` raised `AttributeError` and the lever
    logged `off after an error` (a forbidden gate pattern). The override now resolves `.values`,
    accepts bf16, and declines sharded caches (row != slot indexing). A plain tensor still works
    (0.32); `Tensor.values` is a method, so the resolver keys on `isinstance(torch.Tensor)`.
  - **Drafter attention tune declined** (`sly/radiance_attn_drafter.py`): 0.34 hands the DFlash
    drafter's TRITON_ATTN an fp8 query (q/k/v all e4m3); the gate only accepted bf16 q, so the tune
    never engaged and the required `drafter attn plan:` log never appeared. The gate now accepts fp8 q
    (with `q_descale`), and the launch wires `Q_IS_FP8=True` + `q_scale=<q_descale>` into vLLM's own
    `kernel_unified_attention` (only the launch shape is ours; `USE_FP8_Q_DESCALE` auto-derives from
    `KV_QUANT_MODE==1`, TILE=32 already satisfies the fp8 P@V dot, stages=2 mirrors the stock fp8
    head-128 launch). bf16 q is unchanged.
  - TDD: `sly/tests/test_vllm034_request_drifts_cpu.py` (8 tests) RED against 1.13.3, GREEN here;
    full suite 303 passed, 27 skipped; patch dryrun 183 hunks pass 2 NOOP.

## [1.13.3] - 2026-11-19

### Fixed
- **DFlash prefill-skip hook on vLLM 0.34 (`sly/patch_dflash_prefill_skip.py`):** the 0.32 anchor
  (`num_reqs` / `num_target_tokens` back to back) migrated into `_prepare_graph_replay` in 0.34, so
  the hook landed in the wrong function and referenced its absent `is_profile` local -> `NameError`
  in the first dummy run, engine crash loop (local prod test of 1.13.2; prod reverted to 1.12.0).
  The hook now anchors on 0.34's `propose` opening (with the dp_sync clamp), where `is_profile` is a
  parameter; the <= 0.32 shape is kept. A static scope audit of every patch-injected line against
  the 0.34 tree (function locals + module globals + builtins) finds no further unbound names; the
  cactus prompt-length plumbing and the skip helper's InputBatch attributes verified present in 0.34.
  Dryrun 183 hunks pass 2 NOOP; `test_dflash_prefill_skip_cpu.py` 11 passed.

## [1.13.2] - 2026-11-19

### Fixed
- **Adaptive verify width on vLLM 0.34 (`sly/patch_adaptive_width.py`):** the injected
  `_radiance_aw_extra_descs` call referenced the `capture_sizes` / `max_cg_capture_size` locals that
  0.34's restructured `_init_candidates` removed -> `NameError` at KV-cache init, engine crash loop
  (found in the owner-ordered local prod test of 1.13.1; prod reverted to 1.12.0). The 0.34 shape now
  derives the decode token counts from the built descriptors and the cap from
  `decode_cudagraph_capture_max_tokens(compilation_config)`; the <= 0.32 shape is kept. Audited the
  patch's other 0.34 call sites (scheduler hooks, dispatch guard, mamba_hybrid capture): names in
  scope. Patch dryrun 183 hunks, pass 2 all NOOP; patched cudagraph_utils parses.

## [1.13.1] - 2026-11-19

### Fixed
- **vLLM 0.34 import rename in `sly/patch_quark_mxfp4.py`:** the injected RDNA gate now imports
  `is_aiter_found_and_supported_on_rdna` (0.34 renamed `..._on_rdna4`, covering gfx11 + gfx12).
  With the old name the `quark_online_quant` plugin, the radiance load hook and the model-registry
  inspection subprocess all died at startup on the 1.13.0 image (engine crash loop). Verified in the
  image (CPU + GPU enumeration): `load_general_plugins()` and the registry import succeed, all radiance
  hooks install. Known open port: `radiance_draft` (dynamic draft) still imports the removed
  `vllm.v1.spec_decode.llm_base_proposer` and fails soft (dynamic draft disabled, stock k); the 0.34
  speculator architecture (`v1/worker/gpu/spec_decode/dflash2/`) needs a real port, not a rename.

## [1.13.0] - 2026-11-19

### Added
- **KV-cache: the RAM-tier eviction policy is now an env knob (`KVCACHE_EVICT_POLICY`), with ARC available as an opt-in.** `serve-mxfp4.sh` injects `KVCACHE_EVICT_POLICY` (default `lru`, the stock behavior) into the `--kv-transfer-config` at launch for **both** `KVCACHE=ram` and `KVCACHE=disk`; `arc` (vLLM-native) keeps a twice-seen prefix in its frequent set and matters where the RAM tier is the retention boundary. *Measured* (R9700, RAM-only A/B, `ci/tier_ab.sh`, production checkpoint + warm compile cache, RAM tier 4 GiB ≈ 296 chunks, reused main + one flush round of 24 concurrent bursts sized to overflow the tier): `arc` serves the recurrent main across the flush burst where `lru` recomputes it — `external_kv_transfer` **+28,160** vs `lru` **+14,080**, flush-resume TTFT **6.14 s → 0.98 s** (~6×). Ran at the box's standing **210 W** cap (the harness reads power, not sets it; AGENTS.md mandates 300 W for A/Bs) — the delta is a 6× TTFT / 2× token gap, not a thin margin, so the cap does not affect the conclusion. Kept **opt-in** (default stays `lru`) until the production launch is re-decided. Earlier all-null runs were a test-sizing bug (burst below tier capacity), not a policy null; the sizing rule and the 1/2/4 GiB sweep are in [docs/TECHNICAL.md](docs/TECHNICAL.md#kv-cache-ram-tier-eviction-policy-kvcache_evict_policy-unreleased).
- **KV-cache effectiveness consumers: `kv-cache/tools/kvvalidate.py` and `kv-cache/tools/tierreport.py`** (ported from zzpanic's `qwen3.6-vllm-gfx1201-launchers`, adapted to the 0.32.0 metric surface). `kvvalidate.py` answers "is the cache working" (names the regime so a cold engine is not misread as dead, runs the five invariants, shows where prompt tokens came from); `tierreport.py` answers "is my tier the right size" (sizing verdict + layered-cache value). Both are read-only, stdlib-only, and run against a live `/metrics` or a saved snapshot. The 0.32.0 surface dropped the token-granularity hit counter, so token-based hit figures degrade to `UNKNOWN`/`n/a` rather than reporting a false value; the load-bytes, lookup, promotion, capacity and regime figures are unaffected. *Measured* (inference host, disk-tier container live `/metrics`): `kvvalidate.py` reports `lookup_partition` PASS (served 2 + short_result 7 + deferred_backend 138 = 147 = `lookup_calls`), `promotion_refused` PASS, and correctly `UNKNOWN` for the token-granularity `cpu_equals_external` and the two on-disk checks against a saved snapshot; the synthetic 0.32.0 fixture (`kv-cache/tools/fixture-metrics-032.txt`) verifies the same parsing offline. The prompt-source attribution reads both spellings of the counters (`…_by_source` and `…_by_source_total`), so the breakdown (local_compute / local_cache_hit / external_kv_transfer) populates on the native suffix-less surface and on the `_total` names the patched image still exports. Re-verified live on the RAM tier: `kvvalidate.py` exits 0 with `UNKNOWN` (never `FAIL`) for the lookup counters that only the disk patches emit, and `tierreport.py` fills the attribution table from the same scrape.

### Fixed
- **Cactus length fade now counts the total sequence length (prompt + output), not the output length** (#164,
  `sly/patch_cactus.py`). In the long-context agent regime (130k-170k-token prompts, every turn a new request with
  < 4096 output tokens) the output-length fade never engaged, so the full delta 0.5 applied and Cactus lock-in still
  happened under the fade+cap default. The kernel now fades over the absolute position `pos`; knobs and defaults are
  unchanged (`RADIANCE_CACTUS_FADE_START=4096`, `RADIANCE_CACTUS_FADE_END=16384`, `END=0` = no fade) but count sequence
  tokens. Sequences beyond `FADE_END` run bit-exact stock (`req_delta == 0` keeps the stock comparison); short-prompt
  requests (BetterBench, chat) are unchanged while prompt + output < `FADE_START`. A launcher re-run upgrades
  1.9.0-1.12.0 images in one pass; the prompt-length plumbing stays as the fade switch. *CPU-verified*: Triton-interpreter
  kernel check (prompt 130000 + output 10 == stock, prompt 100 + output 100 full delta, fade vs float64 reference),
  upgrade from the 1.12.0 / 1.9.0-1.11.0 forms byte-identical to a fresh apply, idempotent.
  *Measured* (bench164, R9700, 210 W, image 1.12.0 + patched kernel, one Hermes agent turn on a 105k-token context,
  xhigh, T 1.0, max 4096 tokens, 32 seeds; bad = loop or stuck at ~100 % acceptance): **Swift-1.5** (production)
  stock 6/32, fade+cap default 15/32 (Fisher p = 0.032 vs stock), **this fix 8/32** (p = 0.76 vs stock); agent-turn
  decode 65.5 / 79.5 / 67.7 tok/s (the turn now runs at stock speed); BetterBench 0.6.1 decode-only 140.4 / 146.9 /
  **146.9** tok/s (short requests keep the full gain); issue brief at xhigh 0/16 loops for stock and default.
  AMD Quark: the default did not loop more than stock there (4/16 = 4/16), so the change costs that model its
  +17 % agent-turn gain without a loop benefit.

## [1.12.0] - 2026-11-12

### Added
- `RADIANCE_CACTUS_ESCAPE` (default `0` = off, opt-in, range `[0,1]`, outside = startup error): escape
  mixture against Cactus repetition lock-in (#164). With probability `eps` the exact stock
  acceptance test runs instead of the Cactus test (same uniform), so per-step acceptance is
  `(1-eps)*min(1,h/p) + eps*min(1,q/p)` and the per-step output is exactly
  `(1-eps)*out_cactus + eps*q` and every token keeps at least `eps` of the stock rejection chance —
  including the absorbing corner `q >= 1/(1+2*delta)`, `p <= h`, where the plain rule accepts with
  probability 1 and neither the length fade (loops starting before 4096 output tokens, e.g. agent
  turns on long contexts) nor the cap (probabilistic drafter at `p <= h`) provides an escape.
  `eps=1` or `delta=0` is bit-exact stock; `eps=0` leaves the current fade+cap behaviour untouched.
  The threshold hunk upgrades the stock, 1.5.1-1.8.1 and 1.9.0+ shapes in one pass (launcher re-run
  on an older image). *CPU-verified*: fresh/idempotent/upgrade apply on the pinned vLLM 0.32.0,
  output-distribution and escape-floor identities (max error 2e-16 over 4000 random pairs), kernel
  acceptance vs a float64 reference in the Triton interpreter (`sly/tests/test_cactus_escape_cpu.py`,
  `sly/tests/cactus_escape_kernel_check.py`), fade/cap regression at `eps=0`, closed-form simulation
  (`sly/tests/cactus_escape_sim.py`: in the loop-attractor chain at q=0.99, p=1.0 the plain rule
  locks in 100 % of runs, the eps=0.25 mixture 7.5 % with mean escape at step ~123, stock 2 %).
  GPU-validated (#164 repro + AMD Quark stock-model control, R9700 210 W): on raw Cactus (fade/cap off)
  eps=0.5 cuts loops 12/16 -> 4/16 (75 % -> 25 %, Fisher p=0.012) at ~36 % decode cost, eps=0.25 gives 9/16
  (directional); on the fade+cap default no measurable extra loop reduction (already at the stock loop rate)
  at ~2-4 % cost; the eps=0 path is bit-exact with no measurable overhead. Default off (opt-in). README
  stability ladder added (default fade+cap; +ESCAPE for a lock-in guarantee; DELTA=0 for max exactness).
  Analysis, attempt history and GPU test plan:
  [docs/ANALYSIS-164-cactus-looping.md](docs/ANALYSIS-164-cactus-looping.md); decision record:
  [docs/CACUS-STABILITY-DEFAULT.md](docs/CACUS-STABILITY-DEFAULT.md).

### Changed
- Draft-head quantisation (`RADIANCE_FAST_DRAFT=1`, opt-in, default off) uses less startup memory:
  `_head_is_empty` scans the weight in 8192-row chunks instead of materialising a full-table
  `abs().max()` temporary (the fp8 byte check and float signed-zero semantics are preserved, and a
  zero-row head no longer raises), and `_quantize_head_now` releases loader temporaries with
  `torch.cuda.empty_cache()` before the pack allocations (skipped while a CUDA stream is capturing)
  and packs in 1024-row instead of 8192-row chunks, bounding the peak temporaries inside startup
  memory profiling. Ported from ggz14 `2ec647c` (mirror PR #231). *Not measured on GPU here:*
  CPU/syntax verification only (`sly/tests/test_drafthead_head_is_empty_cpu.py`, 10 cases: bf16
  zero/nonzero/signed-zero/NaN, fp8 byte check incl. the 0x80 signed-zero byte, non-zeros past the
  first chunk, zero rows); no GPU window was spent on this opt-in path. The default start is
  untouched.

### Fixed
- `DRY_RUN=1` on `serve-mxfp4.sh` no longer removes a running container of the same name: the
  leftover-container cleanup (`"$RUNTIME" rm -f "$NAME"`, docker only) ran before the flag was
  consulted, so a dry run tore down the live server whose command it was meant to be compared
  against. The cleanup is now skipped whenever `DRY_RUN` is non-empty, matching the script's
  existing dry-run convention; podman is unaffected (`--replace` on the real run only). Ported from
  ggz14 `08fc42d` (mirror PR #231; upstream reproduced/verified on docker 29.8.2). *CPU-verified*:
  `sly/tests/test_launcher_dry_run_cpu.py` executes the launcher's actual cleanup line with
  recording stub runtimes (docker removes without DRY_RUN, keeps the container under DRY_RUN=1/0;
  podman never removes) and scans all `serve*.sh` for unguarded `rm -f "$NAME"`. Host-side launcher
  only — not copied into the image.

## [1.11.0] - 2026-11-09

### Added
- `RADIANCE_LMHEAD_HOT=<rows.json>` (+ `RADIANCE_LMHEAD_HOT_FMT=fp8|bf16`, default `fp8`, opt-in; needs
  `RADIANCE_LMHEAD_INT4=1`): the listed vocabulary rows keep their original head weights (bf16, or e4m3
  with one fp32 scale per row). A second small GEMV computes their logits and overwrites the int4 logits;
  all other rows are bit-identical to today. Env unset = no extra memory, no extra launch. TP = 1 only.
  *Measured* (simulation, paired, 95 % CI excludes 0, not a GPU run): −13.8 % KLD against the bf16 head
  with the 8k hottest rows in bf16, −14.0 % with 32k rows in fp8. *Measured* decode cost (R9700 210 W,
  conc 1, 8k bf16 rows, DFlash2): +0.7 % wall time per verify step (35.67 → 35.93 ms), rocprofv3 ~300 µs of
  a 34 ms step; the drafter shares the head, so the extra GEMV runs 2.1× per step.
- `RADIANCE_LMHEAD_HOT_DRAFT=0|1` (default `1` = unchanged): `0` keeps the DFlash2 drafter's head call
  (`LogitsProcessor.get_top_k_tokens`) on the pure int4 logits, so only the target's logits pay for the
  hot rows. Accept-length effect not measured yet.

### Fixed
- `RADIANCE_MXFP4_HOIST_QUANT=1` no longer lets a row-major activation take the A-tiled GEMM path
  through a stale `data_ptr` registry entry (#223: NaN logits at prefill for prompts > 512 tokens whose
  length is not a multiple of 256, sampled as token id 0, "!"). `mxfp4_linear_pq` has a new `allow_tiled`
  argument (default `True`); the hoisted branch passes `False`. *Measured* (R9700 210 W, TP=1,
  `HOIST_QUANT=1` + `TILED_OPROJ=1`, 24 prompts of 987-1953 tokens, none a multiple of 256, `logprobs=1`
  which vLLM rejects with HTTP 400 on NaN): **4/24 NaN on 1.10.0 without the fix, 0/24 with it**.
- **Disk KV-cache mode (`KVCACHE=disk`) patches now apply on vLLM 0.32.0 (the image's pin).** The disk-mode patches were written against a transitional vLLM commit and did not apply on the 0.32.0 release tree, so enabling disk mode silently ran without the fs fan-out, tier-report, lookup invalidation, failed-load forget, and miss-deferral instrumentation. The applied set is the six in `kv-cache/disk_patches.txt` (incl. `debug_instrument`) plus `patch_offload_instrumentation` (applied in the shared FATAL section); all are re-anchored to 0.32.0 (with the 0.30-era shape kept as a defensive `apply_any` fallback). The tier-report is reduced to the portable sizing verdict — P3 filesystem size (capacity/used/occupancy) and P4/P6 eviction/reuse histograms — while P1 attribution, P2 per-batch transfer, and P5 stall are delegated to vLLM's native `TieringMetricsTracker` (which 0.32.0 ships). `patch_offload_promotion_wallclock` (promotion-refusal + wall-clock timing) is built on the old `self._stats` surface and its `skip_if_upstream` gate exits on both 0.30.0 and 0.32.0 (both ship the tracker), so it is a no-op on every supported pin: it is moved to `ci/unused_patches.txt` and dropped from the container-start prelude (the tracker's READ_TIME/WRITE_TIME cover the per-job time dimension). No behaviour change to the default start; disk mode is opt-in. *Not measured:* no tokens/update movement — this is instrumentation/behavior correctness for the opt-in disk tier, not a decode-speed change.
- **Disk fan-out: a multi-batch load no longer reports a wrong loaded-prefix.** The 0.32 load path fans a job into per-batch `load_task` closures, each of which recorded a *within-batch* `num_succeeded` to `self._load_progress[job_id]`; `get_finished_jobs` reads that value as a *global* contiguous prefix and slices `successful = load_keys[:n]`. With more than one batch, the last writer won and `successful` could include blocks that were never loaded, so a failed load marked good blocks as misses and served stale primary-tier KV. Each batch now records its failure as a global prefix (`batch_start + num_succeeded`) and keeps the minimum across all failing batches (guarded by a lock, since batches run on separate pool threads).
- **Disk failed-load: the per-job key map no longer grows without bound.** The 0.32 variant popped `_radiance_load_keys` only in the failed-load branch, so every successful load (the normal case) left its entry behind, leaking one map entry per completed job. The map is now drained in the outer `get_finished_jobs` loop for every finished job; the forget of the failed subset is unchanged.
- **Known limitation (not fixed):** the fan-out and lookup-invalidation "0.30" fallback variants are anchored on the pre-0.30 `block_ids`/`block_ids` shape. Real vLLM 0.30.0 already uses `chunk_ids` (and lacks `_job_block_counts`), so on a 0.30.0 image those two patches' store paths do not apply and the disk tier falls back to the stock single-task load/store path (safe, no fan-out). The 0.32.0 pin (production) is unaffected; the `apply_any` fallback is kept for pre-0.30 trees.

- **Disk KV-cache mode: the container no longer aborts at engine init on the widened stall histogram.** `patch_offload_instrumentation.py` widens `LOOKUP_ASYNC_DELAY` past 10 s so long stalls stop hiding in `+Inf`; both of its replacement shapes re-listed `5, 10` before the extension, so the tier's bucket ladder came out as 19 entries with `5, 10` twice — `prometheus_client` rejects it and the start died with `ValueError: Buckets not in sorted order` before health. The ladder is now 17 strictly ascending entries (`0.0001 … 600`) on both the 0.30 and 0.32 shapes, and `ci/check_disk_tier_cpu.py` asserts every widened ladder is ascending, so this class of overlap regression is caught on CPU. *Measured*: before — `ValueError: Buckets not in sorted order`, container exits before health (inference host, disk-tier container on the 1.10.0 image); after — CPU-verified on fresh 0.30.0 and 0.32.0 trees (17-entry ladder, ascending, hi 600 s).
- **Disk-tier harness (`ci/test-disk-tier.sh`): a container that dies during bring-up no longer reports PASS.** `wait_healthy` returned non-zero when the container exited or timed out, but all three callsites ignored the status, so the harness kept issuing requests to a dead server and finished with `RESULT: PASS` / exit 0 — a green CI gate on a run that never started. Each callsite now aborts through `die`, so a bring-up failure exits 1 instead of running the remaining phases against a dead server. *Measured*: the disk-tier run that aborted with `ValueError: Buckets not in sorted order` printed only PHASE 1 and exited 0.
- **Disk KV-cache mode: the CPU-tier occupancy gauges no longer kill the engine on the first request.** `patch_offload_instrumentation.py` reports the CPU tier's evictable/free fractions — the headroom `prepare_store()` admits against — by reading the manager's counters, but the hunk used the pre-0.30 names `_num_blocks` / `_num_evictable_cache_blocks` / `_get_num_free_blocks()`. Both supported pins name them for chunks (`_num_chunks`, `_num_evictable_cache_chunks`, `_get_num_free_chunks()`), so `get_stats()`, which runs every engine step, raised `AttributeError: 'CPUPrimaryTierOffloadingManager' object has no attribute '_num_blocks'` and the engine died on the first completion. The hunk now reads the chunk counters; the gauge values are the same ratios. `ci/check_disk_tier_cpu.py` also cross-checks every `self.<attr>` a disk-patch hunk reads against the vLLM file that hunk patches (names the patches assign are exempt), so this class of stale-anchor crash fails on CPU: the pre-fix hunk reports `missing: _get_num_free_blocks _num_blocks _num_evictable_cache_blocks`. *Measured* (inference host, disk-tier container on the 1.10.0 image): before — `AttributeError ... _num_blocks` in `get_stats`, `POST /v1/chat/completions` 500 with `EngineDeadError`, engine exits; after — bring-up healthy and the request phases run to completion.
- **Disk-tier harness (`ci/test-disk-tier.sh`): an error response is now a hard failure.** `resp` and `acc_resp` wrote whatever the server answered, so a dead engine returning `{"error": ...}` printed a bare `KeyError: 'choices'` from the inline parser, the remaining phases ran against the dead server, and the harness still exited 0. Both helpers now require `"choices"` in the body and abort through `die` otherwise. *Measured*: the run that died with the `AttributeError` above wrote `{"error":{"message":"EngineCore encountered an issue...","code":500}}` at the first capture and exited 0; it now exits 1 there.

- **Disk KV-cache mode: the tier-report metrics no longer kill the engine on the first request.** `TierReportMetrics.TIER` was the bare string `"tier"`, so `labelnames=TierReportMetrics.TIER` registered the label set as that string — whose `len` is 4 (`t`,`i`,`e`,`r`) — and the connector's `_get_prometheus_metric` asserts `len(labelnames) == len(labelvalues)`: every 1-label tier-report emission raised `AssertionError: Metric vllm:kv_offload_tier_occupancy_ratio expects 4 labels, got 1` inside `get_stats`, which runs every engine step, so the first completion 500'd and the engine shut down. `TIER` is now the tuple `("tier",)`; `ci/check_disk_tier_cpu.py` asserts every `labelnames=` in the disk patches is a tuple rather than a bare-string constant (the pre-fix patch reports `bare-string labelnames: TierReportMetrics.TIER`). *Measured* (inference host, disk-tier container on the 1.10.0 image): before — `AssertionError ... expects 4 labels, got 1`, `POST /v1/chat/completions` 500, engine exits 7 s after health; after — the disk-tier harness runs to `RESULT: PASS` with zero `AttributeError`/`Traceback` lines in the engine log.
- **Disk-tier harness (`ci/test-disk-tier.sh`): the engine's own log is now captured while it runs.** The harness snapshotted `docker logs` only at phase boundaries, and this docker CLI has no `-a`, so when the engine died during a request phase the traceback was lost and the failing `docker logs` pipeline aborted the script with no message and exit 0. `start()` now follows the log (`docker logs -f` into the phase's log file), `ok_resp` tails that file, and the request `curl`s tolerate a dead connection so the empty body reaches `ok_resp` and exits 1 with the root cause printed. *Measured*: the run that died with the label assertion printed only `>> baseline long-prompt TTFT ...`, left `resp_before.json` at 0 bytes and exited 0.

- **Disk KV-cache mode: the drop-site classifier no longer reads a field only a skipped patch adds.** `patch_offload_debug_instrument.py`'s v2 drop-site hunk separates a by-design zeroed-out block (SWA/Mamba/SSM) from a genuine stale one by reading `group_config.is_mamba_group` — but that field only exists where `patch_mamba_stride.py` adds it, and that patch self-skips on vLLM ≥ 0.30 (`requires_cow_source`: upstream already retains Mamba states per checkpoint, so `RADIANCE_MAMBA_STORE_STRIDE` is unused there). On the 0.32.0 pin the read raised `AttributeError: 'GroupOffloadConfig' object has no attribute 'is_mamba_group'` inside `_build_store_jobs`, which runs every engine step, so the first completion 500'd and the engine shut down ~10 s after health. The read is now `getattr(group_config, "is_mamba_group", False)`, and the SWA test still classifies Mamba groups (their `sliding_window_size_in_chunks` is 1) as `swa`. `ci/check_disk_tier_cpu.py` now treats a patch whose `skip_if_upstream` needle is already in the pinned tree as skipped and checks every `group`/`group_config.<attr>` a hunk reads against the members the pinned tree and the *applying* patches have, so a read that only a skipped patch would provide fails on CPU: the pre-fix patch reports `missing: is_mamba_group`, while the two `alignment_chunk_count` reads (both in patches that skip on 0.32) are correctly ignored. *Measured* (inference host, disk-tier container on the 1.10.0 image): before — `AttributeError ... is_mamba_group` at `scheduler.py:1887`, `POST /v1/chat/completions` 500, engine exits; after — the harness runs to `RESULT: PASS` (fresh-prefill TTFT 10.080822 s → 1.961903 s after restart, 5.14x; disk blocks 88 → 105 → 281 across two restarts; cached decode 29.6 tok/s; short/medium/eviction/durability responses byte-identical).
- **Disk-tier harness (`ci/test-disk-tier.sh`): the script's own exit status is printed into the log.** The harness is run through `| tee`, and in the run that died at the first request the harness printed its `FATAL:` line while the caller reported status 0, so the CI verdict could not be trusted. An `EXIT` trap now prints `>> harness exit: N`. *Measured*: the run above ended `FATAL: engine returned an error response in .../resp_before.json` with the caller reporting `HARNESS_EXIT=0`; the passing run prints `>> harness exit: 0` next to `RESULT: PASS`.
- **Disk-tier harness (`ci/test-disk-tier.sh`): the third container is stopped, so the GPU is free when the run ends.** PHASE 8 started its container and never stopped it, so a passing run left a vLLM process parked on the GPU for hours — blocking the production GPU window and any re-run, whose preflight would then die on the running-container check. `docker stop "$CONTAINER"` now runs after the PHASE 8 checks, like the stops after PHASE 4 and PHASE 7. *Measured*: the passing run left `disk-tier-test` `Up` for 32 min after `RESULT: PASS`; after the fix the GPU is free at exit.
- **`serve-mxfp4.sh` compiles and copies the kernel sources the image ships.** It built the repo-root
  `radiance_mxfp4_fp8.hip` (10-argument `launch_gdn_norm_quant`) and copied the repo-root
  `radiance_mxfp4.py`, while the image's `sly/mxfp4/radiance_fused_norm.py` calls the 11-argument
  `sly/mxfp4/` kernel. The launcher now takes `radiance_mxfp4_fp8.hip`, `radiance_mxfp4.py` and
  `radiance_fused_norm.py` from `sly/mxfp4/`. Gated by `sly/tests/test_launcher_sly_sources_cpu.py`
  ([#223](https://github.com/SlyBase/vllm-sly-radiance/issues/223), launcher part only).

## [1.10.0] - 2026-11-02

The image ships about 1 GB (apparent) less: the ROCm prune now also drops the host-side tooling and
profiler products that no runtime path touches, and published images are pushed zstd-compressed.

### Added
- Optional `embed_tokens` host offload (`sly/patch_embed_host.py` + `sly/radiance_embed_host.py`, knob `RADIANCE_EMBED_HOST`, default 0): the target's input embedding (248320 × 5120 bf16 = 2.37 GiB, 13 % of the card) moves to pinned host memory behind a UVA (zero-copy) device view read over PCIe. The forward reads one row per token (10 KB) — ~16 rows/decode step, 26 MB/prefill chunk — so the table leaves VRAM without the GPU streaming it back; a tied or quantized table (and `lm_head`, which is multiplied in full every step) is refused. *Measured* (2026-09-22, one R9700 TP=1, MAXSEQS=4, CHUNK=2560, dflash SPEC=7, Gen4 x8): model 20.0 → 17.63 GiB, KV pool 136,441 → 199,920 tokens, served ceiling 130,240 → 196,608; gather cost +12 us/decode step, +1.8 ms/prefill chunk, A/B (flag off vs on) within 0.1 ms/step — the difference is under the noise floor (≈1 %). Taken from ggz14/radiance-vllm-mxfp4 (aalb PR #56, "embed-host"); ported to this image's `sly/` tree, re-anchored to vLLM 0.32.0 (the image's pin), off by default. **Refused with `RADIANCE_EMBED_INT8=1`** (the table is already int4, `dtype uint8`, log line `NOT applied -- dtype torch.uint8`) — it acts only with bf16 embeds, so drop `EMBED_INT8`/`EMBED_BITS` to use it. *ABBA decode* (2026-11-02, R9700 300 W, bf16 embeds, A/B/A/B, single stream, 5 passes): weighted decode 158.0 → 157.9 tok/s (−0.4 %, within noise), update p99 34.3 → 34.2 ms; KV pool 301,274 → 356,948 tokens (+18 %), model VRAM 16.55 → 14.18 GiB, bit-exact PCIe readback.

### Changed
- **`prune_rocm.sh` step 12 — host-side tools and profiler products are gone from the ROCm tree.**
  Removed (151 entries, 934 MB apparent): `librpp` (image processing, 382 MB), the rocprofiler-SYSTEMS
  product (`lib/rocprofiler-systems`, `librocprof-sys*`, `rocprof-sys-*`, its python bindings for four
  interpreters), rocprofiler-compute (`libexec/rocprofiler-compute`, its own 78 MB python app), the
  seven `rocgdb*` launcher variants, the 64-bit-index OpenBLAS twin (`librocm-openblas64`, torch and
  aiter link the plain `librocm-openblas`), the gallium video-decode driver, the `rocpd` python
  bindings and the one-off CLI inspectors (`rocshmem_info`, `hipify-clang`, `rdc*`, `MIOpenDriver`,
  `mirage`). Kept on purpose, with a check that fails the build if one goes missing: `rocprofv3` and
  `rocprofiler-sdk` (`ci/` profiles in place through them, and the SDK is linked into the HIP
  runtime), `rocjitsu` (`libhsa-runtime64` dlopen()s the hotswap shim, which links it), `libMIOpen` and
  the arch's CK group-conv library. The removal is guarded: no remaining shared object may declare a
  `NEEDED` edge on a removed library, hipcc must still compile and link a HIP shared object (the AITER
  JIT path), and the kept set above must exist.
- **Published images are pushed zstd-compressed (`build.yml` input `push_zstd`, default `true`).**
  `docker push` cannot compress, and with the containerd image store it uploads the gzip blobs it
  already holds, so the push step re-encodes the daemon's image with skopeo (`docker-daemon:` →
  registry) at level 19. Readers must understand `application/vnd.oci.image.layer.v1.tar+zstd`: Docker
  23+ with the containerd image store (Engine 29 defaults to it on fresh installs), containerd 1.5+,
  podman. A classic overlay2 graphdriver store cannot pull such an image — set `push_zstd=false` for a
  registry consumer that still uses one. The registry-side annotation step (`imagetools create`) and a
  pull back into the same daemon were checked against a zstd image.

### Measured

**Image size.** Prune, in-container on the 1.9.1 tree: 151 entries, 934 MB apparent, ROCm `/opt/rocm` 1,527 MB →
1,106 MB apparent (421 MB fewer blocks on the ZFS layer), with `import torch, vllm, radiance_mxfp4`
green, `rocprofv3` present and the hipcc JIT probe compiling. Download: the ROCm tree as a `gzip -6`
tar stream 1.056 GB → 0.777 GB, so the stable ROCm layer (ghcr `1.9.1`: 1.07 GB of the 2.23 GB total)
shrinks by about 280 MB and every later release keeps the smaller layer. zstd, both large trees as a
tar stream:
`/opt/vllm` 1.00 GB with `gzip -6`, 0.91 GB with `zstd -3`, 0.73 GB with `zstd -19`; `/opt/rocm/core-10.1`
1.06 GB / 0.84 GB / 0.68 GB — about −31 % on the two trees together, so roughly 1.6 GB instead of
2.23 GB per download. Level 19, not 3: level 3 gets only a third of that.

## [1.9.1] - 2026-10-28

The chat template no longer replays the reasoning of every earlier assistant turn. An agent that sends
its old thinking back locks into the repetition loops that thinking contains; the model continues its
own prose instead of finishing the task. The newest assistant turn keeps its reasoning, the older
turns render an empty think block, and `preserve_thinking` / `preserve_reasoning` still keeps
everything for clients that need full continuity.

### Added
- **`R4D_ATTN_HVF=1`** (default `0`, `sly/r4d/r4d_attn_heavy_first.patch`): heaviest-first dispatch of the tile-16
  double-buffered prefill attention (new OPT bit `O_HVF`). Under the causal limit a query block's key-tile count
  grows with its index, and the stock grid (q-block, kv head) is handed out q-block fastest, so the launch ends on
  the heaviest blocks with most of the 32 WGP slots idle (24-wave workgroups at 216 VGPR: one per WGP). With
  `O_HVF` the grid is (kv head, q-block) and the q-blocks are walked in reverse; every workgroup computes what it
  did before. `R4D_ATTN_HVF_MAX_CTX=N` (default `0` = no bound) limits it to launches with at most N keys.
  Reaches the production path: the image ENV already sets `R4D_ATTN_DB=1 R4D_ATTN_TILE=16`.
- **`R4D_KV4I=1`** (default `0`, `sly/r4d/r4d_kv4i.patch`, `sly/kv4/kv4i_route.py`; PR #200): int4 per-token-head KV route
  (Tetra, `--kv-cache-dtype int4_per_token_head`) through the r4d attention kernel (OPT bit `O_KV4I` = 1 << 25),
  with `RADIANCE_KV4I_GLUE` / `RADIANCE_KV4I_MIN_CTX`. Opt-in; with the knob off nothing changes. The Triton glue
  (`rotate_query` / `unrotate_output`) replaces the fp32 matmul rotate, so the route no longer needs a context
  gate (`MIN_CTX` default 0): KV4 prefill +0.2 to +10.7 % over Tetra at 210 W (see Measured).

### Changed
- **The `serve-mxfp4.sh` default speculative depth is 7 again** (it was 15 since 1.9.0). k = 15 pays
  only on short code/JSON prompts: weighted BetterBench +10.3 %, json +30 %, math +21 %, code +13 %,
  against chat −9 %, prose −7 %, step +3.6 ms, c4/c8/c16 −12/−17/−14 % and KV pool −22 %. On a real
  multi-turn chat the same build lost ~50 % at 1k and ~30 % at 16k prompt tokens (gate `chat_replay`),
  and a 189-message agent request ran 19 t/s against 84 t/s at k = 7. `SPEC=15` stays opt-in; the
  production unit already runs 7. Per-category table: `docs/BENCHMARKS.md`.

### Fixed
- **`/opt/qwen-fixed.jinja` is now `qwen3.8-froggeric-v22.5-sly2`.** Without an explicit
  `preserve_thinking` / `preserve_reasoning` in `chat_template_kwargs`, the reasoning of the MOST
  RECENT assistant turn is replayed, every older turn renders ` thinking\n\n</think>`. `true` keeps
  all turns, `false` keeps the upstream behaviour (reasoning after the last user query survives).
- Two intermediate states were built and measured before this default: `sly1` (drop every turn) and
  `sly3` (older turns keep the head of their reasoning, `old_reasoning_head_chars`). Both are in the
  history of this PR and neither ships — see the tables below.
- **GDN chunk scan, chunks with a gate span above 160** ([libr4d#4](https://github.com/StillDeadcode/libr4d/issues/4),
  `sly/r4d/r4d_gdn_exact_decay.patch`, applied after the scan variants). The scan factors e^{g_i-g_j} as
  e^{g_i-c} * e^{c-g_j} about the chunk midpoint and clamps the growing half at e^80 (the NaN fix in PERFORMANCE.md). When
  g_0 - g_last exceeds 160, one half leaves range and the clamp *attenuates* the chunk -- the last tokens' own
  diagonal and their weight into the state the next chunk reads -- instead of computing it. This is not rare on
  Qwen3.8-27B: jkuepker's capture on the issue has 51 of 2,304 GDN heads past 160 on real prompts. Such a chunk
  now takes the exact form (score `e^{g_i-g_j+log scale}`, masked before use, so every kept exponent is <= 0;
  V' undecayed; K scaled by e^{g_last-g_j} in place; state `e^{g_last} S + V'^T K`), the form radiance's own
  engine uses. The choice is per chunk and workgroup-uniform, and a chunk at or below 160 runs the unchanged
  split arithmetic, so the output is bit-identical to 1.8.1 wherever the clamp could not fire. No knob:
  `-DEXACT=0` builds the old kernel. Reference model `chunked(split="hybrid")` in `sly/gdn/chunk_scan_ref.py`
  (fp64, equals the naive recurrence to 2e-15 up to span 1000, where the split form is 7-90 % off); CPU-gated
  by `sly/gdn/tests/test_chunk_scan_ref.py` and `sly/tests/test_gdn_exact_decay_patch_cpu.py` (patch contents,
  Dockerfile order, resource fixtures in `sly/tests/fixtures/gdn_scan_exact/`). GPU gate
  `sly/gdn/tests/gpu_chunk_scan_exact_decay.py`: every unit against the fp64 recurrence at spans 3-1000, 1 %.

### Measured

One GPU window on 1.9.0 (Swift-1.5, k=7, Cactus 0.5, 210 W), the same production agent request
(`req-E1`, 189 messages, 20 tools) per arm. "Loops" = zlib ratio of the last 4000 generated
characters < 0.10 (verbatim repetition); "no result" = verbatim loop or token budget exhausted.

| Template | Prompt | 16 seeds | 32 seeds | no result / 32 |
|---|---|---|---|---|
| v22.5, all reasoning replayed | 575.6k chars | 8/16 and 7/16 (two runs) | 20/32 and 15/32 | 22/32 and 19/32 |
| sly1, no reasoning | 335.9k chars | 2/16 and 1/16 | — | — |
| **sly2, newest turn only (this default)** | 351.6k chars | 1/16 | **3/32** | **3/32** |
| sly3, head of older turns (head 1000) | 391.7k chars | — | 0/32 on req-E1, 1/32 on req-E2 | 0/32 and 7/32 |

Second request (`req-E2`) at 32 seeds: sly2 3/32 no-result, sly3 7/32 (six of them ran the 16384-token
budget out inside the reasoning), full replay 13/32. Across both requests sly2 6/64 against sly3 7/64
(Fisher p = 1.00) and against full replay 35/64 (p < 1e-6). sly3 was therefore not kept: no gain, a
larger prompt and an extra knob.

Quality:

- **Multi-turn quality set** (32 tasks: 16 "recall" tasks that need an intermediate value from the
  previous turn, 16 "variant" tasks that only re-use the method): full 22/32, sly2 25/32, sly1 17/32.
  24-task three-turn set: every policy at 23-24/24 — the set is saturated and cannot separate them.
- **Paired prompt-NLL** over 24 three-turn cases, answer tokens only (teacher forcing, greedy):
  sly2 costs **+0.31 nats** [0.25, 0.47] against full replay, sly1 costs **+1.03 nats** [0.90, 1.20].
  sly2 recovers about 70 % of what sly1 throws away. Two harness controls pass: the same history
  rendered with `old_reasoning_head_chars=-1` equals the old template byte for byte (delta exactly
  0.0000), and with the reasoning dropped both case families render the same prompt.
- **Blind pairwise judge on 12 real agent sessions** of this model (claude-sonnet as judge, both
  answer orders): keep-all 2 wins, drop 1 win, 9 ties, 3 of them word-identical. No systematic
  difference — the state an agent needs lives in the tool results, not in its old reasoning.
- Decode: sly2 84.1 t/s against 66.2 t/s of the full replay in the same window (`/metrics`,
  generation tokens over decode time), step time 81.0 ms against 99.3 ms. Replay median tok/s is
  length-biased (correlation 0.55-0.74 per arm) and was not used for ranking. k=15 with the same
  workload collapses to 19 t/s (step 522 ms against 81 ms) and is not a lever for agent traffic.

- CPU-gated by `ci/check_chat_template.py`: newest turn keeps, older turns drop, both opt-ins keep,
  and an inline ` thinking` block in the content is stripped.
- `R4D_ATTN_HVF`, one layer (`r4d_attn_paged` prefill, production instance), R9700 300 W, 1.8.1 image, A/H/A/H x3, output hashes
  identical in every pair: chunk 4089 at ctx 4,089 1435.8 -> 1183 us (−17.6 %), 24,534 −3.3 %, 28,623-44,979
  −1.5 / −1.8 / −0.9 / −0.3 / −0.3 %; chunk 2560 at 2,560 −18.1 %, 23,040 −2.2 %, 28-43.5k −0.1 to −1.2 %; 1,514
  tokens −19.7 %. Deep contexts are neutral (ranges overlap), never slower. A context bound of 32,768 measured
  equal to stock above it and gave up 0.7-1.8 % at 28-33k, hence the default of no bound.
- `R4D_ATTN_HVF` build: all 32 kernels of the 1.8.1 `r4d.so` are instruction-identical with the patch applied; the two new
  instances (`O_QF8` on and off) pass `ci/attn_sched_lint.py` at 216 VGPR, 0 spill (loop 368 instructions vs 367).
- `R4D_ATTN_HVF` end to end (1.8.1 via a podman launcher with the production arguments, the patched `r4d.so` in every arm, arms
  differing only by the knob, A H A H, prefill tok/s medians of 3 reps at 1514 / 6000 / 12000 / 24000 / 48000):
  CHUNK 4096 without APC +0.03 / +0.30 / +0.24 / +0.44 / +0.36 % (A-to-A drift <= 0.11 %); CHUNK 2560 with APC
  +0.12 / +0.14 / +0.14 / +0.07 / +0.03 % (inside the A-to-A drift of up to 0.16 %, not resolved). Greedy text
  and spec-decode counters identical in every pair. Small because attention is a small share of prefill (about
  1 % at 1514 tokens).
- **GDN exact decay** (one R9700, 300 W, 1.8.1 image and compiler, libr4d a3e4833 + rx10 + variants with and
  without the patch; the patched `r4d.so` rebuilt from this PR is byte-identical to the one measured):
  - Kernel against an fp64 sequential recurrence, 12 steep-decay cases (`check_gdn_extreme_decay.py` from
    magiccodingman/vllm-radiance): as shipped 7/12 within 1 %, worst output
    error 94 %; patched 12/12, worst 0.34 %, in both the s3 and the stock unit. `gpu_chunk_scan_variants.py`:
    33 ok, 0 WRONG; DIGEST of `o` and `ht` identical to as shipped on all 20 (5 shapes x stock/s1/s2/s3).
    `gpu_chunk_scan_exact_decay.py`: patched 24/24 (worst 0.32 %, the same as at span 3); as shipped 20/20 WRONG
    above 160, at 15-90 %, which equals the fp64 split-form model of `chunk_scan_ref.py` to three digits.
  - Kernel time, one layer, H = 48, two processes each, interleaved. s3 (the image default):
    0.3845 / 0.1665 / 0.0871 ms against 0.3849 / 0.1685 / 0.0884 at T = 4089 / 1760 / 880 (−0.1 / −1.2 / −1.4 %).
    The units the image does not select are slower: stock +4-7 %, s1 +11-12 %, s2 +3-5 %. Resources:
    s3 228 VGPR (was 189), no spill, 6 waves/SIMD, LDS unchanged; stock and s1 lose their 4-VGPR spill.
  - Model accuracy, teacher-forced top-20 logprobs over 4 documents x 48k tokens (C++, Moby-Dick, prose,
    Python) against a reference that runs the GDN layer on vLLM's Triton/FLA path (exact decay), attention
    unchanged: as shipped KL 0.0241, top-1 94.2 %, +0.0109 nats/token; patched KL 0.0107, top-1 96.1 %,
    −0.0003 nats/token. 0.0107 is this harness's floor: two exact implementations (the patch and a full
    exact port) differ from each other by 0.0106. Moby-Dick perplexity 7.040 -> 6.831 (reference 6.839).
  - GSM8K-200, the accept gate's command: 0.860 as shipped, 0.860 patched (2 items flip each way).
  - Not measured: decode, the 262k production context.
- **1.9.1 release check, 210 W** (one R9700, 1.9.0 image, production unit arguments with `--max-model-len 65536`,
  CHUNK 4096, APC off, `--no-async-scheduling`; one `r4d.so` built from this tree with all three libr4d patches,
  mounted; BetterBench `--prefill`, median of 8 per depth, 1,514 / 5,917 / 11,793 / 23,543 / 47,055 tokens):
  - Kernels: GDN exact-decay gate as shipped 20/20 WRONG above span 160, patched ALL OK; DIGEST of the
    `gpu_chunk_scan_variants.py` shapes identical; s3 0.4342 / 0.1808 / 0.0920 -> 0.4341 / 0.1765 / 0.0911 ms at
    T = 4089 / 1760 / 880. `R4D_ATTN_HVF` one layer, A/H x3, one output hash per shape: −19.0 % (1,514),
    −18.9 % (2,560), −15.8 % (4,089), −1.6 % (2,560 + 20k past), −2.9 / −2.7 / −0.4 % (24.5k / 28.6k / 45k keys).
  - fp8 KV, exact decay + `R4D_ATTN_HVF=1` against 1.9.0 (X C C X, plus a third control): +0.5 / +0.5 / −1.2 /
    +0.4 / +1.2 %; exact decay alone (HVF off) against the next control: +1.0 / +0.9 / +0.8 / +0.7 / +0.3 %. Both
    inside the ~3 % spread a 210 W server A/B resolves: no regression, the kernel gain is too small to show
    end to end. Three runs of the day (one of them a pure 1.9.0 control) had one stalled request (1,660-2,230
    tok/s) and ran ~4 % lower afterwards; that state followed the run, not the build.
  - KV4 (`int4_per_token_head`, TETRA for target and drafter), `R4D_KV4I=1` against `R4D_KV4I=0`, T R R T:
    +0.2 / +1.2 / +2.7 / +5.5 / +10.7 % (repeats within 0.4 %). Against fp8 KV the KV4 deficit drops from
    −1.6 / −0.7 / −3.0 / −6.0 / −10.4 % to −1.4 / +0.5 / −0.4 / −0.8 / −0.8 % (means of the two fp8 controls of
    the same window, which drifted 2-6 % between them, so read the KV4-vs-fp8 row as approximate).
    Accuracy of the route was not re-measured here (PR #200: KL 0.0171 vs Tetra 0.0203 against fp8 KV).

## [1.9.0] - 2026-10-25

Three things: three Inductor-side copies in the Qwen3.5/3.8 forward are gone (about +0.5 % prefill at every
length), the A-tiled MXFP4 SKIPPAD GEMM no longer slows the waves it serves (+1 % prefill, output identical),
and Cactus no longer drives long sampled generations into repetition loops ([#164](https://github.com/SlyBase/vllm-sly-radiance/issues/164)). The DFlash2 launcher default
drafts 15 tokens instead of 7 (+10 % single-stream decode at 210 W, concurrency below it, see Changed).

### Added
- **`DET_COMPILE=1` (default `0`) in `serve-mxfp4.sh`: `"deterministic": true` in `inductor_compile_config`**
  ([#189](https://github.com/SlyBase/vllm-sly-radiance/issues/189)). A fresh compile re-times its Triton reductions
  and keeps the fastest config ([vllm#58899](https://github.com/vllm-project/vllm/issues/58899), open); the
  candidates sum in a different fp32 order, so two fresh-compile starts can serve slightly different numerics
  (A/B arms, `KVCACHE=disk` rows reused across restarts). Deterministic mode skips the on-device benchmarking and
  picks one config per reduction; vLLM already turns `benchmark_combo_kernel` off under it
  ([vllm#59074](https://github.com/vllm-project/vllm/pull/59074)). Merges with `COOP_RED=1` into one
  `inductor_compile_config`. Flag off: the serve command is byte-identical to before. Reporter's measurement on
  1.8.1 (fresh compile, 1.5k-48k prefill): within noise. Not yet measured: decode ms/step and drafter acceptance,
  so it stays opt-in until a GPU A/B clears both. Changes the compile hash (one fresh compile). CPU-gated by
  `sly/tests/test_launcher_deterministic_compile_cpu.py`.
- **`RADIANCE_ATTN_GATE_VIEW=1`** (default `0`, `sly/patch_attn_gate_view.py`): the attention output gate stays
  a strided view of q_proj's output. On ROCm the eager path's `gate.reshape(...)` is a copy that Inductor
  materializes because attention splits the graph (0.38 % of prefill GPU time).
- **`RADIANCE_DFLASH_AUX_FROM_RESIDUAL=1`** (default `0`, `sly/patch_dflash_aux_residual.py`): each DFlash aux
  hidden state comes from the next layer's input residual, which `radiance_add_rms_quant` already writes with
  the same bits, instead of a second residual add (5 add kernels per step fewer).
- `patch_gdn_glue.py` is back in the loop (`RADIANCE_GDN_EMPTY_OUT` / `RADIANCE_GDN_STRIDED_GATES`, default `0`).
  `sly/patch_graph_knob_keys.py` puts `RADIANCE_ATTN_GATE_VIEW` and both GDN knobs into
  `envs.compile_factors()`, because they change the traced graph.
- CPU test `sly/tests/test_inductor_waste_cpu.py`: bit-identical eager and compiled, no gate buffer in Inductor's
  code.

### Changed
- **DFlash2 speculative depth 7 -> 15 in `serve-mxfp4.sh` (`SPEC`), and the adaptive-width ladder follows the
  depth.** `RADIANCE_AW_LENS` now defaults to the odd widths below the depth (k=7: {1,3,5,7} as before, decisions
  identical; k=15: 1,3,...,15); an explicit value still wins. `RADIANCE_MXFP4_DECODE_MAX_M=128` is now derived
  from `MAXSEQS x (SPEC+1) > 64` instead of `MAXSEQS > 8`. Measured in one window at 210 W, BetterBench 0.4
  full, 1.9.0, k = 7 / 11 / 15:

  | | k=7 | k=11 | k=15 |
  |---|---|---|---|
  | decode weighted (median), t/s | 144.9 | 156.5 | **159.8** (+10.3 %, z=+2.4) |
  | code / json / math | 173.9 / 197.9 / 175.5 | 199.5 / 230.8 / 202.2 | 197.2 / 257.6 / 213.0 |
  | prose / chat | 80.2 / 143.2 | 76.9 / 119.0 | 74.4 / 130.9 |
  | step / tokens per update | 35.8 ms / 4.94 | 38.0 ms / 5.74 | 39.4 ms / 6.07 |
  | c2 / c4 / c8 / c16, t/s | 217 / 325 / 419 / 418 | 207 / 291 / 357 / 360 | 206 / 286 / 348 / 359 |
  | KV pool at 65k, tokens | 334,823 | - | 262,410 (-22 %) |

  Concurrency loses 12-17 % at c4-c16, also with CUDA graphs captured up to 128 rows (c8 356): the drafter
  drafts all 15 positions whatever width the verify keeps, so adaptive width cannot claw that back. Chosen for
  the single-user profile (about 80 % of production busy time has one request running); `SPEC=7` stays the
  setting for batch-throughput serving. Accepted per position at k=15: 0.86 0.68 0.53 0.40 0.32 0.25 0.21 0.16
  0.14 0.10 0.08 0.06 0.05 0.04 0.03. Same window, Cactus without the #164 fade and cap: 145.6 vs 144.9 (tie),
  so the fade and cap cost nothing measurable on BetterBench. CPU-gated by
  `sly/tests/test_adaptive_width_lens_cpu.py`.

### Fixed
- **The A-tiled MXFP4 prefill GEMM's SKIPPAD variant** (`RADIANCE_MXFP4_AT_SKIP_PAD=1`, image default since 1.8.0)
  cost every wave of every GEMM it was dispatched for, not only the all-padding waves it skips. The skip was a
  branch inside the K loop, and with the PSW kernel two things happened every slab. The compiler could no longer
  issue the W loads ahead of the A loads, so the W fold waited for the whole A batch (`s_wait_loadcnt 0`). And
  the end-of-slab barrier could no longer be signalled before the last 16 of the 64 WMMAs. SKIPPAD is dispatched
  for every M that is not a multiple of 256, so this hit most prefill chunks: with DFlash, chunks are 4,089 rows,
  and with prefix caching there are many partial chunks. In a rocprofv3 trace (24k prefill), the A-tiled GEMMs took
  about 2.5 % more time per row at M = 4089, which has no dead wave, than the plain kernel at M = 4096. An all-padding wave now runs its own loop, which stages its share of W,
  meets both barriers and returns. Live waves run the plain kernel's loop: in the disassembly its
  load/wait/barrier sequence is the same as SKIPPAD=0. The output is bit-identical by construction: live waves
  compute the same thing, and a dead wave's rows were always dropped.
- **Repetition loops with the default Cactus delta 0.5 on long generations.** Measured on the request from #164
  (Swift-1.5, DFlash2 drafter, 32k-token budget, 8 requests in parallel): 11/32 runs ended in a verbatim loop
  with delta 0.5 against 2/16 with the stock rule; the loops start after 7.7k-31k output tokens, the
  Kaplan-Meier loop share is 6 % at 12k, 19 % at 24k and 34 % at 28k output tokens. Cactus only in the first 4096 output
  tokens gave 0/16 (p = 0.006 against delta 0.5). New **length fade** in `sly/patch_cactus.py`: a request's
  delta falls linearly from `RADIANCE_CACTUS_DELTA` at `RADIANCE_CACTUS_FADE_START` (4096) output tokens to 0
  at `RADIANCE_CACTUS_FADE_END` (16384). Outputs shorter than 4096 tokens keep the full Cactus gain; the trace
  of the 16 runs puts the kept gain of a 32k-token output at ~78 % (a hard cut at 4096 keeps ~28 %). The
  output length is `position - prompt length` per request slot (`req_states.prompt_len`, passed by the V2
  rejection sampler). `RADIANCE_CACTUS_FADE_END=0` restores the 1.8.1 behaviour; `RADIANCE_CACTUS_DELTA=0`
  is still the bit-exact stock path.
- **Acceptance cap `RADIANCE_CACTUS_CAP_R` (default 0.5), independent of the output length.** Cactus sets the
  threshold to h = 1 for every drafted token with q >= 1/(1+2*delta), so a confident drafter has no rejection
  left. The cap limits h to `1 - r*(1-q)`: h >= q always (never stricter than the stock rule), and at the
  drafter's p ~ 1 it keeps exactly `r` of the stock rejection chance at every q < 1. `0` = off, `1` = the stock
  rule, values outside `[0,1]` are refused at load. Calculated on the trace of the runs above: the cap keeps
  90 % of the Cactus acceptance gain, the fade 78 %, both combined 72 % -- the fade carries the run evidence, the cap is the length-independent
  insurance behind it (see Measured).

### Measured
- One R9700, 300 W, `--max-model-len 65536`, DFlash on, A / fixed / `SKIP_PAD=0` / A in one window, second starts,
  median of 3 reps, 1.5k / 6k / 12k / 24k / 48k prefill:
  - **CHUNK 2560, prefix caching on** (the production chunking): 3857 / 3701 / 3638 / 3457 / 3148 tok/s against
    3812-3813 / 3656-3659 / 3597-3604 / 3420-3423 / 3118-3120, so **+1.15 / +1.19 / +1.03 / +1.02 / +0.93 %**.
  - **CHUNK 4096, prefix caching off:** 3855 / 3873 / 3826 / 3672 / 3361 against 3812-3816 / 3834-3835 /
    3796-3802 / 3645-3646 / 3338, so **+1.08 / +0.99 / +0.71 / +0.73 / +0.70 %**.
  - Every fixed rep is above every as-shipped rep.
- `SKIP_PAD=0` in the same window was equal to the fix within noise, except at 6k. There the last chunk keeps
  all-padding waves (880 rows with prefix caching, 1,911 without), and turning SKIPPAD off loses −1.62 % / −0.38 %
  where the fix keeps the skip.
- Identity: greedy text and every `spec_decode` counter delta identical to as shipped at 8 lengths, in both
  shapes. KV pool unchanged (341,967 / 343,268).
- Resources: no spills, and VGPRs equal or one lower on every A-tiled instantiation. The lambda that holds the
  shared W staging changes register allocation slightly in the plain (SKIPPAD=0) instantiations as well. In the
  CHUNK 2560 runs, the full 2,560-row chunks ran that rebuilt plain kernel.
- Not measured: decode (this kernel only runs at M >= 513), GSM8K, 210 W, the 262k production context.
- One R9700, 300 W, chunk 4096, `--max-model-len 65536`, A/B/A in one window, median of 3 reps, all three knobs
  on (`RADIANCE_ATTN_GATE_VIEW=1 RADIANCE_DFLASH_AUX_FROM_RESIDUAL=1 RADIANCE_GDN_EMPTY_OUT=1`). Prefill:
  3851 / 3878 / 3843 / 3680 / 3371 tok/s against 3831-3836 / 3855-3856 / 3819-3822 / 3656-3661 / 3350-3352 at
  1.5k / 6k / 12k / 24k / 48k, so **+0.47 / +0.59 / +0.58 / +0.60 / +0.58 %**. Every patched rep is above every
  knob-off rep.
- The rocprofv3 kernel trace shows exactly these kernels gone. The gate multiply after attention gets ~36 % slower
  reading the strided gate, about a third of the copy's saving back. GDN `conv_prep` runs 14-18 % faster without
  the zero fill before it.
- Identity: greedy text and every `spec_decode` counter delta identical to the knob-off arm at 8 lengths. KV pool
  344,223 against 343,268.
- **Loop rate and throughput, same image, same prompt, 8 requests in parallel** (`request.json` from #164,
  Swift-1.5 + DFlash2 k=7, 32k-token budget, 16-32 sampled runs per arm):

  | Arm | loops | acceptance | tok/s | vs stock | GSMQ-200 (temp 0.7) |
  |---|---|---|---|---|---|
  | Cactus 0.5 (previous default) | 11/32 (34 %) | 0.670 | 443.0 | +24.9 % | 0.965 |
  | cap 0.5 alone (`FADE_END=0`) | 5/16 (31 %) | 0.653 | 436.4 | +23.0 % | 0.975 |
  | **fade 4096->16384 + cap 0.5** | **1/16 (6 %)** | 0.604 | **397.6** | **+12.1 %** | **0.960** |
  | fade as a hard cut at 4096 | 0/16 | 0.567 | 369.1 | +4.0 % | - |
  | stock (delta 0) | 2/16 (12.5 %) | 0.532 | 354.8 | - | - |

  The fade is the fix (1/16 against 11/32, Fisher p = 0.03, i.e. no longer distinguishable from the stock
  rule's 2/16). The cap alone does not move the loop rate (5/16 vs 11/32, p = 0.55): it is the
  length-independent insurance, and it costs almost nothing (436 vs 443 tok/s, quality inside the +-5 pp
  noise of 200 sampled items). The soft fade keeps about half of the Cactus gain on a long output where a
  hard cut keeps a sixth. Sampled GSM8K at temperature 0.7 (a rule-sensitive check; the gate's greedy GSM8K
  never enters the Cactus branch) shows no quality cost.
- **What this does not show:** one prompt and one model-which is the case the report is about; outputs below
  4096 tokens are untouched by construction (chat, the BetterBench corpus), so their Cactus behaviour is
  1.10.0's. The stock rule itself still loops on this prompt (2/16); the fade only brings the rate back to
  that level. A loop can still start while the fade is running (the one fadecap loop began at 12.5k output
  tokens, where delta is 0.16, not 0).
- Not measured: decode, GSM8K, the 262k production context, and each knob alone.

## [1.8.1] - 2026-10-24

TetraAttention (`KVCACHE_DTYPE=kv4`) starts again on vLLM 0.31.

### Fixed
- **`--attention-backend TETRA` (and `KV4`) crashed at the first forward on vLLM 0.31**: the backends asserted
  `attn_metadata.use_cascade is False`, a field `RocmAttentionMetadata` no longer has. The assert is gone (cascade
  attention was never used by these backends); `KV4` keeps its `causal` assert. Measured on the R9700: the engine
  starts, KV pool 528,722 tokens at 65k context (fp8: 340,723), and the prefill sweep runs.

### Measured
- **KV4 against fp8 KV, prefill-only sweep, one window per comparison.** 300 W with a -500 MHz SCLK offset,
  1.8.1 build, one run each: KV4/fp8 -0.4 / -0.9 / -2.9 / -6.7 / **-11.7 %** at 2k / 8k / 16k / 32k / 64k; 210 W,
  1.8.0 (same Tetra kernel), median of two interleaved runs each: -6.0 / -4.5 / -5.9 / -7.5 / **-11.8 %**. Decode
  (full BetterBench, 300 W) 154.8 vs 158.1 tok/s, KV pool 528,722 vs 342,950 tokens (+54 %, 65k context, same
  window). KV4 stays the capacity option; its prefill costs ~12 % at 64k and little below 16k.
- **Where the gap is** (kernel microbench, 47,104 keys, 4,096 chunk, 210 W): TetraAttention 44.4 ms against 24.8 ms
  for the fp8 libr4d kernel (1.79x). No single cause: without the two `__syncthreads` per tile -4.9 %, without
  staging the next tile -7.6 %, without the P.V WMMA -31 % (upper bound); a thread trace puts the extra time in VALU
  (55 %) and barrier wait (35 %), with equal WMMA time and icache, L2 and occupancy ruled out.

### Measured, not adopted
- **`RADIANCE_KV4H_PIPE` (schedule variants of the TetraAttention prefill kernel) was built and removed again.**
  Bit 1 (block-table entry fetched one tile ahead) and bit 3 (plus double-buffered LDS tile) were neutral in the
  kernel microbench (2.41-2.44x of the libr4d fp8 kernel against 2.43x stock, tile 16), and bit 4 (one wave per
  row tile) was **40-55 % slower** (3.4-3.7x), so the knob ships nothing. The 1.8.0 fp8 schedule ideas do not
  transfer to this kernel: at tile 64 (the shipped prefill instance, 1.81x of libr4d) the stock schedule is already
  the better one, and tile 16 costs 2.43x. The remaining gap to the fp8 path is the kernel itself, not its
  schedule; `sly/bench_attn_r4d_vs_tetra.py` measures the two backends at the serve shapes (see
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md#tetraattention-kv4-prefill-gap-2026-10-23)).
- **Reading the int4 cache in the libr4d prefill kernel (`R4D_KV4I`) was built, measured and parked** on branch
  `exp/kv4-int4-libr4d`, not shipped. Kernel microbench at the serve shapes: 1.01x of the fp8 libr4d kernel at past
  49152 (TetraAttention 1.81x); engine sweep at 210 W with a context gate (16384 keys): +8.1 % prefill at 47k
  against TetraAttention, +0.8..2.7 % below. **It fails its accuracy gate**: KL against TetraAttention over 3 x 60k
  tokens is 0.0034 / 0.020 / 1.84 (cpp / novel / Python), top-1 agreement 99.4 / 93.4 / 59.1 %, all error beyond
  16k context (KL 0.00 below 4k). Three bugs were found on the way, each invisible to the CPU tests of that time
  (an unfolded softmax scale, a per-layer device->host read in the route guard, a graph-capture read). Explained
  since: the route's per-layer error is **not larger than TetraAttention's, but coherent (biased)**. On dumps
  (Python text, ctx 20445, fp32 truth from the same int4 bytes, 256 rows x 24 heads), rel-L2 Tetra / route and
  bias share Tetra / route: layer 3 3.6 / 3.8 %, 0.33 / 1.96 %; layer 47 7.8 / 6.2 %, 0.06 / 1.92 %; layer 55
  9.0 / 6.8 %, 0.11 / 0.86 %. Projected on the output the error is -0.0031 / -0.0047 / -0.0056 (Tetra) against
  -0.0119 / -0.0134 / -0.0084 (route). A coherent error does not average out over 20k keys and 16 layers; white
  noise of the same size does. Two rounding fixes (no query fold, denominator from the packed P) cut rel-L2 by
  25 % and moved the gate by nothing (Python ppl 18.26 -> 18.41 vs reference 1.750; KL 1.836 -> 1.843; top-1
  59.2 -> 59.1 %), and a query-headroom gain of 16 changed nothing, so it is not e4m3 saturation. Likely
  mechanism (hypothesis, not isolated): `rne_e4m3(code*scale)` - a 3-bit code times a per-token scale does not
  fit losslessly in a 3-bit mantissa, a deterministic grid distortion. The only exact path is staging bare int4
  codes in int8 and folding the per-token scale per score (int8 WMMA), estimated 3-5 days, which removes the
  +8 % prefill gain.
- **Faster KV4 prefill, tried after the route, none shipped** (branches `exp/kv4i-dump`, `perf/kv4h-pv-fp8`,
  `perf/kv4h-v-unpack-dh`). Bare int4 codes on the fp8 legs with the token scales folded into the score and P
  (variants B/B2) are *more* accurate than TetraAttention against an fp8-KV reference (KL 0.01557 vs 0.01702,
  GSM8K-200 0.855 vs 0.845) but not faster (-1.3 ... +3.4 %, noise). Inside the Tetra kernel: P.V on fp8 WMMA with
  an f32 accumulator across tiles -6.0 % kernel time; dropping 64 `v_cndmask` from the V unpack bit-identical and
  0 %. Closing the gap needs a restructured kernel (60 rows per program against 384), not a local fix. Lesson for
  the gate: KL against TetraAttention measures distance to Tetra, not to truth; compare against fp8 KV per context
  bucket.
- `VERSION` 1.8.0 → 1.8.1.

## [1.8.0] - 2026-10-23

The measured prefill stack is the **image default**: every knob below is on without any `-e` (Dockerfile ENV,
or the module default for the PSW weight layout), and each reverts with an explicit `-e`. At 300 W the
default is **+4.5 / +2.6 / +0.5 / −0.2 / −0.7 %** prefill against the reference stack at 2K/8K/16K/32K/64K
(previous stack: +1.1 / −1.0 / −2.3 / −5.0 / −7.2 %). End-to-end (serve-level) results at 300 W are given per knob below (prefill sweep,
8 runs median, one start per arm, so differences under ~2 % are single-start noise); the kernel numbers
are one-layer microbenches. See
[docs/GDN-CHUNK-SCAN-VARIANTS.md](docs/GDN-CHUNK-SCAN-VARIANTS.md) for the GDN variants.

### Added
- **`R4D_ATTN_DB=1` (+ `R4D_ATTN_TILE=16|32|48`)**: double-buffered K/V staging with one barrier per key
  tile in the libr4d prefill attention kernel (O_DB). Output is **bit-identical** to the stock kernel;
  only the LDS slicing and the issue point of the staging loads move. Gate: `R4D_ATTN_FP8=3`, otherwise the
  knob is inert. One attention layer (`r4d_attn_prefill_h256_gqa6`, M = 4089): **27.128 → 26.310 ms at
  ctx 40,890 (−3.0 %)**, 11.763 → 11.313 ms at ctx 16,356 (−3.8 %), 1.687 → 1.571 ms at ctx 0 (−6.9 %).
  Tile 16 *without* DB is 7.7 % slower than the shipped tile 48 (29.236 ms at 40,890), which is why the
  earlier tile-16 attempt lost; DB is what pays for the smaller tile. End to end at 300 W (together with
  the s3 scan variant and `RADIANCE_DFLASH_FC_TILED_MIN_M=513`) the effect is **within single-start noise**
  (E1 vs A1 −1.8 .. +0.9 % over 2K-64K prefill). **On by default** (image ENV `R4D_ATTN_DB=1 R4D_ATTN_TILE=16`).
- **`O_DB` prefetch prologue (same knob, `R4D_ATTN_DB=1 R4D_ATTN_TILE=16`)**: the tile-16 double-buffer's
  per-tile prologue now issues K and V in **one** predicated region, with both addresses derived in one
  pass off a single block-table entry and the two global loads back to back, and the block-table index for
  tile *t+2* is fetched after them and consumed in the next iteration. Values are unchanged (the gate
  hashes D16 against the previous build and against same-tile stock per context); what moves is the
  schedule: tile loop **386 → 369** instructions, `s_mul_u64` 2 → 1, `s_wait_kmcnt` 3 → 2, exec
  save/restore 4 → 2 — i.e. the loop the reference stack runs, reached from our own source rather than
  from a compiler accident. Every other instance (all eight non-`O_QF8` masks, including the shipped
  tile-48 one) compiles to an **instruction-for-instruction identical** body, so nothing shipped moves.
  `ci/attn_sched_lint.py` reads the emitted assembly of `r4d_attn_paged_h256_gqa6.hip` and fails the build
  on a regression of exactly these numbers (386-instruction loop, two load regions, a drain between the
  loads); it is the CPU-side gate for this class of change and needs no GPU. GPU gate prepared, not run.
- **`RADIANCE_ATTN_Q_FP8=1`**: the prefill kernel reads the e4m3 query the attention layer already
  quantised (`--kv-cache-dtype fp8` makes vLLM quantise q for this impl) instead of a bf16 copy of it.
  `O_QF8` widens each byte exactly, multiplies by the static `q_scale` in fp32 and rounds once to bf16
  (round-to-nearest-even, torch's NaN handling) inside the kernel prologue, which is exactly what the
  glue's `q.to(bfloat16)` and `q * q_scale` compute, so the output is **bit-identical** — and the
  `direct_copy` at `radiance_r4d_hybrid_attn.py` (176 launches, **~57 ms** of a 47k-token prefill, 25 MB
  read + 50 MB write per layer per chunk) is gone. The answer travels with the launch: `set_q_fp8(q_scale)`
  is a caller-owned toggle (0 = bf16, default; `r4d_q_fp8()` is what `prefill_launch` reads) pushed by the
  glue from the same decision that decides the cast; only a contiguous `float8_e4m3fn` query with a finite
  positive scale qualifies, a libr4d without the binding never gets the path, and the first firing and
  each decline reason are logged once. CPU-gated by `sly/tests/test_attn_q_fp8_cpu.py` (kernel formula vs
  `q.to(bfloat16) * q_scale` bit for bit over all 256 codes x 300+ scales; toggle logic; patch wiring).
  The instance is an extra bit on the existing masks, so every shipped instance keeps its exact code
  object. **On by default** (image ENV). Part of the 300 W night arm V6/V6P (below).
- **`RADIANCE_MXFP4_TALL=1`** (+ `RADIANCE_MXFP4_TALL_MIN_M`, default `2048`): a 512x64x64
  A-tiled prefill tile (TMT=8, TN=2, LBK=64; 8 waves of 128x32, 234 VGPR, 4,736 B LDS, no spill) for
  **gate_up only (N 34,816)**, WPERM e4m3 fragment-order weights, at M >= `RADIANCE_MXFP4_TALL_MIN_M`.
  It halves the weight-side work per MAC, and its result is **bit-identical** to the existing tiles
  (same K order and WMMA chain per output; the DIGEST lines of `sly/mxfp4/bench_prefill_cells.py
  --check` match TN2 and TN4 at M 1,514 / 2,048 / 4,089 / 4,096). One layer, cell bench at 300 W:
  **1.5-1.8 % faster** than TN4 on gate_up at M 1,514 / 2,048 / 4,089. It is not used for the merged
  GDN in_proj (N 16,480) because it measured up to **2 % slower** there, so that shape keeps TN2/TN4.
  **On by default** (image ENV `RADIANCE_MXFP4_TALL=1`, kernel fallback 0); CPU-gated by
  `sly/tests/test_tall_tile_cpu.py`, cell gate `ci/tall_gate.sh`. Serve level: part of the V6/V6P night arms
  (below); the variant that also uses it for in_proj ran slower (docs/NOT-ADOPTED.md).
- **`RADIANCE_GDN_GATE_INPLACE=1`**: build the GDN chunk scan's fp32 initial state without the copies
  that only reshape the paged mamba cache. Per (GDN layer, prefill chunk) the stock glue runs six copy
  kernels — gather `ssm_state[prefill_state_indices]` (`index_elementwise`, 16.23 ms / 576 launches at a
  47k-token prefill), widen to fp32 (`direct_copy`, 1.46 ms), `~mask` (1.49 ms), the row fill (6.07 ms),
  the `ht` scatter (16.12 ms) and the narrow (`direct_copy`, 1.49 ms). Three of the six exist only to
  shape a state that is already zero or already dense: a row without an initial state *is* zero (a
  shared zero buffer replaces gather + widen + fill), and a batch where every row carries one needs no
  fill and no `~mask`. Same bytes by construction — the expression is only reordered, never recomputed;
  CPU-gated by `sly/tests/test_gdn_gate_inplace_cpu.py`, which compares against the stock expression bit
  for bit on a bf16 and an fp32 cache with all three mask patterns. Expected **≈9.0 ms** of a 47k-token
  prefill from the profiler's per-kernel times (6.9 ms if the first chunk is already marked as carrying
  state, i.e. only the all-present half fires). Off by default; the GPU gate (identity over all 48 GDN
  layers at T = 880 / 1,760 / 4,089 + ABBA kernel timing) is prepared and not yet run. Note that the
  gate (`a`, `b`) slices of the merged in_proj are **already** read in place (`RADIANCE_GDN_STRIDED_GATES`
  + `a.stride(0)` in `conv_prep`): a trace of this stack shows no copy for them.
- **`RADIANCE_GDN_SCAN_VARIANT=s1|s2|s3`**: build-time variants of the GDN chunk scan in the same `r4d.so`,
  selectable per process (`unset` = stock entry point): `s1` = workgroup-processor mode (unit built without
  `-mcumode`), `s2` = `s1` + LDS diet (state mirror aliases sA + W), `s3` = `s2` + the next chunk's staging
  loads issued after barrier (3). DIGEST bit-identical against stock at T = 64 / 65 / 880 / 1760 / 4089 and
  a varlen split, 5 repeats stable. One layer, T = 4089: stock **0.5720 ms**, s1 0.4860 (**−15.0 %**),
  s2 0.5366 (−6.2 %), s3 0.4255 (**−25.6 %**). `s3` uses 189 VGPR (no spill) and 43,008 B LDS against stock's
  256 VGPR with a 4-VGPR spill and 60,928 B. `s2` alone is slower than `s1`, so the useful pair is s1 + s3.
  End to end at 300 W the gain is **within single-start noise** (E1 vs A1 −1.8 .. +0.9 %, see above).
  **On by default** (image ENV `RADIANCE_GDN_SCAN_VARIANT=s3`; empty reverts to stock).
- **`RADIANCE_DFLASH_PREFILL_WINDOW_SKIP=1`** (+ `RADIANCE_DFLASH_PREFILL_WINDOW_SKIP_MARGIN`, default 512):
  the DFlash2 drafter has 5 sliding-attention layers with a 2,048-token window, so in an intermediate
  prefill chunk it only ever reads the last ~2,048 positions while the scheduler drops its draft tokens
  anyway; the knob skips its `fc`, context-K/V fill and draft step for chunks whose end lies at least
  `window + margin` below the prompt length. Gate: prefix caching must be **off** (with APC on the knob
  warns once and does nothing), all drafter layers must be sliding, and DP must be 1. CPU-gated by
  `sly/tests/test_dflash_prefill_skip_cpu.py`. End to end at 300 W (E2 vs E1, working skip with margin 1760,
  chunks >= 3808 tokens): **+2.1 % at 16K, +3.6 % at 32K, +3.2 % at 64K** prefill tok/s (3,697 vs 3,621,
  3,475 vs 3,355, 3,167 vs 3,068). GPU identity test: see Changed.

- **`RADIANCE_MXFP4_AT_PSW` (default `auto`)**: the PSW weight layout in production. At load every layer the
  MXFP4 kernels serve is repacked **in place** (preshuffled nibble plane + pre-folded scale, same shape and
  storage, no extra memory), and the A-tiled, folded, decode, wide-decode and tall kernels unpack it, which
  removes the in-loop nibble shuffle and the scale fold. Output is **bit-identical** by construction. Wherever
  a reader of the checkpoint byte order exists (`W4A8_MIN_M>0` hands small M to aiter, no `WPERM`,
  `DECODE_NT`, `R4D_DECODE_MAX_M`, debug/check/reference knobs, ParoQuant) `auto` stays off and logs why;
  `=2` keeps refusing loudly on such a launch, `=0` is off. The production launch qualifies. Measured at
  300 W (night, ABBA, 8 runs median): prefill **+3.1 / +2.4 / +4.2 / +2.9 / +3.5 %** at 2K/8K/16K/32K/64K
  over the same stack without PSW. 210 W: 1,093 greedy digests identical, 0 wrong; GSM8K-200 0.835 = 0.835.
  CPU-gated by `sly/tests/test_v6p_defaults_cpu.py`, kernel paths by `ci/check_psw_all_paths.py`.

### Changed
- **The measured prefill stack is the image default (Dockerfile ENV)**: `RADIANCE_MXFP4_TN4_MIN_M=513`,
  `RADIANCE_FUSED_NQ_REG=1`, `RADIANCE_MXFP4_AT_SKIP_PAD=1`, `RADIANCE_MXFP4_TILED_OPROJ=1`, `R4D_ATTN_FP8=3`,
  `R4D_ATTN_DB=1`, `R4D_ATTN_TILE=16`, `RADIANCE_GDN_SCAN_VARIANT=s3`, `RADIANCE_DFLASH_PREFILL_WINDOW_SKIP=1`,
  `RADIANCE_DFLASH_FC_TILED_MIN_M=513`, `RADIANCE_ATTN_Q_FP8=1`, `RADIANCE_MXFP4_TALL=1`. Until now the first
  four lived only in `serve-mxfp4.sh`, so a plain `docker run` of the image (the production unit) did not
  get them. Kernel-side fallbacks stay at the stock path; `-e NAME=0` (or `RADIANCE_MXFP4_TN4_MIN_M=2048`,
  `RADIANCE_GDN_SCAN_VARIANT=` empty) reverts one knob without a rebuild. 300 W night, same card, ABBA,
  8 runs median, prefill tok/s at 2K/8K/16K/32K/64K: previous stack 3,798 / 3,825 / 3,783 / 3,513 / 3,152;
  stack without PSW (V6) 3,810 / 3,872 / 3,733 / 3,590 / 3,258; **this default 3,927 / 3,965 / 3,890 /
  3,692 / 3,371**; reference stack 3,759 / 3,864 / 3,872 / 3,699 / 3,396. Default vs reference stack
  **+4.5 / +2.6 / +0.5 / −0.2 / −0.7 %**. Not enabled: tall tile for in_proj, the drafter skip with prefix
  caching (both in docs/NOT-ADOPTED.md). The drafter skip still disables itself under prefix caching.
- **`serve-mxfp4.sh` now ships `--no-async-scheduling` by default** (`RADIANCE_NO_ASYNC_SCHED=1`; `=0` drops
  the flag and lets dflash auto-enable async scheduling, `ASYNC=1` still forces `--async-scheduling`).
  Measured at 300 W on one R9700, same image, prefix cache off, chunk 4096, `--max-model-len 65536`,
  thinking off, 8 timed runs per prefill depth, 32 requests per decode level, median; the only difference
  between the two arms is the flag. Prefill 2K/8K/16K/32K/64K tok/s **3,789.5 / 3,803.3 / 3,704.0 /
  3,487.3 / 3,170.6** against async's 3,544.1 / 3,759.4 / 3,550.4 / 3,449.8 / 3,199.2 — **+6.9 / +1.2 /
  +4.3 / +1.1 / −0.9 %**. Decode weighted **unchanged** (159.8 vs 160.0 tok/s, −0.2 %), c1 +1.1 %
  (129.0 vs 127.6), **c2 −11.7 %** (210.9 vs 239.0, the price of losing the decode overlap), c4 +3.0 %
  (340.3 vs 330.5). Why: with dflash, async scheduling adds an output-drain engine step whose output is
  fetched through an event wait; without it the first token is sampled inside the prefill step, which is
  where the win lands (largest at short prompts). Scheduling-only: no numerics, kernel, or graph change,
  so there is no accuracy risk. CPU-gated by `sly/tests/test_launcher_async_sched_cpu.py`.
- **`RADIANCE_DFLASH_PREFILL_WINDOW_SKIP` now defaults to `1` in `serve-mxfp4.sh`** (`${VAR:-1}`; the module
  default stays `0`, `RADIANCE_DFLASH_PREFILL_WINDOW_SKIP=0` reverts). It is lossless by construction (all 5
  drafter layers use a 2,048 sliding window, the masking is exact per position, the scheduler discards
  prefill drafts) and by GPU test at 210 W: knob on vs off on the same patched image gave **identical text
  and identical per-position spec-decode acceptance counters for 10 requests** (20k and 40k
  window-sensitive prompts, 4 short prompts, a mixed batch), while two knob-off starts differed from each
  other (known start-to-start nondeterminism). The skip line was logged only in the ON arm (margin 1760,
  chunks >= 3,808 tokens). It disables itself with prefix caching (the production default), so it only acts
  with APC off.
- **Final measurement of the 1.8.0 stack, 2026-10-23, 300 W** (one AMD Radeon AI PRO R9700 32 GB in an LXC on
  Proxmox, ROCm 10.1; Swift-1.5 Qwen3.8-27B heretic MXFP4 (GPTQ) + DFlash2 drafter k = 7; FP8 KV cache;
  65,536 context; chunk 4096; prefix caching off; `--no-async-scheduling`; BetterBench 0.4.0 full config, seed
  42, temperature 0.7, top-p 0.95, top-k 20; power cap 300 W, voltage offset -50 mV via LACT, core clock offset
  0; GPU KV pool 340,723 tokens). Two fresh starts: decode weighted median **154.6 / 154.1 tok/s**, update gap
  p99 34.9 / 35.1 ms, TTFT p50 57 ms. Run a by category (chat / code / file_edit / json / math / prose /
  reasoning / summarization): 131.9 / 186.8 / 173.6 / 211.0 / 191.7 / 90.6 / 107.6 / 144.1 tok/s, tokens per
  update 4.23 / 5.99 / 5.37 / 6.56 / 6.35 / 2.98 / 4.02 / 4.59 (run b within 0.5 %). Concurrency 1/2/4/8/16
  aggregate: run a 139 / 236 / 365 / 478 / 516, run b 64 (outlier) / 244 / 357 / 481 / 508 tok/s. Prefill
  inside the full run at 1,515 / 5,918 / 11,794 / 23,543 / 47,056 real prompt tokens: run a 3,661 / 3,694 /
  3,638 / 3,526 / 3,261, run b 3,628 / 3,641 / 3,599 / 3,483 / 3,130 tok/s. GSM8K-200 greedy,
  flexible-extract: 0.82 / 0.82.
- **Quality of the shipped path**: KL divergence against a bf16 layer-by-layer reference over 15,177 positions
  0.0527 (top-1 agreement 93.1 %, perplexity +2.2 %); 1.8.0 is bit-identical to 1.6.0 (KL divergence 0
  between them); the weights-only exact path scores 0.0403. Speculative depth: k = 7 is best (concurrency 1:
  124 tok/s against 114 at k = 5 and 92 at k = 3). `--no-async-scheduling` stays the default (210 W ABBA,
  2026-10-22: prefill +1.2 .. +7.7 %, no measurable decode difference).
- **README: best-performance launch example** for this stack (`docker run` with the image defaults, plus the
  optional host tuning 300 W / -50 mV), and the full test environment next to the numbers.
- `VERSION` 1.7.0 → 1.8.0.

### Fixed
- **One-time proof lines for the three 1.8.0 knobs**, printed when the path actually takes effect in a
  served run: `RADIANCE_ATTN_Q_FP8` (first e4m3 prefill launch, or once with the decline reason),
  `RADIANCE_GDN_GATE_INPLACE` (first prefill chunk on the in-place h0 path, with `zeros`/`nomask`) and
  `RADIANCE_MXFP4_TALL` (first tall dispatch, with M, N and `tn_m`). Default-off knobs that change the
  kernel are only proven by what the process says it dispatched.

## [1.7.0] - 2026-10-20

Stack bump to vLLM 0.32.0 (released 2026-10-18). torch / triton / torchvision are unchanged: 0.32.0's own
`docker/Dockerfile.rocm_base` pins the same release/2.13 trio as 0.31.0, so everything below is what the
release itself moves.

### Added
- **Upstream 4-bit KV cache for ROCm (`--kv-cache-dtype ultraquant_4bit`, vllm#57057) is now available**
  to serve, on top of the repo's own TetraAttention (`KVCACHE_DTYPE=kv4`). UltraQuant is AMD's 4-bit KV
  format (Hadamard rotation, one power-of-two scale per 32 channels, about 2x the density of FP8;
  released with "ROCm gains the 4-bit ultraquant_4bit KV cache"), documented on MI355X. **Not yet measured
  on the R9700** and not yet A/B'd against fp8 or TETRA; `fp8` stays the default and `kv4` stays the
  measured 4-bit option until the gate says otherwise. The image needs no change: it is vLLM's own KV
  dtype, gated to the launch only.
- MiniCPM-V 4.7 support (`RADIANCE_MINICPMV4_7`) is native in 0.32.0 (vllm#58674): `sly/patch_minicpmv4_7.py`
  leaves the Dockerfile patch loop into `ci/unused_patches.txt`, and the patch now SKIPs on a tree that
  already carries the model instead of overwriting 0.32's newer files with its 0.31-era copies.
- The 0.31.0-era aiter hold is lifted: vLLM 0.32.0 pins AITER v0.1.24.post1, whose
  `aiter/ops/triton/__init__.py` carries the `unified_attention` alias again (verified in the
  v0.1.24.post1 tree), so `ROCM_AITER_UNIFIED_ATTN` stays usable at the new pin.
- Serving `ultraquant_4bit` together with DFlash drafting needs
  **`--kv-cache-dtype-skip-layers sliding_window`**: the run-wide KV dtype also reaches the
  drafter's per-layer backend selection, and the head-128 sliding-window / non-causal DFlash drafter
  geometry has no backend that accepts `ultraquant_4bit` (the crash is a loud backend-selection
  failure at engine init). This is upstream's own escape hatch (the same list TurboQuant uses for its
  dense-model boundary layers, which is empty for hybrids), so the 16 full-attention layers still take
  the UltraQuant backend while the drafter keeps `TRITON_ATTN` on its `auto` (bf16) window cache.

### Changed
- **vLLM 0.31.0 -> 0.32.0.** Every `sly/` patch re-anchored with identical behaviour (details in
  `sly/README.md` and the patch files): `patch_skinny_gemm` (0.32 added a `VLLM_BATCH_INVARIANT`
  early-return; the hook now sits after it, so a determinism serve keeps the deterministic GEMM),
  `patch_gdn_metadata` (0.32 removed the "all rows drafted nothing" early-out from the spec-mask block -
  the numpy fast path keeps that; and the pure-spec-block index slice is upstream now, so the 0.32 shape
  keeps only the cached arange/empty), `patch_gdn_lazy` (abstract.py's RecoverSSM guard renamed to
  `use_replayssm`; the `bt_row_idx` locals moved into `_copy_mamba_state_block`, both skip hooks
  re-anchored to the call sites), `patch_w4a16_tiles` (the stock W4A16 kernel takes `stride_bn`, the
  launcher gained stride asserts - the 0.32 `stride(1)` one guarded for tiled weights, see Fixed - the
  skinny limit grew 1.2x and moved into `pack_skinny_int4`; for the
  LAYOUT 0 path the stride is carried, the tiled layout is addressed absolutely as before),
  `patch_nvfp4_mxfp4` (a `_is_mxfp4_w4a8_fp8` branch moved between the NVFP4 return and the MXFP4
  check), `patch_cactus` (the rejection kernel gained `watermarking_skip_mask`; `cactus_delta` anchors on
  the new tail). One behaviour note: **MRV2 is now the default model runner on ROCm** (#56360) and cascade
  attention was removed upstream - the production launch used neither.
- aiter 0.1.23 -> 0.1.24.post1 (vLLM 0.32.0's AITER_BRANCH, exactly).
- transformers 5.17.0 -> 5.19.0 (newest inside 0.32.0's `>=5.16.1,<5.20.0`; also removes the old
  MiniCPM-V AutoProcessor caveat, which needed `>=5.18`). PyPI dependency set regenerated
  (`constraints.txt`, 78 changed pins) by `ci/resolve_stack.py`; python stays 3.12 (0.32 dropped 3.10).

### Fixed
- `sly/patch_w4a16_tiles`: guard `rdna_hybrid_w4a16`'s new 0.32 stride assert for tiled weights.
  0.32 added `assert b_q.stride(1) == 1` ("Weight rows must be contiguous") to
  `triton_w4a16_skinny_fmt_gemm`; the assert means innermost-contiguity and is written for 2-D
  weights. On a 4-D `radiance_w4a16_tile` weight stride(1) is the block stride (the tile addressing
  computes its indices and never reads `stride_bn`), so the assert fired at the first 1.7.0 UltraQuant
  start on the drafter's `fc` combine projection (M-skinny -> tiled store). The guard keeps the assert
  for 2-D weights only; the 4-D tile blocks stay checked by the patched `numel` equality. Found on the
  first live UltraQuant start, fixed in-patch and verified by patch dry run (151 hunks, pass 2 all NOOP).
- `patch_skinny_gemm`: restore the module-level `import radiance_gemm` that the 0.32 re-anchor of
  `patch_skinny_gemm.py` dropped. The 0.31 shape inserted the import by rewriting the
  `def rocm_unquantized_gemm_impl` anchor; the 0.32 body-only re-anchor shipped the hook text without
  the import, so the first indunitized-GEMM call (inside the compiled dflash2 candidate-selector
  graph at profile time) died with `NameError: _radiance_gemm is not defined`. The import is a second
  idempotent hunk now (anchored on the def signature, unique in 0.31 and 0.32 trees).
- `sly/patch_ultraquant_gqa` (new): rebuilds `_ultraquant_continuation_prefill`'s flash-attn-less
  fallback. Two live failures on the same request shape (chunked prefill, >2048-token prompts,
  24 q / 4 kv GQA): upstream passed the 4-head K/V to torch SDPA at the 24 query heads via
  `tensor.expand()` — expand only grows singleton dims, so the engine died with "expanded size
  of the tensor (24) must match the existing size (4)"; and SDPA's `enable_gqa` fixed the shape
  but then OOM-killed the engine on a long cached_len, because without flash-attn torch routes
  grouped-query SDPA through the math backend, which materializes the `Hq × cache_len` score
  tensor (746 MiB for one layer of a ~40k-token prompt) while the KV pool holds 0 B free —
  `--gpu-memory-utilization` changes do not help (the pool is sized to the util either way).
  The fallback now calls vLLM's Triton unified kernel (the same dense call shape as the
  sinks/head_dim>256 branch in the same function: GQA-native, online-softmax tiles, which is
  what `TRITON_ATTN` runs for these layers anyway); the FA2 varlen branch stays for
  flash-attn-present builds. Verified live across three crash cycles (expand CPython
  shape error -> SDPA math-backend OOM of 746 MiB score materialization -> success).
- Continuing the same patch (`patch_ultraquant_gqa`, hunk 2): the per-layer worst-case
  `k_full_buf`/`v_full_buf` concat buffers underneath it OOM-killed the serve as well
  ("grown once to worst case" = 128 × 2048 token block-table capacity at 262k context →
  512 MiB per side, cached on every one of the 16 full-attention layers = 16 GiB worst
  case, with a 512 MiB first-touch alloc at request time while the pool holds 0 B free).
  Both concats now come from the shared workspace manager, in the same
  `get_simultaneous` call as the dequant K/V targets (four adjacent partitions of one
  scratch tensor; the dequant call in the same function already proved request-time
  workspace growth is permitted — the workspace is only locked during graph capture).

### Measured
- Live on the R9700 (2026-10-19, three 1.7.0 candidates serving the same probe set): **`ultraquant_4bit`
  without speculative decoding at 200k/0.87: 698,181 KV tokens (3.49x concurrency)** vs **fp8 in the same
  window: 310,038 (1.55x)** — 2.25x the pool, matching the 272-vs-512 bytes-per-token ratio; correct probe
  answers at both temperatures, 38k-token prefill ~1.1 ms/token, two engine crashes fixed along the way
  (continuation-prefill GQA/OOM, per-layer concat buffers). **UltraQuant with DFlash drafting degenerates
  into token loops from the first verify step** (fp8 + drafter and UltraQuant + no-drafter are both
  correct in the same probe set; drafter acceptance stays a healthy ~69 %, so the drafter is consistent
  with the corrupted verify logits — the fault is in 0.32's UltraQuant padded-spec
  verify geometry, not the drafter), so UltraQuant serves without a drafter until upstream fixes it.
- Night gate green (2026-10-22, `full` mode, production launch, Swift-1.5 checkpoint, 210 W, second start, against the baseline of the previous release): KV pool 434,250 tokens, startup 276 s, 11.1965 tokens/step, acceptance 0.5678.
- BetterBench aggregate t/s: conc 1 = 132.95, conc 2 = 230.56, conc 4 = 355.39, conc 8 = 382.86.
- GSM8K 200 (cot zero-shot, greedy): 0.855.
- All gate checks passed (13 checks); report: https://github.com/SlyBase/vllm-sly-radiance/actions/runs/39863819834

## [1.6.0] - 2026-10-20

### Added
- **Nucleus Speculative Decoding baked into the image (`RADIANCE_NSD`, default `0` = off).** `sly/patch_nsd.py`
  joins the patch loop, so NSD no longer needs a bind-mount: `RADIANCE_NSD=1` (`RADIANCE_NSD_THETA`, default
  0.95) ORs the target-nucleus test into the rejection kernel. Mutually exclusive with Cactus (fails at import
  when both are set). Off by default; the default changes only after a GSM8K + ppl gate. `DRAFT_SAMPLE`
  (`greedy` default, `probabilistic`) is now a launcher knob in `serve.sh` as in `serve-mxfp4.sh`.
  CPU tests: `sly/tests/test_nsd_cpu.py`, `sly/tests/test_spec_knobs_cpu.py` (incl. patch order NSD/Cactus).
- **Opt-in wide tile for the drafter's `fc` at prefill M (`RADIANCE_DFLASH_FC_TILED_MIN_M`, default `0` = off).**
  The DFlash2 drafter's `fc` (`combine_hidden_states`, N = 5120, K = 25600) is the one drafter linear that
  runs at the target's token count: 12 calls at M = 4089 in a 47k prefill (chunk 4096) on the stock
  gfx12x heuristic's 128x64x64 tile, which was measured on decode batches. With the knob set (`2048` for
  chunk 4096, `1024` for chunk 2048) M above the threshold takes a 256x128x64 tile (8 warps, 1 stage;
  `RADIANCE_DFLASH_FC_TILED_CFG="BM,BN,BK,warps[,stages]"` overrides it) and M <= 64 is untouched. Each
  dequantized weight tile is read half as often. `sly/check_w4a16_fc_big_m.py` on the R9700 at 210 W
  (43 checks, 0 failures): output bit-identical to the stock tile at M = 513, 880, 1514, 1760, 4096; cell bench
  stock -> wide tile 24.4 -> 13.9 ms at M = 4096 (-43 %), 6.6 -> 5.6 ms at 1760 (-16 %), +5 % at 513. A server
  A/B (210 W, chunk 4096, ABBA, two windows) reads +0.3 / +0.4 % at 16k / 47k, inside the window drift: the
  end-to-end gain is about 0.7 % at 47k (12 calls x ~10 ms) and is proven by the cell bench, not the server arm.
  Off by default; no launch argument changes.
- **Build option `RADIANCE_GROUPM` (default `0` = off): M-band raster grouping for the W4A8 prefill
  GEMM.** `docker build --build-arg RADIANCE_GROUPM=16` compiles `radiance_mxfp4_fp8.so` with
  `-DRADIANCE_GROUPM=16`; the folded and the A-tiled prefill kernels then number their blocks in
  groups of 16 activation bands, so the blocks that share a weight tile are resident together and
  the weight is read once per group instead of once per band (the same idea as `kGroupM` in libr4d's
  fp8a8 GEMM). The map is a bijection over the grid: every output tile is computed once with the
  same arithmetic. Test builds only; it is not in the release image until a GPU window shows a gain.
- **Opt-in fragment-tiled `gdn_norm_quant` (`RADIANCE_MXFP4_TILED_OPROJ=1`, default `0`).** The GDN
  out_proj producer writes the same fragment layout as `add_rms_quant`/`silu_mul_quant`, so the out_proj
  GEMM (16 % of the prefill GEMM FLOPs) takes the A-tiled kernel from `A_TILED_MIN_M` upward. Cell bench: tiled
  output is byte-identical to row-major, GEMM +10..16 % on o_proj/out_proj. `down` already used a tiled
  producer (N = 17,408 is below the 18,432 limit).
- **Opt-in short-M tile (`RADIANCE_MXFP4_AT_TMS=2|3`, `RADIANCE_MXFP4_AT_TMS_MAX_M`, default off).** Smaller
  A-tiled row tile for M <= the given value; helps only M ~ 513..576 (padding), slower above.
- `sly/mxfp4/bench_prefill_cells.py`: times the real producers, checks tiled == row-major byte for byte, prints
  an output digest. New `ci/prefill_diag.sh` / `ci/prefill_trace_split.py` (rocprofv3 time split) and
  `ci/prefill_ab.sh` arms `O`, `O0`, `T4`, `OT`, `OTA`, `OTR`, `GSM=1`.
- `ci/prefill_ab.sh`: `SHORT=1` screening mode (one start per arm, three depths, three runs, no decode
  phase), arms `K2` (this option, via a bind-mounted `.so`) and `R5` (`R4D_ATTN_FP8=3`), and an
  optional `QUANT_FLAG` for `--quantization`.

### Changed
- **The measured prefill stack is the default in `serve-mxfp4.sh`.** `CHUNK` (and therefore
  `--max-num-batched-tokens`) ships `4096` instead of `8192`, `RADIANCE_MXFP4_TN4_MIN_M` ships `513`
  instead of `2048`, `R4D_ATTN_FP8` keeps its `3`, and three levers that used to be experiment-branch
  only now ship on because their kernels are in this tree: `RADIANCE_FUSED_NQ_REG=1` (register-resident
  row slice in the fused norm/act-quant producers, bit-identical), `RADIANCE_MXFP4_AT_SKIP_PAD=1`
  (SKIPPAD in the A-tiled prefill GEMM) and `RADIANCE_MXFP4_TILED_OPROJ=1` (fragment-tiled
  `gdn_norm_quant`, byte-identical output). `RADIANCE_FUSED_NORM_QUANT` ships `1` as well: the
  fused norm/act-quant producers are what read `TILED_OPROJ` (gated on the master in
  `radiance_fused_norm.py`), so without it that lever would do nothing -- `1` is what `README` has
  documented since 0.1.6 and what the production unit runs, this launcher now matches it.
  `RADIANCE_FUSED_NQ_REG` is **not** master-gated: the `.so` reads `nq_reg_v` once at load and every
  caller of the `radiance::*_quant` launchers honours it, `radiance_arnq.py`'s residual-stream
  epilogues (`RADIANCE_FP8_STREAM`, default `1`) included, so it acts with the master off too.

  Everything is still `${VAR:-default}`, and the default lives in the **launcher**, not in the kernel:
  the C++/Python side reads each knob and falls back to `0`, i.e. the stock path, so
  `--offload-device-only` assembly of the kernels is unchanged and turning a lever back off is an env
  var rather than an image rebuild. `CHUNK=8192 RADIANCE_MXFP4_TN4_MIN_M=2048
  RADIANCE_FUSED_NORM_QUANT=0 RADIANCE_FUSED_NQ_REG=0 RADIANCE_MXFP4_AT_SKIP_PAD=0
  RADIANCE_MXFP4_TILED_OPROJ=0 R4D_ATTN_FP8=3 ./serve-mxfp4.sh`
  reproduces the old server (`R4D_ATTN_FP8` was already `3` on `origin/main`; it is spelled out so
  the set is the complete pre-PR state -- `R4D_ATTN_FP8=0` is the `R5` arm, not a revert).

  Cost: the 4096 chunk gives back 3.5 % of the KV pool against 8192 -- measured at 262k context,
  423,463 tokens against 439,031 (15,568 fewer) -- and the `2x7551` row in
  `kv-profiles.tsv` is keyed on chunk 8192, so that host now falls back to vLLM's own profiling
  (safe, without the pin's +5.7 % margin) until a 4096 row is measured with `calibrate-kv.sh`.
  `TN4_MIN_M=513` has no memory cost: the wider tile is the same kernel, and the numerics are
  identical either way.

  At TP=1 the single-GPU profile still overrides an unset `CHUNK` to `2560`: that profile is the
  long-context shape (seqs 3, maxlen 220000) and its KV row in `kv-profiles.tsv` is keyed on chunk
  2560. The table below is therefore the **TP=1 measured shape**, not the TP=1 zero-config start:
  it was measured with `CHUNK=4096` (and seqs 8 / maxlen 65536) passed explicitly.
  `CHUNK=4096 MAXSEQS=8 MAXLEN=65536 ./serve-mxfp4.sh` reproduces it, `SINGLE_GPU_PROFILE=0` drops
  the override.

  Measured (one R9700, 210 W, BetterBench prefill, median of 8, prefix cache off, tok/s at 1.5k / 6k /
  12k / 24k / 47k prompt tokens). Control = the previous defaults; combination = the stack above on
  the same card in the same window:

  | arm | 1.5k | 6k | 12k | 24k | 47k |
  |---|---|---|---|---|---|
  | control | 2556 | 2620 | 2605 | 2418 | 2064 |
  | combination | **2787** | **2845** | **2780** | **2624** | **2379** |

  Same direction at 300 W: 3322 -> 3533 at 1.5k, 2814 -> 3150 at 47k. `sly/tests/test_prefill_defaults_cpu.py`
  pins the launcher values, their `${VAR:-}` form, the master/producer dependency and the `0` fallback
  in the kernels.

Kernel-level numerics change (fp8 attention legs; row relRMSE 1.7e-3 -> 3.1e-2, kernel cell digest identical for the GEMM levers). End-task quality gate (one image, ABBA C K K C, 210 W, thinking off, prompt cache off; C = the production unit's settings, K = the new defaults):

| | C | K |
|---|--:|--:|
| GSM8K-200 CoT zero-shot, flexible-extract | 0.845 / 0.845 | 0.850 / 0.845 |
| perplexity, fixed 4 891-token corpus | 2.4254 | 2.4289 / 2.4289 (+0.14 %) |
| prefill tok/s at 1.5k / 6k / 12k / 24k / 47k | 2483 / 2468 / 2409 / 2267 / 1984 | 2656 / 2727 / 2693 / 2561 / 2335 |
| prefill K/C | | +6.9 / +10.5 / +11.8 / +13.0 / +17.7 % |
| decode aggregate tok/s c1 / c2 / c4 (32 requests) | 121.9 / 223.4 / 319.2 | 121.7 / 226.4 / 301.0 |

Both quality criteria hold (GSM8K K >= C - 1 SE; ppl K <= 1.01 x C). Decode re-run (decode only, same image, ABBA, 32 requests per level): per-stream decode tok/s (median) c2 145.0 / 145.1 (C) vs 145.2 / 145.1 (K), c4 111.3 / 111.5 (C) vs 113.4 / 113.3 (K, +1.7 %); tokens per update 5.06 -> 5.27 at c4. The c4 aggregate reads 323 (C) vs 308 (K) because the K runs generated 2.5 % fewer tokens in a 2 % longer wall time (sampled outputs differ with the fp8 legs), not because a decode step got slower. The 4096 chunk costs 5 % of the KV pool at max-model-len 65536 (350 585 -> 332 960 tokens).

*Measured (one R9700, prefill-only sweep, same-window control; details in docs/PREFILL-4000.md):* at 300 W
the 1.5k prefill goes 3,318 -> 3,426 tok/s (+3.3 %) with `TILED_OPROJ=1` + `TN4_MIN_M=513`, 3,427 with chunk
4096 added (+6 % at 16k, +7 % at 47k, KV pool -3.5 %). 4,000 tok/s is not reached. K2 (`GROUPM`) gave nothing
beyond drift; the levers it measured ship in `serve-mxfp4.sh` since this section's *Changed*
entry, with the kernels in this tree.

## [1.5.1] - 2026-10-16

### Added
- **Cactus acceptance transform for speculative decoding (`RADIANCE_CACTUS_DELTA`, default 0.5;
  `0` = bit-exact stock).** `sly/patch_cactus.py` raises the V2 rejection kernel's acceptance threshold
  from the target probability q_n to h_n = clamp(q_n + sqrt(2*delta*q_n*(1-q_n)), 0, 1)
  (Cactus, arxiv 2604.04987), trading a bounded KL budget for a higher acceptance rate. Only the
  non-greedy Leviathan branch is touched; greedy, synthetic-rate and block-verification paths stay
  untouched, and delta=0 keeps the stock comparison bit-exact (the exp/log round-trip is guarded).
  **Behaviour change: the image now samples with delta=0.5 unless `RADIANCE_CACTUS_DELTA=0` is set.**
  Greedy requests are unaffected; sampled requests (temperature > 0) see a bounded drift from the
  target distribution in exchange for more accepted draft tokens per step.
  CPU-tested in `sly/tests/test_cactus_cpu.py`; the GPU A/B (acceptance, tokens/step, GSM8K) runs
  through the accept gate with the env set on the gate unit.

## [1.5.0] - 2026-10-16

### Added
- **TetraAttention: a 4-bit KV cache for the full-attention layers (`KVCACHE_DTYPE=kv4`, opt-in; fp8
  stays the default).** The 16 attention layers' K and V are Walsh-Hadamard rotated and stored as
  signed int4 codes with one e4m3 scale per token (272 bytes per head and token instead of fp8's 512).
  Their attention runs on a new HIP kernel (`sly/kv4/radiance_kv4h.hip`, backend `TETRA`, working name
  `KV4H` kept as an alias) that feeds the stored nibbles straight into `v_wmma_i32_16x16x32_iu4` (S = K
  Q^T with an int4 query) and `v_wmma_i32_16x16x16_iu8` (P as uint8 against each tile's max, V's nibble
  as 16 v in int8): no unpacking, no zero point. The DFlash drafter's head-128 sliding-window, non-causal
  attention runs on it too. The modules, the backend registry entries and the int4 drafter patch are baked into the image
  (`sly/kv4/install_kv4.py` and `sly/kv4/patch_int4_pth_rocm.py` are in the Dockerfile patch loop;
  the kernel is built on first use); nothing changes with `KVCACHE_DTYPE=fp8`. Every launch / format parameter
  is a knob (`RADIANCE_KV4H_*`, launch arguments, `sly/bench_kv4_attn.py` flags, `sly/kv4/tune_kv4h.py`
  sweep with a knob table). The Triton implementation (`KV4`) and a fake-quant backend (`KV4FAKE`) stay
  as reference / A/B paths.
- `sly/kv4/kl_score.py`, `kl_compare.py`: accuracy of a KV format against a bf16 KV cache
  (teacher-forced top-20 logprobs, KL / top-1 / perplexity per context bin); `sly/kv4/decode_delta.py`:
  the pure decode rate by the 150/450-token difference.

Measured (one R9700; engine A/Bs in one GPU window, fp8 = R4D_HYBRID):
- KV pool **593k tokens instead of 342k** (~1.75x; a full 262k context needs 4.25 GiB of KV instead of 8).
- Accuracy against a bf16 KV cache, 5 texts x 120k tokens: KL **0.0126** (fp8 0.0123), top-1 agreement
  95.3 % (95.6 %), perplexity +0.54 % (+0.06 %), flat from 4k to 128k; GSM8K-200 0.80 (0.79); needle at
  97k found at 10 / 50 / 90 %.
- Decode, ms per step at an 18k prefix: 1 stream **33.5 vs 35.0**, 4 streams **41.9-48.1 vs 45.7-46.8**.
- Cold prefill with `--max-num-batched-tokens 3456` (3328-token chunks): 8k / 24k / 85k **2.27 / 7.47 /
  36.7 s vs 2.34 / 7.72 / 38.0 s**. Keep the budget >= 2 x 1664 plus the draft slots: with half-size
  cells vLLM sets the attention block to 1664 tokens (fp8: 880), and a smaller budget prefills one
  block per step.
- Trade-offs: slightly less precision (above); prefix-cache hits at 1664-token granularity (a turn
  recomputes up to 1,663 tokens instead of 879); an offload tier written by an fp8 serve must not be
  reused by a kv4 one (the bytes are format-specific).
- Re-measured on 1.5.0 against an fp8 control in one GPU window (engine A/B, 262k context): KV pool
  **747,492 vs 439,031 tokens** (+70 %), cold prefill 8k / 32k / 64k **+6 / +7 / +8 %** (the fp8 control ran
  with the same 3456-token chunk; with the production chunk of 2048 the gap is about 3 points wider),
  1-stream decode 34.2 vs 35.1 ms per step, BetterBench conc 1 / 2 / 4 / 8 within run-to-run noise,
  GSM8K-200 0.855 vs 0.845. Against a bf16 KV cache (5 texts x 120k tokens): KL 0.0208 (fp8 0.0245),
  top-1 agreement 94.5 % (94.4 %), true-token NLL +0.0057 (fp8 +0.0004), i.e. about +0.5 % perplexity. Two
  224k-token requests at once fit without preemption; 20 minutes of mixed load: 542 requests, no error.
  Also run with `KVCACHE=ram` and `KVCACHE=ram KVCACHE_EXACT=1` (2 GiB tier): multi-turn follow-up is
  token-identical to a cold run. Not tested: the disk tier, kv4 on other cards than the R9700.

## [1.4.0] - 2026-10-16

### Added
- **Tuned int4 W4A16 MoE config for the R9700** (`moe-configs/E=256,N=512,device_name=AMD_Radeon_R9700,dtype=int4_w4a16.json`, 256 experts, N 512, group 128 — MiniCPM-V 4.7 / Qwen3.5-MoE-A3B shape). The image only shipped fp8 configs, so int4 MoE ran the default tiles. *Measured:* 1.2-1.7x per MoE call, ~+8 % end-to-end decode (MiniCPM-V 4.7, 210 W).
- **docs/MINICPM-V47.md**: serving recipe for MiniCPM-V 4.7 + DSpark on one R9700 (MXFP4 at load for the bf16 linears and the drafter, k = 8, `--attention-backend ROCM_AITER_UNIFIED_ATTN`), and its dead ends in docs/NOT-ADOPTED.md. *Measured:* BetterBench `--decode` 169.4 tok/s at 210 W (reproduced 169.4 / 169.3; Qwen3.8 + DFlash2 production 132.4 in the same window); the attention backend alone 146.8 -> 169.4; GSM8K 200 0.835 (bf16 base 0.85).
- **MiniCPM-V 4.7 model support (`RADIANCE_MINICPMV4_7=1`, default `0`).** Backport of vllm-project/vllm#58674 (merged 2026-10-11, after the 0.31.0 pin) so `openbmb/MiniCPM-V-4.7-35B-A3B` loads and serves: `sly/patch_minicpmv4_7.py` ships the `minicpmv4_7.py` model file, the `minicpmv4_6.py` refactor (+272/−63) that 4.7's `super()` chain depends on, and the registry entry. The PR's parser/reasoning/chat-template files are not carried (only reached by a tool-calling/reasoning request, not by load/serve). Gated: default off leaves the Qwen3.8 production image byte-identical. The model file reads `config.json` directly (no `MiniCPMV4_7Config` import), so it loads on the image's transformers 5.17; only the HF `AutoProcessor` for `model_type: minicpmv4_7` needs `transformers>=5.18` (raise the pin, `pip install -U transformers` in the container before serving — the pin is metadata, not an import guard). GDN geometry (head_k/head_v 128/128, conv 4), full-attention geometry (head_dim 256, 2 KV heads) and MoE (256 experts / 8 active) match the R4D kernels. *Measured:* import of `MiniCPMV4_7ForConditionalGeneration` + the 4.6 refactor verified clean in a throwaway container (bind-mount of the two patched files, no GPU); end-to-end serving on the R9700 is the release gate, not the merge gate.

## [1.3.4] - 2026-10-13

### Added
- **`KVCACHE_EXACT=1` (default `0`; needs `KVCACHE=ram`/`disk`): bit-exact cached resumes + checkpoint retention.** Six new `kv-cache/` patches (canonical prefill chunks + checkpoint retention), applied at container start, all FATAL on a failed anchor and inert with their env gates at `0`. A prefix-hit prefill now runs on the same fixed chunk grid as a cold prefill (cached == uncached in the low bits), and the GPU/tier caches stop keeping GDN/drafter checkpoints at grid points nobody resumes from. Flag off: the generated serve command is byte-identical to before. Author's bench notes (not yet GPU-verified in this repo): follow-up turns served from cache 56 → 77 % (4 agents), 69 → 85 % (3 agents); a GPU A/B window is the release gate, not the merge gate.

## [1.3.3] - 2026-10-13

### Added
- **`STARTUP_CACHE=1` (default `0`): faster boots, self-invalidating build caches.** `serve-mxfp4.sh` now keys its cache dir on image **ID** + GPU arch (a re-pulled tag or another card gets a fresh dir instead of reusing stale graphs), persists the comgr / tvm-ffi / tilelang JIT caches across `--rm` boots, compiles `radiance_mxfp4_fp8.so` once per (source, flags, arch, image ID), and prunes stale cache trees when the disk passes 65 %. A miss is always safe (the slow path rebuilds). Measured (one R9700, approximate): comgr+tvm-ffi+tilelang 189 s → 151 s per boot; the `.so` ~30 s. Flag off: the generated command is unchanged.

## [1.3.2] - 2026-10-13

### Fixed
- **Lazy GDN without speculative decoding is deterministic again.** In 1.3.1, `RADIANCE_GDN_LAZY=1`
  without a drafter gave different logprobs for the same cold request from the second request on
  (eager: bit-identical). Cause: the pre-forward materialize (mode 0) zeroed the stash headers at
  block-table column `dst_col + 1`. Without a drafter there is no stash block, so that column lies past
  the request's blocks and can hold a stale id of a live block; the zeroing hit live GDN state.
  Proven on the GPU window: masking that column made lazy bit-identical to eager.
  - `radiance_gdn_lazy.temporal_enabled()`: the lazy temporal path (skip of vLLM's temporal copies +
    materialize) runs only when the mamba groups own a stash block (`num_speculative_blocks > 0`).
    Without a drafter vLLM's exact Triton copies run, as in eager.
  - libr4d `gdn_lazy_materialize` (rx10 patch): new mode bit `LZ_MODE_STASH`. The kernel reads or
    zeroes column `+1` only when the bit is set, so a wrong caller cannot hit a foreign block.
  - CPU tests: `sly/tests/test_gdn_lazy_cpu.py`.

### Measured
- GPU window 2026-10-13, image `1.3.2-rocm10.1`, production argv, bf16 SSM state, fp8 KV:
  - No spec, one cold 30,926-token chat request, 2 runs per arm: eager run 1 = run 2 (bit-identical);
    lazy runs 1 and 2 = eager (tokens and logprobs bit-identical, 148 tokens). 1.3.1 lazy: run 2
    diverged at token 0.
  - Spec (DFlash2, 7 tokens), lazy, turnbench EXACT, 3 sessions x 7 turns up to 110k tokens:
    HEALTH PASS, every cold turn exact, cached vs cold drift 16 of 18 GPU-path turns (eager 1.3.1 on
    the same bench: 18 of 18). The cached-path drift is the known prefix-cache drift of eager too,
    not a lazy defect.
- The acceptance night gate has not run on 1.3.2; this release is cut by hand (`release.yml`).

## [1.3.1] - 2026-10-12

### Fixed
- **The lazy GDN stash path no longer crashes without speculative decoding.** `RADIANCE_GDN_LAZY=1`
  read the stash column (`block_table_tensor[:, 1]`) unconditionally in `gdn_attn.py`. That column
  exists only when a drafter runs (`num_speculative_tokens > 0`); without DFlash the block table is
  one column wide and the index raised `IndexError: index 1 is out of bounds` at boot. The stash
  mechanism (column 2 / the stash block) is a speculative-decode concept, so it now activates only
  when `num_speculative_tokens > 0`; the lazy materialize path (temporal states) is independent and
  runs either way. *Measured: pending — the no-spec lazy arm crashes at boot before this fix and has
  not re-run on the GPU window; the lazy path stays default OFF.*

## [1.3.0] - 2026-10-11

### Added
- **bf16-state variants of the lazy GDN kernels** (`gdn_lazy_update` and `gdn_lazy_materialize`,
  `..._bf16_bf16state`). Production runs `--mamba-ssm-cache-dtype bfloat16`, but libr4d rx10 only
  shipped fp32/f16-state variants — so `RADIANCE_GDN_LAZY=1` died at boot with "no materialize
  kernel for a torch.bfloat16 state cache". The kernel bodies were already templated on the state
  dtype (the bf16 load/store primitives exist from the eager kernels); this adds the missing
  bf16state translation units, declarations, pybind bindings and registry rows. *Measured: the lazy
  arm boots and serves on the bf16 state cache (the multi-turn gate, `kv-cache/turnbench.py`, passes
  HEALTH — no empty replies, no loops — with logprob drift on the same order as the eager control);
  the no-spec lazy arm still crashed at boot (fixed in 1.3.1); the lazy path stays default OFF.*

## [1.2.2] - 2026-10-11

### Fixed
- **The lazy GDN state snapshots (`RADIANCE_GDN_LAZY=1`) are wired into the image again.** Since the
  revert on 2026-09-17 the feature was dead in every image: `radiance_gdn_lazy.py` was missing from
  the COPY allowlist and `patch_gdn_lazy` was not in the build loop, so the flag was a silent no-op.
  The patch itself was also written against the pre-0.30 tree and broke in three places: `abstract.py`'s
  `get_kv_cache_spec` (rebased onto `use_kda_recoverssm` / `num_speculative_tokens`), the shared-build
  fast path (dropped: `patch_gdn_shared_build` is not in the loop, so the full build path is the only
  one the image takes), and all nine `mamba_utils` hunks (rebased onto the 0.30 fused align kernels,
  which gained the `TEMPORAL_TILES` constexpr). Every hunk now carries its own idempotency sentinel.
  `radiance_gdn_lazy.py` was also written against the pre-0.30 `mamba_state_copy_funcs` (a flat
  per-state tuple); 0.30 restructured it into a per-`MambaAttentionBackendEnum` dict, so the
  `_Tables` lookup now indexes `copy_funcs[layer.mamba_type][state]` — the old code crashed with an
  `IndexError` on the first GDN layer. **The multi-turn correctness gate (`kv-cache/turnbench.py`)
  is not yet green on the GPU window; this release ships the wiring and the crash fix, with the
  lazy path still default OFF, so it changes no production behaviour.**

## [1.2.1] - 2026-10-10

### Fixed
- **The KV-cache offload modes (`KVCACHE=ram|disk`) work again on vLLM 0.30, i.e. on every image since
  0.4.0.** The six "always" patches were written against vLLM 0.27.1; four of them stopped part-way on
  the 0.30 tree, which left an offload tier that stored but never served (0 external hits). vLLM 0.30
  rebuilt the offload scheduler and carries part of the set itself: the load now starts at the local
  boundary (mixed-hit lookback + assertion), Mamba states are stored per retained checkpoint and
  `--prefix-cache-retention-interval` (default 0) keeps only the replay boundary and shared-prefix
  junctions (mamba-stride), store reachability is judged on the absolute grid (swa-align). Those hunks now
  report `SKIP` through the new `_patchlib.skip_if_upstream`; eagle-groups got a second anchor shape;
  reconcile-reask, touch-all and align-last-block apply unchanged; vLLM 0.31 (the pin on `main` since
  1.1.0: multi-line annotator call, no `_touch`, `_make_boundary_key` with request context) is carried
  too. The 0.27.1 shapes still apply, and `ci/patch_dryrun.sh` now runs the ram-mode list against the
  pinned vLLM so the next bump fails `ci` instead of a boot WARNING.
- **Tier hits landed two turns back.** With the eagle drafter annotated, the scheduler commits the Mamba
  boundary state one block before the aligned prompt end, while the drafter group's retained tail ended
  at the aligned end, so the next turn's lookup found no complete window there and fell back to the
  previous turn's junction (37-56k tokens recomputed per tier turn). `patch_swa_eagle_replay_tail.py`
  keeps one more drafter block per reachable boundary (`RADIANCE_SWA_EAGLE_REPLAY_TAIL=1`, a superset of
  the stock mask); the tier hit now lands where a GPU hit lands. Without the eagle annotation (upstream's
  default for this model) the hit lands 4-5 turns back, so the annotation stays on.

### Added
- `kv-cache/patch_offload_boundary_trace.py`: `RADIANCE_OFFLOAD_BOUNDARY_TRACE=1` logs every Mamba
  boundary-state hand-off and its fate (stored / dropped and why). Silent otherwise.
- `TIERBENCH_API_KEY` for `tierbench.py`, `equivbench.py`, `turnbench.py` against a server started with
  `VLLM_API_KEY`.
- `kv-cache/README.md`, "vLLM 0.30 and later": what each patch does on the new tree and why.

### Measured
- turnbench, 3 sessions x 7 turns, step 18k (398k tokens against a 331k GPU pool), `KVCACHE=ram` 16 GiB,
  production launch + vision, second start: tier hits C6/A7/B7/C7 at 94,080 / 112,896 / 117,376 / 113,792
  tokens (one block before the previous prompt end) against 77,952 / 94,976 / 100,352 / 77,952; 20-21k
  tokens recomputed per tier turn against 37-56k; tier turn wall 17-20 s against 29-41 s. Repeated on image
  1.1.1 (vLLM 0.31.0): tier hits at 94,160 / 112,640 / 117,920 / 114,400, 19-21k recomputed, 16.7-19.8 s,
  cold twins first divergent token 63 / 19 / 2 / none, max |dlogprob| 0.13-0.18. HEALTH pass on both images. Cold twins of the four tier turns (bf16 SSM cache): first divergent token 52 / none / 3 /
  none, max |dlogprob| 0.24 / 0.33 / 0.06 / 0.16 -- the same positions as without the patch and the same
  kind of drift as the GPU-hit turns of the run, so the tier adds none of its own; bit-exactness is not
  shown on this build. Single-stream decode with the tier on is unchanged. Image binaries unchanged:
  `kv-cache/` rides the `/patches` mount and is applied at container start.

## [1.2.0] - 2026-10-07

### Added
- **Sharded MXFP4 checkpoints (low-RAM loading) + local source reuse.** `fp8_mtp.py`
  (the one-time build behind `setup-mxfp4.sh`) now reads a source checkpoint in **either**
  layout — AMD's single `model.safetensors` **or** the standard HF sharded layout
  (`model.safetensors.index.json` + `model-0000X-of-0000Y.safetensors`) — and **writes sharded
  output by default** (5 GiB shards; `RADIANCE_SHARD_GIB` to resize, `RADIANCE_SINGLE_FILE=1` to
  restore the single-file output). A sharded checkpoint is what unblocks 16 GiB hosts: vLLM loads
  it shard-by-shard (one shard mapped at a time), so the peak host RAM for the weight load is the
  largest shard instead of the whole ~19 GiB model. The serve path (`serve-mxfp4.sh`) is already
  layout-agnostic — it hands vLLM the checkpoint directory — so a sharded build serves with no
  further change. Every copied body tensor is byte-identical to the source (verified), and the
  fp8 MTP head is unchanged (same `F8_E4M3` dtype, per-channel scale, ~2 % rel err).
- **`SRC_LOCAL` in `setup-mxfp4.sh`: reuse an already-downloaded source snapshot.** Point
  `SRC_LOCAL` at a directory holding `model.safetensors` or `model.safetensors.index.json` (any
  layout) and the ~19 GiB pull is skipped — machines that already have the weights via another
  workflow no longer re-download them. The container mount now bind-mounts the source at `/src`
  (was: the HF cache path), so a local directory anywhere on the host works, not just a snapshot
  under `~/.cache/huggingface`.

### Changed
- `setup-mxfp4.sh` step 3 reports "source checkpoint" (was: "AMD's MXFP4 release"); the
  reclaim-`~19 GiB` hint now only prints when a download actually happened (not for `SRC_LOCAL`).

Measured: no kernel change, so decode/prefill/KV pool are unaffected. Engine memory with a
16 GiB container cap, fresh boot per run, 4 runs: file-backed RSS of the engine 12.3-12.7 GiB
(single file) vs 5.0-5.3 GiB (5 GiB shards), anonymous RSS 2.2 GiB in both, no OOM kills, load
time unchanged (about 210-250 s to ready). The container cgroup still reaches its cap, and under
real host pressure the single file swapped heavily; see docs/TECHNICAL.md. The change moves the one-time
build and the serve-time weight load: a 16 GiB host loads a sharded checkpoint with peak RAM at one
5 GiB shard instead of the full model (minutes vs. hours of swapping); a `SRC_LOCAL` snapshot skips
the ~19 GiB pull. Copy fidelity is byte-exact (verified against a synthetic single-file **and**
sharded source); the fp8 MTP head is numerically unchanged (~2 % rel err, MXFP4 was ~11.6 %).

## [1.1.1] - 2026-10-08

### Fixed
- **Split-K decode GEMM could read stale partials.** The W4A8 decode kernel
  (`radiance_mxfp4_fp8_gemm_decode`, every MXFP4 linear at M <= `RADIANCE_MXFP4_DECODE_MAX_M` and, since 1.0,
  the wide band up to `RADIANCE_MXFP4_WIDE_MAX_M`) splits K over 2 or 4 blocks on narrow shapes (o_proj,
  out_proj, down, in_proj_ba) and the last block to arrive sums the partials. Only thread 0 fenced before the
  counter bump, and `__syncthreads` is workgroup scope, so the other threads' partial stores were not
  guaranteed visible to the reducing block on another CU. Now every thread fences, thread 0 bumps the
  counter with an agent-scope acq_rel atomic, and the reducing block fences again before it reads
  (the pattern libr4d's tiled W4A8 split tail documents for the same bug). Production runs this kernel
  on every decode/verify step. The same fix is in the opt-in AutoRound, EsCHA (both kernels) and the
  second ParoQuant decode kernel (the first already fenced on every thread) and in ggz14's root copy of
  the MXFP4 kernel. Written 2026-10-04 as 0.7.1 and never released; ported onto 1.1.0 unchanged.
- **Lazy GDN: a prefill step after a prefix hit could run from a stale state** (opt-in, only with
  `RADIANCE_GDN_LAZY=1`; production does not set it). `r4d_gdn_lazy_materialize` in `sly/r4d/r4d_extras_rx10.patch`
  returned without migrating the state when the stash column `bt[base_col + 1]` was null, even with no
  candidates to replay. That column is null when a prefill step spans more than one mamba block (block 896,
  `--max-num-batched-tokens 2048`) on a request's first step after a prefix-cache hit, so the step started from
  whatever the new running block held. The stash is now required only when count > 0; with none the kernel
  copies base -> dst. Decode (the lazy update kernel) is unchanged. Ported from libr4d-rx13 rx17 as published in
  zzpanic/qwen3.6-vllm-gfx1201-launchers `6147726` (validated there: offload-tier resume bit-identical, deep
  multi-turn gate 48/48 against 7/48); their stale-stash counters are not part of this fork's kernel.

### Added
- `sly/mxfp4/check_decode_splitk.py`: alternates two inputs launch after launch and requires every
  output to be bit-identical to its golden, per production shape x M x split, including the wide band.

### Measured
- Pending: `check_decode_splitk.py` on 1.1.0 (control) and 1.1.1, decode step A/B, GSM8K 200;
  lazy GDN: a prefix-hit multi-turn run with `RADIANCE_GDN_LAZY=1` against eager GDN.

## [1.1.0] - 2026-10-07

The newest stack that still runs on ROCm 10.1: vLLM 0.31.0 on the torch / triton / torchvision / aiter combination vLLM's own
ROCm base builds, all of it AMD's prebuilt rocm10.1 wheels. No new knob.

### Changed
- **vLLM 0.30.0 -> 0.31.0** (released 2026-10-05). Every `sly/` patch was re-anchored against v0.31.0 (details in
  docs/TECHNICAL.md, section 1.1.0): the DFlash context-KV hooks (`patch_dflash_fused_kv_fp8`, `patch_dflash_w4_packed`,
  `patch_w4a16_fuse`), `patch_gdn_metadata`, `patch_w4a16_tiles`, `patch_fused_norm_quant`, `patch_adaptive_width`,
  `radiance_lookup_draft` (DFlash2's `top_k` / `candidate_sampler`), `radiance_r4d_attn`. Behaviour is unchanged.
- **torch 2.12.0 -> 2.13.0+rocm10.1.0**, **triton 3.6.0 (PyPI) -> 3.8.0+git669b31ac.rocm10.1.0**, **torchvision 0.27.0
  (compiled) -> 0.28.0+rocm10.1.0 (AMD wheel, `amd-torchvision-device-gfx1201`)**: the exact pairing vLLM 0.31's
  `docker/Dockerfile.rocm_base` builds (release/2.13, Triton 669b31a, vision v0.28.0), from AMD's whl-next index. Triton is
  hash-pinned (`TRITON_BUILD`, `TRITON_SHA256`); torchvision is no longer compiled in the default build (still is for a
  source-built torch). torch 2.14 is on the index but is not what vLLM pins. The 0.5.0 - 0.5.4 GPU hang was torch 2.13 with
  triton 3.7.1 outside upstream's pairing; this release is upstream's pairing.
- **aiter 0.1.22.post1 -> 0.1.23** (vLLM 0.31's `AITER_BRANCH`). 0.1.23 still has the `aiter.ops.triton.unified_attention`
  alias vLLM's `rocm_aiter_unified_attn` imports; Renovate stays below 0.1.24, which dropped it. aiter 0.1.23 imports
  **flydsl** (pinned 0.3.4.1 in aiter's requirements.txt) at `import aiter`; aiter is installed `--no-deps`, so the first
  build failed at engine start with `No module named 'aiter.ops.triton.unified_attention'` (the compat finder swallows the
  real ImportError). flydsl 0.3.4.1 is now installed explicitly and the release-stage check asserts it.
- **transformers 5.18.0 -> 5.17.0**: vLLM 0.31 declares `transformers >= 5.10.4, < 5.18.0`; 5.17.0 is the newest it allows
  (Renovate capped below 5.18.0). `constraints.txt`: `openai-harmony` -> `oss-harmony` (vLLM 0.31's rename), nothing else moved.
- **libr4d 5dc6302 -> a3e4833** (Renovate #104): the new commit only touches libr4d's README (7 added lines), so the kernels and the `r4d_extras_rx10` patch chain are byte-identical to 1.0.0. The upstream-sync PR #103 (stilldeadcode README, no image file) is not taken. ROCm base and base-image digests are unchanged.

### Removed
- Four patches left the apply loop because vLLM 0.31.0 contains them: `sly/patch_short_prefill` (GDN 1-token prefill),
  `sly/patch_gdn_nonspec_mask`, `sly/patch_mamba_align_retire` (vllm#55450, already native in 0.30.0) and
  `sly/patch_rocm_load_max_split` (0.31 gates the load-time allocator scope on `is_cuda_alike()` and also applies it to
  `profile_run`). The files stay in the tree for the 0.30.x lineage (`ci/unused_patches.txt`).

### Measured
- pending: decode step gap, prefill 8k / 32k / 64k, c8 arrivals, TTFT 160 tokens, KV pool (reference 436,906), GSM8K 200,
  startup time (fresh and second start), A/B/A against 1.0.0 in one 300 W window.
- pending: DFlash acceptance with the context-KV precompute inside the FULL graph (0.31), `lookup draft: installed` marker,
  `perseq` adaptive width on 0.31's varlen graphs.

## [1.0.0] - 2026-10-08

Longer prefills are faster, the KV pool is 11.5 % larger, concurrent decode is ~5 % faster, and the image moves to
ROCm 10.1 with torch 2.12. All measured on one R9700 at 210 W with the production launch, A/B/A in one GPU window,
second start.

### Added
- **`--attention-backend R4D_HYBRID`**: libr4d's paged prefill attention for prefill runs of 512 tokens or more
  (`RADIANCE_R4D_PREFILL_MIN_Q`), AITER unified attention for everything else, so decode, graphs and KV pool stay as
  they were. Prefill 2k / 8k / 32k / 64k **+2 / +3 / +13 / +23 %** (2375 / 2410 / 1976 / 1555 -> 2428 / 2506 / 2229 /
  1919 tok/s). Plain `--attention-backend R4D` is not recommended: decode 60.9 instead of 34.9 ms per step.
- **`RADIANCE_ADAPTIVE_WIDTH=perseq`**: per-request verify width (port of the Radiance engine's `adaptive_k`) on
  varlen FULL decode graphs. 8 concurrent requests with arrivals **+4.7 %** (401.7 / 403.5 -> 421.4 tok/s); one stream is
  untouched (bit-identical greedy output). Why ggz14's dynamic width lost and this one does not: TECHNICAL.md.
- **`RADIANCE_MXFP4_WIDE_MAX_M=192`**: the split-K decode GEMM kernel for M 129..192 instead of the padded 256-row tile.
  Time to first token of a 160-token prompt **-13.8 %** (109.6 -> 94.4 ms), c8 with arrivals +1.7 %. 192 is the edge:
  the folded tile is faster again at 256.
- Test packages of this work in `sly/tests/lessons/`.

### Changed
- **KV pool 391,193 -> 436,097 tokens (+11.5 %)** at 262k context: `--gpu-memory-utilization 0.98` with
  `--compilation-config.cudagraph_mode FULL_DECODE_ONLY` (was 0.9655 with FULL_AND_PIECEWISE). CUDA graph memory 1.24 ->
  0.22 GiB, peak activation 1.69 -> 0.65 GiB. Decode step, c8 and TTFT unchanged; 64k prefill runs without OOM. Util
  0.98 alone gives 404,947.
- **ROCm 10.1** (`rocm/dev-ubuntu-24.04:10.1.0-full`, HIP 7.16) and AMD's **torch 2.12.0+rocm10.1.0** (AMD ships no 2.11
  for 10.1), torchvision 0.27.0; triton 3.6.0, aiter 0.1.22.post1, vLLM 0.30.0 unchanged. Image tag
  `1.0.0-rocm10.1`. The torch >= 2.12 CPU spin that held torch back is fixed in ROCm 10.1. Performance is neutral (step
  35.35 / 35.59 / 35.13 ms, prefill within 1-2 %). Fresh compile caches on first start; to stay on 10.0 see TECHNICAL.md.
- README reference launch, options table and docs layout updated; the KV pool reference in AGENTS.md is now 436,906 (the full 1.0 launch, warm compile cache).
- `tests-lessons/` moved to `sly/tests/lessons/`; the working notes are folded into TECHNICAL.md.

### Removed
- `NOTES-A/D/F/H.md` (content is in `docs/TECHNICAL.md`, section 1.0.0).

### Credits
- The adaptive verify width and the band findings (wide decode tile) come from the Radiance engine fork
  ([StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance), our fork slydlake/radiance); the prefill
  kernel is libr4d.

### Measured
- Prefill (tok/s, control / R4D_HYBRID / control): 2k 2375 / 2428 / 2380, 8k 2410 / 2506 / 2450, 32k 1976 / 2229 / 1970,
  64k 1555 / 1919 / 1554. Greedy step 35.12 / 35.05 / 35.14 ms, c8 arrivals 395.7 / 391.8 / 395.9 tok/s, short-prompt
  greedy text identical, prompt NLL delta -0.0007.
- KV pool 436,097 (util 0.98 + FULL_DECODE_ONLY); greedy 34.89 ms (control 34.88 / 36.68), c8 401.9 (control 401.7 /
  414.4), TTFT 72 / 256 / 904 tokens unchanged, 64k prefill 1572.
- Wide band (edge 256 in the server run): TTFT 160 tokens 109.6 / 109.4 -> 94.4 ms, other prompts within 0.6 % except 256
  tokens (+9.7 %, hence the edge 192), c8 405.4 / 406.2 -> 412.8, greedy identical for prompts <= 160 tokens.
- Adaptive width: c8 arrivals off 401.7, uniform 408.8, perseq 421.4, off2 403.5; c4 steady unchanged; 30 % of decisions
  shortened, 4.15 verify rows saved per step; 8-way concurrent greedy diverges at near-ties (batch-shape numerics).
- ROCm 10.1: greedy 35.35 / 35.59 / 35.13 ms, prefill 2k 2357 / 2344 / 2385, 8k 2432 / 2382 / 2401 tok/s, KV 385,934 on
  the second start of the test run (fresh cache dirs), greedy text 4 of 8 identical (A/A: 8 of 8).
- **Release candidate as shipped** (ROCm 10.1 image, all 1.0 flags) against 0.7.0, same window, 210 W, base1 / rc / base2:
  KV pool 391,193 / **430,433** / 391,193 (+10 %; the varlen graphs of `perseq` and the 10.1 runtime take ~6k of the
  436k from the util/graph change alone); greedy 34.84 / 35.04 / 35.06 ms; TTFT 160 tokens 103.8 / **93.1** / 106.3 ms;
  prefill 8k / 32k / 64k 2666 / **2737** / 2556, 2128 / **2376** / 2083, 1645 / **2025** / 1627 tok/s (+5 / +13 / +24 %);
  c8 arrivals 418.3 / 411.0 / 407.9 (neutral in the combination; the isolated +4.7 % of `perseq` does not show here);
  multi-turn follow-up with a prefix hit 3.3–3.6 s on both.
- GSM8K 200 (cot zero-shot, greedy, flexible-extract): 0.84 (0.7.0 in the same window: 0.83).
- **BetterBench full at 300 W** (1.0.0 then 0.7.0, same window): weighted decode 135.8 / 137.4 tok/s (within noise);
  prefill 1.5k / 6k / 12k / 24k / 47k 3132 / 3136 / 3105 / 2949 / 2635 against 3108 / 3049 / 2946 / 2648 / 2164 tok/s
  (+1 / +3 / +5 / +11 / +22 %); concurrency 1 / 2 / 4 / 8 / 16 120 / 213 / 338 / 461 / 466 against 121 / 219 / 338 /
  446 / 449 tok/s; TTFT 47k 17.9 s against 21.7 s; KV pool 436,906 against 391,193 tokens.
- Not adopted (docs/NOT-ADOPTED.md): gated gate_up + SwiGLU fold, int4 lm_head LEAN configs, fp16 SSM state, draft refill
  after a prefix hit, plain R4D backend.

## [0.7.0] - 2026-10-04

### Fixed
- **0.4.6 – 0.6.2 did not start on the GPU.** aiter 0.1.24 (Renovate, `9d8c19d`) dropped the module
  alias `aiter.ops.triton.unified_attention`, and vLLM 0.30.0's `rocm_aiter_unified_attn` backend still
  imports it. EngineCore died during model construction with `ModuleNotFoundError`. The traceback
  surfaced in `qwen3_5.py` → `make_layers`, which is why transformers was suspected first. aiter is
  back on **0.1.22.post1**, the version production 0.4.1 runs, and Renovate holds it below 0.1.24 until
  vLLM imports the new path.

### Changed
- **PyTorch is AMD's prebuilt wheel instead of a 2-hour source build.** `torch==2.11.0+rocm10.0.0` and
  `amd-torch-device-gfx1201` come from `stable.repo.amd.com/rocm/whl-next`, built by AMD for exactly
  this ROCm release, and run against the image's own `/opt/rocm`. ROCm 10.0 is TheRock-based and
  loads the wheel's `.kpack` device code. Four pieces make it fit:
  - `fix_amd_torch_metadata.py` drops the wheels' `rocm[libraries]` / `rocm-bootstrap` /
    `triton==3.8` requirements. Otherwise pip silently replaces torch with the CUDA torch from PyPI.
  - a `rocm_sdk/` stand-in preloads torch's ROCm libraries from `/opt/rocm`, so the process has one
    HIP runtime.
  - `torch/lib` is not stripped; strip breaks the wheel's `libtorch_hip.so`.
  - the stack stage now fails if a non-ROCm torch ever ends up in the venv.
  
  Triton stays 3.6.0 (the PyPI wheel, as in 0.6.2), torchvision 0.24.1 is compiled against the new
  torch. The source build remains available as `--build-arg TORCH_FROM=torch-wheel` (or `build.yml`
  input `torch_from_source`) for a ROCm release AMD has no wheel for yet.

### Measured
- Accept gate, `full` (run 37202109954, image built from this change with transformers 5.17.0; this
  release keeps 5.18.0, which was cleared of the crash above): **PASS**. BetterBench conc 1/2/4/8
  120.1 / 203.1 / 308.1 / 374.5 t/s (0.97–1.05× baseline), acceptance 0.476 (base 0.468), GSM8K 0.835
  (base 0.845), all log markers. Soft misses: KV pool 379,461 tokens (0.98× of the baseline,
  −1.3 % against production 0.4.1's 384,316), startup 316 s (base 186 s).
- Cold build on the runner: ~30 min instead of ~2 h 45 min. Image 5.27 GB.

## [0.6.2] - 2026-10-04

Build only: the image contents are the same stack (torch 2.11.0, triton 3.6.0, torchvision 0.24.1,
aiter 0.1.24, vLLM 0.30.0). Nothing changes at runtime.

### Changed
- **The torch wheel comes from ghcr.io instead of the runner's build cache.** The torch compile
  (~2 h of a ~2 h 45 min cold build) moved into its own stages (`buildbase` → `torch-build` →
  `torch-wheel`). `build.yml` pushes that target once per torch definition to
  `ghcr.io/slybase/vllm-sly-radiance-torch:<tag>`, the tag from the new `ci/torch_key.py`, and
  passes it as `TORCH_FROM` from then on. Before, the wheel lived only in the runner's BuildKit
  cache, and that cache is lost whenever the disk fills or someone runs a prune. That happened on
  2026-10-04: the cache was gone, and a transformers-only PR compiled torch again. A plain
  `docker build .` still compiles torch locally, because `TORCH_FROM` defaults to the in-file stage.
- **triton is the PyPI wheel of the same tag**, hash-pinned with the new `TRITON_SHA256` ARG,
  instead of a 25-minute source build. The manylinux wheel ships the AMD backend with its own LLVM,
  HIP headers and device bitcode, and loads `libamdhip64.so` at runtime. That is what the source
  build against this base produced too. The anchor in `patch_gfx1201.py` (`triton/backends/amd/driver.py`)
  is byte-identical in the wheel. A triton bump now needs the new hash: the Renovate PR note says so,
  and a stale hash fails at the download instead of installing a different file.

### Measured
- Cold build on the runner (LXC 2408, 8 cores, empty BuildKit cache): torch 7,174 s + triton
  1,482 s of 2 h 46 min (run 37157999145). With the torch wheel on ghcr.io and triton from PyPI,
  the same cold build skips both, about 2 h 25 min less. The first build per torch key still compiles
  torch once.

## [0.6.0] - 2026-10-03

### Added
- **MXFP6-PARO (W6A8) serving**: `QUANT=mxfp6 ./serve.sh`, `./setup.sh --mxfp6`,
  `./setup-paroquant.sh --mxfp6` — OCP MXFP6 E2M3 weights on the existing fp8-WMMA kernels
  (`launch6_p` / `launch6_at_p`), ported from ggz14's radiance-vllm-mxfp4 (PR #57 / upstream
  mirror) onto this fork's diverged `sly/mxfp4/` kernel base via a 3-way merge against the
  common ancestor — this fork's own decode-band tuning (`decode_bk64`, `dec_tune16`, A-tiled
  multi-consumer tracking) and ggz14's MXFP6 staging land in the same files without conflict.
  `paroquant/radiance_paroquant_mxfp4.py` (`ParoQuantMXFP6Config`) taken wholesale from the PR —
  this file was untouched on `main` since the merge-base. The MXFP6 checkpoint is a build
  artifact of `paroquant/build_mxfp6.py` (0.5.0), not an external dependency.
- **`RADIANCE_MXFP6_FORCE_TP1`**: upstream validated MXFP6-PARO on TP>=2 only
  (`rad_require_tp2` gate); this override allows exploratory single-card testing. Deliberately
  undocumented in the README options table — not a supported configuration, for this fork's own
  GPU-window testing only.

## [0.5.0] - 2026-10-03

### Added
- **Opt-in KV-cache offload** (`KVCACHE=off|ram|disk`, off by default): a second-tier prefix cache
  behind the GPU prefix cache for long-context / agent-style sessions, where every turn re-sends the
  whole conversation and the prefix outgrows the GPU pool. `KVCACHE=ram` adds a RAM tier in `/dev/shm`
  plus the 6 behavioural patches (mixed-hit, eagle-groups, mamba-stride, reconcile-reask, swa-align/
  touch, align-last-block); `KVCACHE=disk` adds a filesystem secondary tier plus the full 15-patch
  instrumented set and wants a host `kvcache-reap.sh` reaper. Off by default: with `KVCACHE` unset the
  serve command is byte-identical to the unmodified script. The offload patches, `kvwatch.py` and the
  `turnbench`/`tierbench` benches ship in `kv-cache/` and are applied at container start via the
  existing `/patches` mount (not baked).
- **MXFP6-PARO build tooling**: `paroquant/build_mxfp6.py` (the RTN builder with the per-row
  exponent-spread clamp) and `requant.sh FORMAT=mxfp6` (E2M3 grid) — the host-side tools to produce a
  MXFP6 W6A8 checkpoint from a base model. The serving path (MXFP6 kernel + loader integration,
  `QUANT=mxfp6`) lands with the kernel port in a follow-up; this release ships the tooling and the
  KV-offload feature only.

### Measured
- KV offload, one R9700 (gfx1201), TP=1, `KVCACHE_RAM_GIB=16`, three ~110k-token agent-style
  sessions served round-robin: a ~81k-token request drops from **38.8 s** (no cache) to **13.2 s**
  (RAM tier), tokens served from the tier in brackets. Numbers from `kv-cache/README.md`.
## [0.4.7] - 2026-10-04

### Changed
- **Faster image builds, same image.** radiance's HIP extensions (R4D, MXFP4 fp8, GDN decode,
  autoround/escha/paroquant) are compiled in their own `kernels` stage that copies only their
  own sources: a Python- or patch-only change no longer recompiles them (~2 min per build), and
  BuildKit builds them beside the patch chain. The three quant plugin kernels compile in
  parallel. The builder stage keeps a ccache in a BuildKit cache mount for triton, torchvision,
  aiter and vLLM, so a stack patch bump recompiles only what changed (torch not yet wrapped).

## [0.4.6] - 2026-10-03

### Fixed
- **Ship `radiance_lmhead_int2.py` into the image** (issue #90): the module was wired into
  the Dockerfile patch loop (`patch_lmhead_int2`) but omitted from the release-stage
  site-packages `COPY` allowlist, so `import radiance_lmhead_int2` raised
  `ModuleNotFoundError` in every image and the int2 lm_head feature silently fell through to
  int4/fp8/stock — `RADIANCE_LMHEAD_INT2` was a no-op because the module never reached disk.
  Added the missing allowlist entry; the module now lands in `${SP}/` like its int4/fp8 siblings.
- **README quickstart version** (issue #90): `docker pull` and `docker run` examples pointed at
  the stale `0.4.0` tag; updated to `0.4.6`.

## [0.4.5] - 2026-10-02

### Added
- **Self-service HSA/KFD diagnostics** (issue #73): when GPU enumeration fails while `rocm-smi`
  still sees the card, the startup precheck now prints the host-side facts that triage it
  without a GPU window — host kernel, `/dev/kfd` access, container pids limit — plus the
  recovery order (reboot first, raise the pids limit, then capture `strace`/`dmesg` evidence
  before rebooting). `docs` and `radiance_preamble` only; the default GPU path is unchanged.

## [0.4.4] - 2026-10-02

### Added
- **Greedy int2 lm_head** (`RADIANCE_LMHEAD_INT2=1`, `sly/mxfp4/radiance_lmhead_int2.py` +
  `sly/patch_lmhead_int2.py`): two-stage vocabulary head — a 2-bit coarse pass over all 151,936 rows
  and a bf16 re-rank of the top-16 — with roughly 7.5× less lm_head weight traffic per decode step
  than the int4 head (≈1.26 GiB saved at [151936, 5120]). Greedy-only: it declines under sampling
  and whenever `RADIANCE_LMHEAD_INT4` is active, so the default path is byte-identical.
  Pre-flight: `sly/check_lmhead_int2.py` (real-weight coverage gate) and 11 CPU unit tests.
- **Drafter bf16 pre-expansion** (`RADIANCE_DFLASH_BF16=1`, default off): the DFlash2 drafter's W4A16
  rows are dequantized once at the post-load hook into per-layer bf16 weights, and its `apply_weights`
  runs plain bf16 GEMMs; +3.22 GiB VRAM for 3.88× the hot-path weight budget. The default path is
  byte-identical (template parse + packer round-trip validated).
- **W4A8 prefill cell sweep** (`sly/mxfp4/bench_prefill_cells.py`): the prefill counterpart of
  `bench_decode_cells.py` — M = 96…8192, row-major vs fragment-tiled arms, `--check` validates every
  cell against an independent fp32 reference before any timing counts.
- `sly/audit_kernel_binary.sh`: a CPU-only VGPR/spill audit of the compiled kernel binaries
  (`--vgpr-max 213 --spill-max 0 --strict`), run against the image's .so as a per-kernel record.

### Measured
- CPU only so far: all 11 int2 unit tests pass and the packer round-trip is bit-exact; the greedy
  coverage gate (≥ 99.5 % in the coarse top-16 on real weights) runs in a 300 W GPU window, and the
  production numbers follow at the acceptance gate.

## [0.4.3] - 2026-09-30

### Added
- **Weight-only NVFP4 (NVFP4A16) checkpoints load.** `patch_nvfp4_mxfp4.py` routes compressed-tensors'
  `CompressedTensorsW4A4Fp4(use_a16=True)` branch to the radiance requant scheme under
  `RADIANCE_NVFP4_MXFP4=1`; stock forces Marlin there and aborted the load on ROCm
  (`bottlecapai/ThinkingCap-Qwen3.8-27B-NVFP4`).
- `radiance_nvfp4_diag.py` + `RADIANCE_NVFP4_DIAG=native|requant|fold` (`RADIANCE_NVFP4_DIAG_A8=1`):
  measurement-only NVFP4 schemes (bf16 dequant per forward, `--enforce-eager`) -- the exact checkpoint as
  reference, the requant with bf16 activations, and an emulated native NVFP4 kernel path ("NV fold").
- `sly/bench_fidelity.py` / `sly/check_fidelity.py`: deterministic prompt-logprob quality gate (top-20,
  14k tokens, dNLL ±0.012, KL, top-1 agreement) for numerics changes; `sly/check_nvfp4_diag.py` CPU check.

### Measured
- ThinkingCap NVFP4A16 (docs/TECHNICAL.md, *What the requantization costs*): the NVFP4 -> MXFP4 requant
  costs +0.093 NLL against the exact checkpoint (top-1 agreement 91 %); fp8 activations +0.006, the GDN
  a/b gates in MXFP4 vs bf16 ±0.000. An emulated NV fold (e2m1 x e4m3 block scale folded into the e4m3
  weight byte, as the kernel folds the MX exponent) with fp8 activations: +0.005 (~95 % of the loss
  back) -- the candidate for a native NVFP4 kernel path. int4 lm_head + int4 embedding: +0.006.
- Speed of the ThinkingCap serve path (300 W, compiled + DFlash2, short prompt): step 34.5 ms, i.e. the
  Quark step gap; `RADIANCE_NVFP4_BF16_LAYERS=` (bf16 a/b gates) is +0.6 ms/step slower for no measurable
  accuracy, so the `in_proj_ba` default stays (its comment no longer cites the rejected GDN merge).
## [0.4.2] - 2026-09-30

### Changed
- Pin the PyTorch stack to the pre-ROCm-10.1 "sanctioned trio": **torch 2.11.0** + triton 3.6.0
  + torchvision 0.24.1, down from torch 2.14.0 / triton 3.8.0 / torchvision 0.29.0. Per
  [ROCm/ROCm#6406](https://github.com/ROCm/ROCm/issues/6406), torch >= 2.12 causes abnormally
  high CPU usage after the first GPU operation; downgrading to torch 2.11 resolves it (the
  bug is expected to be fixed in the ROCm 10.1 release, after which the stack can be bumped
  again). `torchaudio` is not part of this image's stack, so no pin is added for it.

## [0.4.1] - 2026-09-27

### Added
- Split-K for the W4A16 Triton GEMM (`sly/patch_w4a16_tiles.py`, knob `RADIANCE_W4A16_SPLITK`, default on):
  the stock kernel runs the whole K loop in one workgroup, so the N = 5120 projections at decode M get
  160–320 workgroups for 64 CUs and stay latency-bound (INT4 target `down_proj`: 139 µs against 82 µs
  for the MXFP4 split-K kernel on the same shape). Per-shape entries in `_GFX12X_SPLITK`; a shape
  without an entry runs exactly as in 0.4.0. Affects compressed-tensors INT4 targets and the DFlash2
  W4A16 drafter. The same kernel carries two cheaper dequant schemes (scale applied to the fp32 tile
  result; bf16 magic-number nibble conversion with the zero point folded into the tile result) and an
  interleave-free unpack, selectable per table entry. Split-K partials stay <= 1 MiB (the CUDA-graph
  memory estimate charges them to the KV pool); `RADIANCE_W4A16_SPLITK_TABLE=<json>` loads a swept
  table without a rebuild.
- Serial split-K reduce: the program that finishes a tile last sums the partials in split order
  (per-tile counter, self-resetting) -- deterministic, and one launch less per split call (134 per
  step on the INT4 target at one request).
- Tiled W4A16 weight layout (`RADIANCE_W4A16_TILED`, default on): 16-row x 128-K blocks of 1 KB, so
  every row group a tile reads is one contiguous burst (the MXFP4 kernel's `WPERM` idea). The HIP
  skinny path for M <= 5 reads the row layout and is skipped for tiled weights.
- Fusions for W4A16 layers (`sly/patch_w4a16_fuse.py`): MLP gate_up + silu(gate) * up in one GEMM
  (`RADIANCE_W4A16_SILU`); GDN in_proj_ba re-quantized to int4 rows of in_proj_qkvz, one GEMM with two
  contiguous outputs (`RADIANCE_GDN_BA_W4`, INT4 target; frees the bf16 ba weights); the DFlash
  context-KV projection on the drafter's own int4 rows instead of a 105 MB bf16 copy read every step
  (`RADIANCE_DFLASH_KV_W4`, exact, frees ~78 MB for the KV cache); the DFlash2 grouped-conv
  kernel_projection (bf16, 10 calls per step) re-quantized to int4 (`RADIANCE_DFLASH_CONV_W4`; changes
  proposals only, the target verifies every token).
- The int4 lm_head in the tiled layout too (`RADIANCE_LMHEAD_INT4_TILED`, default on with
  `RADIANCE_W4A16_TILED`); it is the largest W4A16 GEMM of a step (2 x 656 MB).
- `sly/check_w4a16_fuse.py`: the post-load transforms end to end on stand-in layers against the unfused
  computation (fused silu, merged split, context-KV, conv projection, plain calls into transformed layers).
- `sly/check_w4a16_splitk.py` (numerics against an fp32 reference and bit-identity of the new paths,
  CPU via the Triton interpreter or GPU) and `bench_w4a16_tiles.py --splitk`.

### Measured
- One R9700, 300 W, production arguments, one GPU window (2026-09-28), step gap from streamed greedy
  requests (median chunk interval, deterministic): **RedHatAI/Qwen3.8-27B-INT4 42.70 → 37.43 ms
  (−12.4 %)**, 36.69 ms (−14.1 %) together with `RADIANCE_SKINNY_GEMM=all`; the control arm repeated
  at 42.76 ms. **Quark MXFP4 (production) 34.47 → 34.15 ms (−0.9 %, drafter GEMMs).** At unchanged
  acceptance (4.29 / 4.21 tokens per step) INT4 decode is ~125 instead of 107.8 tok/s; the gap to
  MXFP4 shrinks from −19 % to −7 % step time. At 8 concurrent requests INT4 stays far behind
  (297 vs 426 tok/s: M = 40–64, where the W4A16 kernels reach only ~250 GB/s).
- GSM8K 200 (cot zero-shot, greedy): INT4 0.825 (0.820 before), MXFP4 0.850 (baseline 0.835–0.845).
- Window E (2026-09-29, 300 W, tiled weights, serial split-K, all fusions): kernel sweep at M = 8 --
  down_proj 150.8 -> 87.7 us, out/o 70 -> 40, GDN qkvz 110.6 -> 79.2, attention qkv 98 -> 72, gate_up
  206 -> 176, drafter context-KV 194 (bf16) -> 54, drafter qkv / o / fc 47 / 48 / 207 -> 37 / 32 / 126; the
  tiled layout alone is worth 1.1-1.6x at M <= 16. Quark MXFP4 (production), all new knobs off -> on:
  step gap **34.52 -> 33.72 ms (-2.3 %)**, KV pool **384,316** (the split-K loss of 405 tokens is
  offset now that the drafter's context-KV no longer needs a bf16 copy). The INT4 target arms of that
  window were not run (stopped early).
- Window D (2026-09-29, split-K table of window B): INT4 step gap 42.68 -> 36.53 ms, BetterBench decode
  (128 runs) **INT4 127.5 tok/s against MXFP4 128.1** in the same window; GSM8K INT4 0.83.
- Window F2 (2026-09-30, image 0.4.1-rc5 with the window-E table, second starts): **INT4 all knobs off ->
  on (with `RADIANCE_SKINNY_GEMM=all`) 42.73 -> 34.61 ms (-19.0 %)**, within 3 % of MXFP4 (33.61 ms);
  KV pool 370,561 -> 375,820; GSM8K 200 0.835. Tokens per step 4.52 -> 4.24 on the four fixed prompts is
  a different greedy text, not the drafter (MXFP4 moves as much between windows, 4.41 / 4.70).
  **MXFP4 (production) all knobs on: 33.61 ms, BetterBench decode 131.0 tok/s** (128 runs; 0.4.0 in
  production: 130.4), KV pool 384,316, concurrency 1 / 8: 121.5 / 416.1 tok/s. The tiled int4 lm_head
  alone: 33.74 -> 33.61 ms (-0.4 %, bit-identical output).
- Not adopted: merging GDN in_proj_ba into in_proj_qkvz (96 extra rows add a 129th tile -- 93.9 us
  merged vs 79.2 + 3.6 separate), so `RADIANCE_GDN_BA_W4` defaults to 0; a decode-attention retune
  at long context (the shipped rule is within 1 % of the best cell, ~470 GB/s at 32k); W4A8 int8.
- Kernel level (M = 8, DRAM-cold, `bench_w4a16_tiles.py --splitk`): down_proj 150 → 95 µs,
  out/o 61 → 48, gate_up 200 → 178, GDN qkvz 106 → 82, attention qkv 89 → 76, drafter qkv 53 → 39,
  drafter fc 197 → 131.

## [0.4.0] - 2026-09-25

### Changed
- **vLLM 0.29.0 → 0.30.0**, aiter 0.1.21.post2 → 0.1.22.post1, torchvision 0.24.1 → 0.29.0, ubuntu:24.04
  digest, all Python pins re-resolved for vLLM 0.30 (`constraints.txt`: 209 pins, 34 changed, new
  `mooncake-transfer-engine-rocm` and `msgpack`; `setuptools` held at 79.0.1 because vLLM requires `<80`).
- Four patch anchors moved in vLLM 0.30 and were re-anchored for both versions (`apply_any`):
  `sly/patch_quark_mxfp4` (multi-line `_resolve_backend_kernels`), `sly/patch_lmhead_fp8` / `_int4`
  (`get_quant_method` now opens with `get_quant_method_target`), `patch_autoround` / `patch_escha`
  (`__all__` gained `resolve_quant_method`). `patch_unpad`, `patch_qwen3_toolparse` and
  `sly/patch_mamba_align_retire` are no-ops now: vLLM ships the same fixes.
- CI: ruff 0.16.8, renovate action v46.3.3, `create-github-app-token` v3.
- Renovate: no hourly or concurrent PR cap any more (updates were piling up rate-limited).
- Docs: README cut down to stack, reference numbers, quickstart, changes, options; details moved to
  `docs/`; this changelog; GitHub releases carry the changelog section.

### Measured
- Performance-neutral against 0.3.6 (prefill ±0.3 %, step gap unchanged, KV pool 384,316), GSM8K 0.855.
  Reference run: 133.2 tok/s decode, 3,166 tok/s prefill at 1.5k, 410 tok/s at conc 8 (300 W);
  124.5 / 2,527 / 362 at 210 W ([details](docs/BENCHMARKS.md#040)).
- New recommendation for shorter contexts: `--max-model-len 131072 --max-num-batched-tokens 4096`,
  +3.5 … +4.8 % prefill on 8k–64k prompts.

## [0.3.6] - 2026-09-24

### Added
- **NVFP4 checkpoints** via load-time requantization to MXFP4 (`RADIANCE_NVFP4_MXFP4=1`, ggz14's
  `radiance_nvfp4`), onto the same W4A8 kernel: `unsloth/Qwen3.8-27B-NVFP4` serves at the Quark
  decode speed, KV 374,202 tokens, GSM8K 0.825. Fixed a meta-tensor crash at load on the way.
- **ParoQuant** (`RADIANCE_PAROQUANT=1`), **AutoRound** (`RADIANCE_AUTOROUND=1`) and **escha**
  (`RADIANCE_ESCHA=1`) quantization configs and HIP kernels (ggz14), all opt-in. ParoQuant works on
  one card (GSM8K 0.84) but is not tuned for it (decode 67.7 tok/s).

## [0.3.5] - 2026-09-24

### Added
- **libr4d extras** (ggz14's rx10 patch, rebased onto our pin): GDN decode/prefill kernels for the
  bf16 SSM cache now bind instead of the FLA fallback. **Prefill +4.9 … +6.0 %**, step gap −0.7 ms,
  decode +1 %, KV pool unchanged, GSM8K 0.845.
- Multi-GPU paths for other users (untested on the maintainer's single card): TP=3 via zero-weight
  dummy heads (`RADIANCE_TP_PAD=3`, needs `RADIANCE_MXFP4_WPERM=0`), TP=2 all-reduce knobs
  (`RADIANCE_AR_MAX_KB`, …); TP=4/8 use libr4d's N-rank kernels.

## [0.3.4] - 2026-09-24

### Added
- froggeric's fixed Qwen chat template v22.5 at `/opt/qwen-fixed.jinja` (`--chat-template`).

## [0.3.3] - 2026-09-23

### Added
- HIP port of vLLM's fused GDN MTP decode kernel (`RADIANCE_GDN_FUSED_DECODE=1`, default off).

## [0.3.2] - 2026-09-24

### Changed
- Image halved (9.4 → 4.8 GB: ROCm prune to gfx1201, venv split into a stable and a volatile layer,
  so a release pull is ~35 MB); every PyPI dependency pinned in `constraints.txt`.

## [0.3.1] - 2026-09-23

### Changed
- `RADIANCE_MXFP4_WPERM=1` (fragment-order weights) permutes into the weight's own storage: step gap
  38.5 → 37.2 ms, weighted decode +3.7 %, KV pool back to 384,316.

## [0.3.0] - 2026-09-23

### Added
- Fragment-tiled activations from the fused norm/quant producers feed the A-tiled prefill GEMM
  (`RADIANCE_MXFP4_A_TILED_MIN_M=513`): **prefill +11 … +13 %**, bit-identical.

## [0.2.9] - 2026-09-21

### Added
- Prompt lookup on top of the DFlash draft (`RADIANCE_LOOKUP_DRAFT`, default on): text that repeats
  something more than 2048 tokens back (edits, quotes) decodes **+57 … +116 %** faster, lossless.

## [0.2.8] - 2026-09-20

### Added
- Split-KV launch for the DFlash2 drafter's sliding-window attention: 1.8–3.5× per call, step
  −0.2 … −1.6 ms.

## [0.2.7] - 2026-09-20

### Fixed
- The fp8 verify-batch decode attention tune never applied since aiter 0.1.21; ported to the new config
  tables. **Long-context decode +56 % at 33k, +122 % at 65k, +147 % at 99k tokens.**

## [0.2.6] - 2026-09-19

### Changed
- Ledger: unused upstream patches documented with reasons.

## [0.2.5] - 2026-09-18

### Fixed
- Load-time `max_split_size_mb` allocator scope on ROCm: KV pool +10k tokens (MXFP4), +73k (INT4).

## [0.2.4] - 2026-09-17

### Added
- int4 lm_head for compressed-tensors targets, INT4 target tile table.

## [0.2.3] - 2026-09-17

### Fixed
- Backport of vllm#55450: Mamba align-mode state retirement across null gaps (a 258k prompt exhausted
  the KV pool and preempted itself).

## [0.2.2] - 2026-09-17

### Added
- KV group size override and int4/int8 `embed_tokens`: +1.2–1.7 GiB for the KV cache.

## [0.2.1] - 2026-09-16

### Changed
- Measured decode cell table for M in (8, 64] (2–8 concurrent sequences).

## [0.2.0] - 2026-09-16

### Changed
- Merged the full upstream/ggz14 history (243 commits); the active image stayed the same.

## [0.1.6] - 2026-09-16

### Added
- Fused add+RMSNorm / SiLU·mul / GDN gated norm + fp8 quant in front of the W4A8 GEMMs: conc 1 +3 %,
  conc 8 +5.6 %.

## [0.1.5] - 2026-09-15

### Added
- int4 lm_head (W4A16, group 128): step 42.0 → 39.7 ms at conc 1, +8k KV tokens.

## [0.1.4] - 2026-09-15

### Added
- gfx1201 tile table for the DFlash2 W4A16 drafter GEMMs: step 43.4 → 42.0 ms.

## [0.1.3] - 2026-09-15

### Added
- fp8 lm_head: step 48 → 44.5 ms, +1.27 GiB KV.

## [0.1.2] - 2026-09-15

### Added
- DFlash2 with a W4A16 drafter; `DEC_MAX_N` 36864 puts `gate_up` on the decode kernel: step 67 → 48 ms.

## [0.1.1] - 2026-09-14

### Added
- gfx1201 `gemm_afp4wfp4` config for AITER (the gfx950 default crashed on RDNA4's 64 KiB LDS).

## [0.1.0] - 2026-09-13

### Added
- Fork of StillDeadcode/vllm-radiance with ggz14's MXFP4 work, ported to vLLM 0.29.0.

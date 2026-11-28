# Inkling-2-Mini against a reference engine on the same card: cold prefill, concurrency, 8k decode (2026-11-28)

R9700, 210 W (`power1_cap` checked before every arm), vllm-sly-radiance 1.15.2 production flags (307200 context, 0.92,
fp8 KV, prefix caching on, DFlash2 k = 7, `GPU_MAX_HW_QUEUES=1`). "ref" = an independent C++/HIP engine (2.3.0, same
model family and card, measured only). Arms: `rad` = ref; `C`, `C2`, `Cg1`, `Cg2` = control 1.15.2; `H1` = chunk 4096 by
env; `H13` = chunk 4096 + batch-keyed verify width; `K` = candidate image (entrypoint default, no env). Driver and
helpers: `w1.sh` (window 1: rad, C, H1, H3, PROF), `w2.sh` (C, H1, H8, H13, C2), `w3.sh` (Cg1, K, Cg2, PROFD), `lib.sh`.
`out/<arm>/` holds the result JSON, `*.txt` logs, `hooks.txt` (KV / chunk proof lines) and `env-proof.txt`.

## Method fixes against the earlier comparison

- Cold prefill: every request starts with a random 32-word nonce, so the first KV block never matches (`vllm:prefix_cache_hits`
  delta 0 in every vLLM arm); the depth texts are disjoint slices of one source (no 8k inside 64k inside 150k); warm-up
  request with its own nonce, then 3 counted runs (window 1 used 2 and was too noisy at 2k-8k: a first request after a
  start compiles Triton kernels). Same prompt file for both engines (`prompts.json`, sha256 in `prompts.json.sha256`).
- Concurrency: 400 forced tokens per stream, a different prompt per stream and repetition, an uncounted warm-up
  repetition per level (a cold Triton cache cost 3.5 s of wall at c2 in window 1), median of 3. **Same repetition =
  same prompt = same token stream for a given server state, so repetitions differ in content, not only in noise; and
  the same image moves up to 10 % between two server starts.** Conclusions below use that noise band.
- Single-prompt `ctxbench` decode numbers are deterministic but depend on one trajectory (acceptance length 2.7-3.4
  across arms for one prompt); `ctxm.py` runs three different prompts per depth.

## Results


**cold prefill TTFT s (pp tok/s)**

| | 2000 | 8000 | 32000 | 64000 | 150000 |
|---|---|---|---|---|---|
| rad | 0.41 (5159) | 1.45 (5596) | 6.57 (4882) | 15.43 (4156) | 50.18 (2988) |
| C | 0.60 (3507) | 2.14 (3792) | 9.60 (3342) | 22.61 (2835) | 70.79 (2118) |
| H1 | 0.53 (3964) | 1.92 (4224) | 8.71 (3682) | 20.38 (3145) | 64.85 (2312) |
| C2 | - | 2.15 (3774) | - | 22.53 (2846) | - |
| Cg1 | - | 2.29 (3549) | - | 23.21 (2762) | 71.52 (2096) |
| K | - | 2.04 (3973) | - | 20.83 (3078) | 65.37 (2294) |

**concurrency agg tok/s (median of reps) / median stream tok/s**

| | c1 | c2 | c4 | c8 |
|---|---|---|---|---|
| rad | 153 / 157 | 195 / 106 | 301 / 83 | 442 / 58 |
| C | 181 / 189 | 219 / 131 | 276 / 81 | 356 / 51 |
| H1 | 181 / 188 | 219 / 121 | 279 / 76 | 354 / 50 |
| C2 | 199 / 208 | 240 / 131 | 289 / 77 | 364 / 51 |
| H13 | 231 / 244 | 234 / 128 | 288 / 81 | 399 / 54 |

**ctx decode tok/s (steps/s, AL)**

| | 8k | 64k | 150k |
|---|---|---|---|
| C | 128.6 (44.7, 2.91) | 123.7 (40.5, 3.05) | 108.2 (35.1, 3.09) |
| H1 | 138.5 (44.9, 3.08) | 134.7 (40.1, 3.36) | 94.4 (34.7, 2.72) |

**MIA decode tok/s**

| | prose | code |
|---|---|---|
| C | 193.39 | 249.48 |
| H1 | 193.41 | 249.66 |
| C2 | 189.74 | 230.85 |
| H13 | 185.4 | 257.89 |
| Cg1 | 175.2 | 259.26 |
| K | 174.91 | 258.97 |
| Cg2 | 179.77 | 252.67 |

**multi-prompt decode tok/s (steps/s, mean AL), 3 prompts per depth**

| | 64k | 150k |
|---|---|---|
| Cg1 | 111.2 (40.5, 2.837) | 97.4 (35.5, 2.747) |
| K | 109.1 (40.5, 2.827) | 95.8 (35.7, 2.595) |
| Cg2 | 117.3 (40.4, 2.981) | 98.0 (35.6, 2.78) |

**quality gates (greedy)**

| | GSM8K-660 flexible | lc64 exact | lc150 exact |
|---|---|---|---|
| rad | - | - | - |
| C | - | - | - |
| H1 | - | - | - |
| C2 | - | - | - |
| H13 | - | - | - |
| Cg1 | 0.8939 ± 0.012 | 100/100 | 99/100 |
| K | 0.8939 ± 0.012 | 100/100 | 99/100 |
| Cg2 | 0.8864 ± 0.0124 | - | - |


## Verdicts per row (candidate = chunk 4096 vs 1.15.2 vs the reference engine)

| Row | Candidate vs 1.15.2 | Candidate vs reference |
|---|---|---|
| cold prefill 2k / 8k / 32k / 64k / 150k | -12 / -10 / -9 / -10 / -9 % | still 1.3-1.4x behind at every depth (0.53 vs 0.41, 1.92 vs 1.45, 8.71 vs 6.57, 20.4 vs 15.4, 64.9 vs 50.2 s) |
| c1 | unchanged (181 vs 181) | ahead (+18 %) |
| c2 | unchanged | ahead (+12 %) |
| c4 | unchanged (279 vs 276) | 7 % behind (301) |
| c8 | unchanged (354 vs 356) | 20 % behind (442) |
| ctx 8k decode | 138.5 vs 128.6 (one prompt, AL 3.08 vs 2.91, steps/s equal) | reference 134.7 (one prompt, earlier window): not separable, the trajectory spread of one prompt is +-8 % |
| ctx 64k / 150k decode | -1.9 / -1.6 % (3 prompts, steps/s equal) | ahead (reference 107.5 / 71.5, earlier window) |
| MIA prose / code | 174.9 / 259.0 vs 175.2 / 259.3 | ahead (reference 166.1 / 185.6, earlier window) |
| quality | GSM8K-660 identical item for item (0 flips of 660), lc64 100/100, lc150 99/100 | - |

Target "candidate >= reference in prefill (all depths), c2, c4, 8k decode" is met for c2 only; **prefill, c4 and (not in the
target) c8 are not reached.** Cut: delivered +9-12 % prefill; the rest is kernel work with a hard ceiling.

## Cold 64k prefill profile (control, chunk 2048)

tokens 64112, 2 warm windows, median wall 22403 ms (2862 tok/s)

| category | ms | % of wall |
|---|---|---|
| MoE GEMM | 8370 | 37.4 |
| expert glue (route/scatter/quant/combine/swiglu) | 1060 | 4.7 |
| attention | 8432 | 37.6 |
| dense GEMM | 1840 | 8.2 |
| sconv | 194 | 0.9 |
| norm/residual | 1107 | 4.9 |
| sampling/draft | 0 | 0.0 |
| other | 524 | 2.3 |
| gap (wall - kernel busy) | 877 | 3.9 |

MoE GEMM achieved (analytic FLOPs / MoE GEMM kernel time): 46.9 TF/s = 46.4 % of 101 TF/s bf16 peak

Decode phases (control, rocprofv3, per generated token; profiling inflates every number, the shares are what counts):

| c | tokens | kernels | busy ms/tok | span ms/tok | idle % | top kernels (ms per phase) |
|---|---|---|---|---|---|---|
| 1 | 300 | 57680 | 3.79 | 5.69 | 33.3 | void moe_gemv<true>(unsigned char cons 742; void gemv_mx4_kernel<1, 4, 4>(unsigned 65; void gemv_mx4_kernel<2, 8, 8>(unsigned 40; _fused_route_kernel 34; void gemv_mx4_kernel<2, 4, 4>(unsigned 28 |
| 2 | 600 | 140781 | 4.05 | 5.51 | 26.4 | void moe_gemv<true>(unsigned char cons 1665; void gemv_mx4_kernel<1, 4, 4>(unsigned 113; void gemv_mx4_kernel<2, 8, 8>(unsigned 73; _fused_route_kernel 58; void gemv_mx4_kernel<2, 4, 4>(unsigned 52 |
| 4 | 1200 | 180629 | 3.51 | 4.26 | 17.6 | void moe_gemv<true>(unsigned char cons 2770; dequant_mx4_kernel(unsigned char const 264; Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SC 173; void gemv_mx4_kernel<2, 8, 8>(unsigned 137; Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SC 103 |
| 8 | 2400 | 186177 | 2.77 | 3.19 | 13.2 | void moe_gemv<true>(unsigned char cons 4652; dequant_mx4_kernel(unsigned char const 323; void gemv_mx4_kernel<2, 8, 8>(unsigned 275; Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SC 221; Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SC 132 |
| 4 | 1200 | 168154 | 3.33 | 4.04 | 17.5 | void moe_gemv<true>(unsigned char cons 2606; dequant_mx4_kernel(unsigned char const 275; Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SC 181; void gemv_mx4_kernel<2, 8, 8>(unsigned 133; Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAB_SC 108 |
| 2 | 600 | 157920 | 4.51 | 5.83 | 22.7 | void moe_gemv<true>(unsigned char cons 1850; void gemv_mx4_kernel<1, 4, 4>(unsigned 126; void gemv_mx4_kernel<2, 8, 8>(unsigned 80; _fused_route_kernel 65; void gemv_mx4_kernel<2, 4, 4>(unsigned 57 |
| 1 | 300 | 80710 | 4.57 | 5.91 | 22.6 | void moe_gemv<true>(unsigned char cons 815; void gemv_mx4_kernel<1, 4, 4>(unsigned 92; void gemv_mx4_kernel<2, 8, 8>(unsigned 56; _fused_route_kernel 48; void gemv_mx4_kernel<2, 4, 4>(unsigned 40 |


## Ceiling and what is open

- Expert GEMM 37 % of a cold 64k prefill at 46.9 TF/s (4096 chunk: ~61 TF/s microbench, i.e. this change). bf16 peak 101.
  A lossless fp8-WMMA path needs one scale-and-add per 16-k group on the VALU (about 16 VALU ops per WMMA; estimate), so
  it is capped near today's rate; the reference engine's per-row int4 / per-token int8 format has no such cost but is a
  different, lossy quantization of our checkpoint.
- Attention 38 % (8.4 s of 22.4 s) at ~25 TF/s; a 2x kernel is -19 % at 64k, ~-5 % at 8k.
- Chunk 8192 does not start at 307200 / 0.92 (11.56 GiB needed, 11.53 available) and has no tile-256 table entry.
- c8: `moe_gemv` is 61 % of the span at 64 verify rows and near the DRAM limit; the gap is expert bytes (NVFP4 + 16-value
  scales = 4.5 bit, the reference's per-row int4 = 4.0 bit) and steps, not launch overhead (idle 13 %).
- Not measured: 300 W; contexts above 307200 for the chunk default; prefix-cache retention under real traffic with 6 % less
  KV memory; the reference engine's decode rows were not repeated (one start, earlier window, same card and power).

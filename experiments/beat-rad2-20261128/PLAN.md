# Plan: Inkling-2-Mini, cold prefill + concurrency + 8k decode against the reference engine (2026-11-28)

Goal: on the same R9700 at 210 W, every comparison row at least equal to the reference engine
(own C++/HIP engine, 2.3.0, same card). One arm = one question. No noise repeats, no nice-to-have arms.

Why a re-measurement: the earlier "cold TTFT" rows used nested prompt prefixes (8k inside 64k inside 150k) and hit
the prefix cache, and the concurrency probe ran 2-5 s per level. `pfx.py` puts a random 32-word nonce first (no KV
block can match) and uses disjoint text slices; `conc2.py` runs 400 forced tokens per stream, a different prompt per
stream and repetition, 3 repetitions, median.

## Levers (hypotheses, checked before any kernel work)

| id | lever | question | cost |
|---|---|---|---|
| H1 | prefill chunk 4096 at the production context (307200 / 0.92) | Does it start, what does it do to the KV pool, how much cold prefill does it buy, does decode stay? | config only (`RADIANCE_INKLING2_CHUNK`) |
| H3 | batch-keyed verify width (`num_speculative_tokens_per_batch_size`, upstream-native) | Does a smaller k at c2/c4/c8 raise the aggregate without costing c1? The dynamic-draft controller (`radiance_draft.py`) is MTP-only by mechanism (a block drafter fixes its depth at graph capture), so it is not the way. | config only |
| H2 | prefill kernels | Only if a category is >= 25 % of a cold 64k prefill AND the ceiling allows >= 15 % end to end. Needs the rocprofv3 table first. | kernel work, last |
| H4 | 8k decode | Only if the clean re-measurement still shows a gap after H1-H3. | - |

## Window 1: baseline + attribution (one detached driver, `w1.sh`, estimate 60-70 min)

| arm | question | measures | est. |
|---|---|---|---|
| rad | What is the reference engine's cold prefill 2k..150k and c1..c8 on clean prompts? (run once, never again) | pfx, conc2 | 12 min |
| C | Same numbers for the control (1.15.2, production flags)? Prefix cache hits during pfx must be 0. | pfx, conc2, ctxbench | 17 min |
| H1 | Does chunk 4096 start at 307200 / 0.92, what is the KV pool, what do cold prefill and c1..c8 do, does 64k/150k decode hold? (fresh compile cache, double boot) | pfx, conc2, ctxbench | 25 min |
| H3 | Does a batch-keyed k (1:7, 2:6, 3-4:4, 5-8:3) lift c2/c4/c8 without hurting c1? | conc2 | 9 min |
| PROF | Where does a cold 64k prefill spend its time (category table, ceiling)? | rocprofv3 kernel trace | 12 min |

Rules: 210 W only (checked per arm), same-owner refresh of the window before each arm, own compile cache per
chunk/config (never mixed; the control cache is a copy of the production cache), prod restored by the EXIT trap on every
path, deadline 02:30 UTC.

## Window 2: candidate (after the fixes): C, candidate, C2 interleaved; pfx 8k/64k/150k, conc2 c2/c4/c8, ctxbench, mia_decode.
## Quality gate on the published/candidate bits: GSM8K-660 greedy paired (baseline twice), lc64/lc150 needle (n=100).

Raw data: `/root/beat-rad2-20261128/` on the vllm host and `experiments/beat-rad2-20261128/` in this branch.

## Outcome (2026-11-28, windows 1-3 done, 19:02-22:16 UTC)

Delivered: chunk 4096 default up to `--max-model-len` 307200 (cold prefill -9..-12 %, gates identical, KV memory -6 %).
Closed without shipping: H3 (noise-bound, MoE kernel at the DRAM limit at c8), H8 (does not start; needs a tile-256 table),
H2 (ceiling measured, no kernel written), H4 (not separable from single-prompt trajectory spread). See `REPORT.md`.
The committed `lib.sh` has the reference engine's host-specific names replaced by `REF_HOST` / `REFC` / `REF_START`
(the window ran with the host's own values); nothing else differs from what ran.

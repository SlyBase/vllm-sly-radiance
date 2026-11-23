"""Calibration run for the GPTQ-calibrated MXFP4 dense path of Inkling-2-Mini (runs INSIDE the vLLM image, one GPU).

Loads the model in-process (bf16 dense path, knobs off, RADIANCE_INKLING2_HESSIAN=1), feeds a code-heavy / agentic
prompt mix through prefill with prompt logprobs (so the lm_head sees every position), then GPTQ-quantizes every
dense weight the model hands to linear() from the Hessians it collected and writes
<out>/<clip>/dense.safetensors (+ report.json). `codes/` is the clip variant with the lower calibration-metric
error. Nothing from the calibration data is written out except the Hessians (<out>/hessians.safetensors).

  python calibrate.py --model /model --data /data --out /out [--tokens 1200000] [--max-len 2048]

--data holds the prompt files (prompts.jsonl, agent.jsonl) and heldout-eval.jsonl, whose ids / sessions are
excluded from the calibration set. The data never goes into the repo.
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

# calibration mix by token share: code-heavy agentic traffic (the Daidalos / Hermes workload), a little of the rest
WEIGHTS = {"code": 0.28, "file_edit": 0.18, "agent": 0.20, "tool_json": 0.10, "json": 0.05, "reasoning": 0.05,
           "chat": 0.05, "german": 0.05, "prose": 0.02, "summarize": 0.02}
MIN_WINDOW = 32  # a truncated last window shorter than this is dropped


def canonical(messages):
    """Copy of `messages` with JSON-string tool-call arguments parsed (the model's chat template refuses strings;
    vLLM's server parses them before templating, the offline tokenizer path has to do it itself)."""
    out = copy.deepcopy(messages)
    for m in out:
        for call in m.get("tool_calls") or []:
            fn = call.get("function", {})
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except ValueError:
                    pass
    return out


def build_calibration(rows, weights, encode, budget, max_len, seed, exclude_ids=(), exclude_sessions=(),
                      with_row=False):
    """Token windows (<= max_len ids each) drawn per category until its share of `budget` tokens is reached.
    Rows are visited in a seeded random order; a row gives its head window and, if it is longer than two
    windows, one more window at a random offset (agent traces: not only the tool preamble). Rows whose id or
    session is excluded (the held-out eval set) are never used. With_row: yields (row, ids) pairs."""
    unknown = set(weights) - {r["cat"] for r in rows}
    if unknown:
        raise ValueError(f"no rows for calibration categories {sorted(unknown)}")
    total = sum(weights.values())
    out = []
    for cat in sorted(weights):
        rng = random.Random(f"{seed}/{cat}")
        pool = [r for r in rows if r["cat"] == cat and r["id"] not in exclude_ids
                and r.get("session") not in exclude_sessions]
        rng.shuffle(pool)
        left = int(budget * weights[cat] / total)
        for row in pool:
            if left < MIN_WINDOW:
                break
            try:
                ids = encode(row["messages"])
            except Exception as e:  # noqa: BLE001  one row the template rejects must not lose the run
                sys.stderr.write(f"calibrate: skipped {row['id']}: {e!r}\n")
                continue
            wins = [ids[:max_len]]
            if len(ids) > 2 * max_len:
                start = rng.randrange(max_len, len(ids) - max_len + 1)
                wins.append(ids[start:start + max_len])
            for w in wins:
                w = w[:left]
                if len(w) >= MIN_WINDOW:
                    out.append((row, w))
                    left -= len(w)
    return out if with_row else [w for _, w in out]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=1_200_000)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--util", type=float, default=0.70)
    ap.add_argument("--clips", default="rtn,mse")
    ap.add_argument("--max-minutes", type=float, default=20, help="stop feeding windows after this long")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    os.environ["RADIANCE_INKLING2_HESSIAN"] = "1"
    os.environ.pop("RADIANCE_INKLING2_MXFP4_DENSE", None)
    os.environ.pop("RADIANCE_INKLING2_MXFP4_DENSE_CODES", None)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # the engine in THIS process: its weights are ours
    os.environ.setdefault("GPU_MAX_HW_QUEUES", "1")

    import radiance_inkling2_mxfp4dense as dense
    import gptq_mx4

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    held = read_jsonl(Path(a.data) / "heldout-eval.jsonl")
    data = read_jsonl(Path(a.data) / "prompts.jsonl") + read_jsonl(Path(a.data) / "agent.jsonl")
    llm = LLM(a.model, enforce_eager=True, max_model_len=a.max_len + 64, gpu_memory_utilization=a.util,
              limit_mm_per_prompt={"image": 0}, enable_prefix_caching=False, max_num_batched_tokens=2048,
              max_num_seqs=8, served_model_name="inkling")
    tok = AutoTokenizer.from_pretrained(a.model)  # the HF tokenizer + chat template, checked against the real prompts on CPU

    def encode(messages):  # the model's own chat template, as text -> ids (apply_chat_template's return type varies)
        return tok.encode(tok.apply_chat_template(canonical(messages), tokenize=False, add_generation_prompt=False),
                          add_special_tokens=False)

    wins = build_calibration(data, WEIGHTS, encode, a.tokens, a.max_len, a.seed,
                             exclude_ids={r["id"] for r in held},
                             exclude_sessions={r["session"] for r in held if "session" in r})
    print(f"calibration: {len(wins)} windows, {sum(map(len, wins))} tokens", flush=True)
    # prompt_logprobs makes the engine compute logits at every position: the lm_head sees all of them
    t0, done = time.time(), 0
    for i in range(0, len(wins), 32):  # a window of the GPU is bounded: the Hessians are valid at any point
        if time.time() - t0 > a.max_minutes * 60:
            print(f"deadline: {done} of {sum(map(len, wins))} tokens fed", flush=True)
            break
        batch = wins[i:i + 32]
        llm.generate([TokensPrompt(prompt_token_ids=w) for w in batch],
                     SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0), use_tqdm=False)
        done += sum(map(len, batch))
        print(f"fed {done} tokens, {done / (time.time() - t0):.0f} tok/s", flush=True)
    hessians, model = dense.hessians(), dense.target_model()
    dense.save_hessians(out / "hessians.safetensors")

    reports = {}
    for clip in a.clips.split(","):
        reports[clip] = gptq_mx4.quantize_model(model, hessians, out / clip, clip=clip)
    total = {c: sum(r["relH_gptq"] for r in rep.values()) for c, rep in reports.items()}
    best = min(total, key=total.get)
    (out / "report.json").write_text(json.dumps({"total_relH": total, "best": best, "per_weight": reports}, indent=1))
    (out / "codes").unlink(missing_ok=True)
    (out / "codes").symlink_to(best)  # relative: the dir is mounted elsewhere in the serve container
    print(f"done: sum relH by clip {total}, codes -> {best}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

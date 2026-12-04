"""Run an open-weight model on every pilot job, on a GPU (Colab/Kaggle T4 or similar).

Usage (from the repo root, on a GPU machine):
    pip install -U transformers accelerate bitsandbytes
    python scripts/run_open_weight.py --model <hf-id> --4bit --only P1   # test on one problem first
    python scripts/run_open_weight.py --model <hf-id> --4bit             # full run, resumes if stopped

Faster options:
    --per-prompt   generate the 3 samples of a prompt in one call (num_return_sequences). Decoding is
                   memory-bound, so 3 replies cost little more than 1. The seed is then fixed per prompt,
                   not per sample (recorded as seed_scope in every record).
    --shard K/N    run only every N-th prompt (a prompt = problem x wording x regime, with all its samples),
                   taken in a fixed pseudo-random order so each shard gets a mix. With two GPUs, start
                   CUDA_VISIBLE_DEVICES=0 ... --shard 1/2  and  CUDA_VISIBLE_DEVICES=1 ... --shard 2/2.
                   Both write to the same file; each record is appended in one write.

KG experiment (KG_EXPERIMENT.md): --condition placebo|kg_concepts|kg_scene|all adds knowledge-graph
text to the prompt (built by kg.py, the same text the API runners use). Job ids get the condition as a
prefix, so every condition shares the model's one output file. A job whose prompt has changed since it
ran (P3 plain, reworded 4 Dec) counts as not done and is run again; the report keeps the latest record.

Prompts, job ids, temperature and sample count come from common.py, exactly as in run_gemini.py.
Each model writes to its own file: outputs/open__<model>.jsonl. Every reply is appended straight
away, so a dropped session loses at most the call in progress; re-running skips jobs that already succeeded.

Qwen3 / Qwen3.5 think before answering by default: use --no-thinking so the thinking does not use up
the token limit (Gemma 4 does not think by default).

A 7-9B model in float16 does not fit one 16 GB T4: use --4bit there and report it in the methods.
"""
import argparse
import datetime as dt
import json
import time
from itertools import groupby

from common import ROOT, append_jsonl, extract_svg, jobs, load_problems, sha

CONDITIONS = ["none", "placebo", "kg_concepts", "kg_scene"]      # see KG_EXPERIMENT.md and kg.py

TEMPERATURE = 0.7      # same as run_gemini.py; fixed for the whole study
TOP_P = 0.95
MAX_NEW = 4096         # new tokens per reply; replies that hit it are recorded as truncated


def out_path(model):
    return ROOT / "outputs" / f"open__{model.replace('/', '_')}.jsonl"


def parse_shard(text):
    try:
        k, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise SystemExit(f"--shard must look like 1/2, not {text!r}")
    if not 1 <= k <= n:
        raise SystemExit(f"--shard {text}: need 1 <= K <= N")
    return k, n


def prompt_key(job):
    return f"{job.get('condition', 'none')}__{job['problem_id']}__{job['variant']}__{job['regime']}"


def done_prompts(path):
    """job_id -> prompt_sha of every successful record in an output file."""
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    done[r["job_id"]] = r.get("prompt_sha")
    return done


def pending(model, condition="none", only=None, shard=None):
    """Jobs still to run for a model, in job order: never run, or run with a prompt that has since
    changed (e.g. P3 plain, reworded on 4 Dec). condition: one of CONDITIONS, "all", or a comma list."""
    conds = CONDITIONS if condition == "all" else condition.split(",")
    for c in conds:
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition {c!r}; choose from {', '.join(CONDITIONS)} or all")
    problems = load_problems()
    selected = [j for c in conds for j in jobs(problems, c) if not only or j["problem_id"] == only]
    if shard:
        k, n = parse_shard(shard)
        # prompts in a fixed pseudo-random order, so no shard gets all of one condition, regime or wording
        keys = sorted(dict.fromkeys(prompt_key(j) for j in selected), key=sha)
        mine = {key for i, key in enumerate(keys) if i % n == k - 1}
        selected = [j for j in selected if prompt_key(j) in mine]
    done = done_prompts(out_path(model))
    return [j for j in selected if j["job_id"] not in done
            or done[j["job_id"]] not in (None, sha(j["prompt"]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exact Hugging Face model id, pinned")
    ap.add_argument("--only", help="run one problem id only, e.g. P1")
    ap.add_argument("--condition", default="none",
                    help="KG condition: none (default), placebo, kg_concepts, kg_scene, all, or a comma list")
    ap.add_argument("--shard", help="K/N: run every N-th prompt starting at the K-th, e.g. 1/2")
    ap.add_argument("--per-prompt", action="store_true",
                    help="generate a prompt's remaining samples in one call (faster; seed per prompt)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="pass enable_thinking=False to the chat template (Qwen3/3.5 think by default)")
    ap.add_argument("--4bit", dest="load_4bit", action="store_true", help="load in 4-bit (16 GB GPUs)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. On Colab/Kaggle: switch the session to a GPU (T4).")
    gpu = torch.cuda.get_device_name(0)
    print("GPU:", gpu)

    OUT = out_path(args.model)
    todo = pending(args.model, args.condition, args.only, args.shard)
    done = done_prompts(OUT)
    stale = sum(j["job_id"] in done for j in todo)
    print(f"condition {args.condition}" + (f", shard {args.shard}" if args.shard else "")
          + f": {len(todo)} to run here" + (f" ({stale} re-run because their prompt changed)" if stale else "")
          + f" -> {OUT}")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto")
    model.eval()

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop_ids = {t for t in eos | {pad_id} if t is not None}

    template_kwargs = {"enable_thinking": False} if args.no_thinking else {}

    def generate(prompt, n, seed):
        """n sampled replies to one prompt, in one call. Returns [(text, n_new_tokens, truncated)], input length."""
        torch.manual_seed(seed)
        # return_dict=True gives the same result on transformers 4.x and 5.x
        inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True, **template_kwargs).to(model.device)
        n_in = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE,
                                 top_p=TOP_P, num_return_sequences=n, pad_token_id=pad_id)
        replies = []
        for row in out[:, n_in:].tolist():
            stop = next((i for i, t in enumerate(row) if t in stop_ids), None)
            length = stop + 1 if stop is not None else len(row)    # finished replies are padded after the stop
            replies.append((tok.decode(row[:length], skip_special_tokens=True), length,
                            stop is None and length >= MAX_NEW))
        return replies, n_in

    def base_record(job, seed, scope, batch):
        return {**{k: job[k] for k in ("job_id", "condition", "problem_id", "variant", "regime", "sample")},
                "model": args.model, "temperature": TEMPERATURE, "top_p": TOP_P, "seed": seed,
                "seed_scope": scope, "batch_size": batch, "load_4bit": args.load_4bit,
                "thinking": not args.no_thinking, "gpu": gpu,
                "shard": args.shard, "prompt_sha": sha(job["prompt"]),
                "time": dt.datetime.now(dt.timezone.utc).isoformat()}

    count = 0

    def write(record):
        nonlocal count
        count += 1
        append_jsonl(OUT, record)
        status = "ok" if record["svg"] else ("ERROR " + record["error"][:100] if record["error"] else "no <svg> in reply")
        if record.get("truncated"):
            status += " (CUT OFF at the token limit)"
        extra = f" [{record['output_tokens']} tok, {record['gen_seconds']:.0f}s call]" if record.get("gen_seconds") else ""
        print(f"[{count}/{len(todo)}] {record['job_id']}: {status}{extra}", flush=True)

    def run(group, seed, scope):
        records = [base_record(j, seed, scope, len(group)) for j in group]
        t0 = time.time()
        try:
            replies, n_in = generate(group[0]["prompt"], len(group), seed)
        except Exception as e:
            if len(group) > 1 and isinstance(e, torch.cuda.OutOfMemoryError):
                raise
            for r in records:
                r.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
                write(r)
            return
        secs = round(time.time() - t0, 1)
        for r, (text, n_new, cut) in zip(records, replies):
            r.update(raw=text, svg=extract_svg(text), error=None, input_tokens=n_in, output_tokens=n_new,
                     max_tokens=MAX_NEW, truncated=cut, gen_seconds=secs)
            write(r)

    def run_single(job):
        run([job], int(sha(job["job_id"]), 16) % 2**31, "job")

    if args.per_prompt:
        for key, grp in groupby(todo, key=prompt_key):
            grp = list(grp)
            try:
                run(grp, int(sha(key), 16) % 2**31, "prompt")
            except torch.cuda.OutOfMemoryError:
                print(f"{key}: out of GPU memory for {len(grp)} at once; running them one by one", flush=True)
                torch.cuda.empty_cache()
                for job in grp:
                    run_single(job)
    else:
        for job in todo:
            run_single(job)


if __name__ == "__main__":
    main()

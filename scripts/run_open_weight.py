"""Run an open-weight model on every pilot job, on a GPU (Colab T4 or similar).

Usage (from the repo root, on a GPU machine):
    pip install -U transformers accelerate bitsandbytes
    python scripts/run_open_weight.py --model <hf-id> --4bit --only P1   # test on one problem first
    python scripts/run_open_weight.py --model <hf-id> --4bit             # full run, resumes if stopped

Prompts, job ids, temperature and sample count come from common.py, exactly as in run_gemini.py.
Each model writes to its own file: outputs/open__<model>.jsonl. Every reply is appended straight
away, so a dropped session loses at most one job; re-running skips jobs that already succeeded.

A 7-9B model in float16 does not fit one 16 GB T4: use --4bit there and report it in the methods.
"""
import argparse
import datetime as dt

from common import ROOT, append_jsonl, done_job_ids, extract_svg, jobs, load_problems, sha

TEMPERATURE = 0.7      # same as run_gemini.py; fixed for the whole study
TOP_P = 0.95
MAX_NEW = 4096         # new tokens per reply; replies that hit it are recorded as truncated


def out_path(model):
    return ROOT / "outputs" / f"open__{model.replace('/', '_')}.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exact Hugging Face model id, pinned")
    ap.add_argument("--only", help="run one problem id only, e.g. P1")
    ap.add_argument("--4bit", dest="load_4bit", action="store_true", help="load in 4-bit (16 GB GPUs)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. On Colab: Select Kernel -> Colab -> New Colab Server -> GPU (T4).")
    print("GPU:", torch.cuda.get_device_name(0))

    OUT = out_path(args.model)
    done = done_job_ids(OUT)
    todo = [j for j in jobs(load_problems()) if j["job_id"] not in done
            and (not args.only or j["problem_id"] == args.only)]
    print(f"{len(done)} done, {len(todo)} to run -> {OUT}")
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

    for i, job in enumerate(todo, 1):
        seed = int(sha(job["job_id"]), 16) % 2**31
        torch.manual_seed(seed)
        record = {**{k: job[k] for k in ("job_id", "problem_id", "variant", "regime", "sample")},
                  "model": args.model, "temperature": TEMPERATURE, "top_p": TOP_P, "seed": seed,
                  "load_4bit": args.load_4bit, "prompt_sha": sha(job["prompt"]),
                  "time": dt.datetime.now(dt.timezone.utc).isoformat()}
        try:
            # return_dict=True gives the same result on transformers 4.x and 5.x
            inputs = tok.apply_chat_template([{"role": "user", "content": job["prompt"]}],
                                             add_generation_prompt=True, return_tensors="pt",
                                             return_dict=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True,
                                     temperature=TEMPERATURE, top_p=TOP_P,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            new_ids = out[0][inputs["input_ids"].shape[1]:]
            text = tok.decode(new_ids, skip_special_tokens=True)
            record.update(raw=text, svg=extract_svg(text), error=None,
                          input_tokens=int(inputs["input_ids"].shape[1]), output_tokens=len(new_ids),
                          max_tokens=MAX_NEW, truncated=len(new_ids) >= MAX_NEW)
        except Exception as e:
            record.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
        append_jsonl(OUT, record)
        status = "ok" if record["svg"] else ("ERROR " + record["error"][:100] if record["error"] else "no <svg> in reply")
        if record.get("truncated"):
            status += " (CUT OFF at the token limit)"
        print(f"[{i}/{len(todo)}] {job['job_id']}: {status}")


if __name__ == "__main__":
    main()

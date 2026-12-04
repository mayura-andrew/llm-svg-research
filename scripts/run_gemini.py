"""Run the frontier model (Gemini API) on every pilot job.

Setup (once):
    pip install google-genai
    export GEMINI_API_KEY="..."            # Windows PowerShell: $env:GEMINI_API_KEY="..."

Usage:
    python scripts/run_gemini.py --list-models          # find the exact model id to pin
    python scripts/run_gemini.py --model gemini-3.8-flash --only P1   # test on one problem first
    python scripts/run_gemini.py --model gemini-3.8-flash             # full run, resumes if stopped
    python scripts/run_gemini.py --model gemma-4-31b-it               # open-weight model via the API
    (add --no-seed if a model rejects the seed parameter)

Each model writes to its own file: outputs/gemini__<model>.jsonl.

Every reply is appended to the model's own file straight away, so a crash loses at most
one call. Re-running skips jobs that already succeeded.
"""
import argparse
import datetime as dt
import os
import time

from common import ROOT, append_jsonl, done_job_ids, extract_svg, jobs, load_problems, sha

TEMPERATURE = 0.7      # fixed for the whole study; write it in your methods
MAX_TOKENS = 32768   # thinking tokens count toward this cap on Gemini 3; 8192 cut off half the pilot replies


def out_path(model):
    """One output file per model, so runs of different models never skip each other's jobs."""
    safe = model.replace("models/", "").replace("/", "_")
    return ROOT / "outputs" / f"gemini__{safe}.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="exact model id, pinned (e.g. copied from --list-models)")
    ap.add_argument("--only", help="run one problem id only, e.g. P1")
    ap.add_argument("--condition", default="none",
                    choices=["none", "placebo", "kg_concepts", "kg_scene", "all"],
                    help="KG experiment condition (see KG_EXPERIMENT.md); default: the original prompts")
    ap.add_argument("--sleep", type=float, default=6.0, help="seconds between calls (free-tier limits)")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"],
                    help="fix Gemini 3 thinking level for every job and record it (omit for Gemma)")
    ap.add_argument("--no-seed", action="store_true",
                    help="do not send a seed (use if a model, e.g. Gemma, rejects it)")
    args = ap.parse_args()

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    if args.list_models:
        for m in client.models.list():
            print(m.name)
        return
    if not args.model:
        ap.error("--model is required (pin an exact version id)")

    OUT = out_path(args.model)
    done = done_job_ids(OUT)
    todo = [j for j in jobs(load_problems(), args.condition) if j["job_id"] not in done
            and (not args.only or j["problem_id"] == args.only)]
    print(f"{len(done)} done, {len(todo)} to run -> {OUT}")

    for i, job in enumerate(todo, 1):
        seed = None if args.no_seed else int(sha(job["job_id"]), 16) % 2**31
        record = {**{k: job[k] for k in ("job_id", "condition", "problem_id", "variant", "regime", "sample")},
                  "model": args.model, "temperature": TEMPERATURE, "seed": seed,
                  "prompt_sha": sha(job["prompt"]),
                  "time": dt.datetime.now(dt.timezone.utc).isoformat()}
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=args.model, contents=job["prompt"],
                    config=types.GenerateContentConfig(
                        temperature=TEMPERATURE, max_output_tokens=MAX_TOKENS,
                        **({} if seed is None else {"seed": seed}),
                        **({} if not args.thinking_level else
                           {"thinking_config": types.ThinkingConfig(thinking_level=args.thinking_level)})))
                cand = (resp.candidates or [None])[0]
                parts = (cand.content.parts if cand and cand.content and cand.content.parts else [])
                text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
                finish = str(getattr(cand, "finish_reason", None))
                usage = getattr(resp, "usage_metadata", None)
                record.update(raw=text, svg=extract_svg(text), error=None,
                              finish_reason=finish, thinking_level=args.thinking_level,
                              input_tokens=getattr(usage, "prompt_token_count", None),
                              output_tokens=getattr(usage, "candidates_token_count", None),
                              thinking_tokens=getattr(usage, "thoughts_token_count", None))
                if "MAX_TOKENS" in finish and attempt < 3:
                    print(f"  {job['job_id']}: hit MAX_TOKENS, retrying")
                    continue
                break
            except Exception as e:                       # rate limit, network, etc.
                record.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
                wait = 30 * (attempt + 1)
                print(f"  {job['job_id']}: {record['error'][:120]} -> retry in {wait}s")
                time.sleep(wait)
        append_jsonl(OUT, record)
        status = "ok" if record["svg"] else ("ERROR" if record["error"] else f"no <svg> (finish={record.get('finish_reason')})")
        print(f"[{i}/{len(todo)}] {job['job_id']}: {status}")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()

"""Run the frontier model (Gemini API) on every pilot job.

Setup (once):
    pip install google-genai
    export GEMINI_API_KEY="..."            # Windows PowerShell: $env:GEMINI_API_KEY="..."

Usage:
    python scripts/run_gemini.py --list-models          # find the exact model id to pin
    python scripts/run_gemini.py --model <exact-id> --only P1   # test on one problem first (Dec 7)
    python scripts/run_gemini.py --model <exact-id>             # full run, resumes if stopped (Dec 8)

Every reply is appended to outputs/frontier.jsonl straight away, so a crash loses at most
one call. Re-running skips jobs that already succeeded.
"""
import argparse
import datetime as dt
import os
import time

from common import ROOT, append_jsonl, done_job_ids, extract_svg, jobs, load_problems, sha

TEMPERATURE = 0.7      # fixed for the whole study; write it in your methods
MAX_TOKENS = 8192
OUT = ROOT / "outputs" / "frontier.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="exact model id, pinned (e.g. copied from --list-models)")
    ap.add_argument("--only", help="run one problem id only, e.g. P1")
    ap.add_argument("--sleep", type=float, default=6.0, help="seconds between calls (free-tier limits)")
    ap.add_argument("--list-models", action="store_true")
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

    done = done_job_ids(OUT)
    todo = [j for j in jobs(load_problems()) if j["job_id"] not in done
            and (not args.only or j["problem_id"] == args.only)]
    print(f"{len(done)} done, {len(todo)} to run -> {OUT}")

    for i, job in enumerate(todo, 1):
        seed = int(sha(job["job_id"]), 16) % 2**31
        record = {**{k: job[k] for k in ("job_id", "problem_id", "variant", "regime", "sample")},
                  "model": args.model, "temperature": TEMPERATURE, "seed": seed,
                  "prompt_sha": sha(job["prompt"]),
                  "time": dt.datetime.now(dt.timezone.utc).isoformat()}
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=args.model, contents=job["prompt"],
                    config=types.GenerateContentConfig(
                        temperature=TEMPERATURE, seed=seed, max_output_tokens=MAX_TOKENS))
                text = resp.text or ""
                record.update(raw=text, svg=extract_svg(text), error=None)
                break
            except Exception as e:                       # rate limit, network, etc.
                record.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
                wait = 30 * (attempt + 1)
                print(f"  {job['job_id']}: {record['error'][:120]} -> retry in {wait}s")
                time.sleep(wait)
        append_jsonl(OUT, record)
        status = "ok" if record["svg"] else ("ERROR" if record["error"] else "no <svg> in reply")
        print(f"[{i}/{len(todo)}] {job['job_id']}: {status}")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()

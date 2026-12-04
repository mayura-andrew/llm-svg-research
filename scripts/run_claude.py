"""Run a Claude model on every pilot job (uses the Claude API credits from your supervisor).

Setup (once):
    pip install anthropic
    export ANTHROPIC_API_KEY="..."        # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
    Never paste the key into code, chat or a file you commit.

Usage:
    python scripts/run_claude.py --dry-run                 # show job count and a cost estimate, no calls
    python scripts/run_claude.py --only P1 --limit 2       # Experiment 0: two calls only
    python scripts/run_claude.py --only P1                 # one problem (12 calls)
    python scripts/run_claude.py                           # all problems (60 calls), resumes if stopped

Every reply is appended to outputs/claude.jsonl at once, with token counts, so a crash loses
at most one call and you can check the real cost against the plan.
"""
import argparse
import datetime as dt
import time

from common import ROOT, append_jsonl, done_job_ids, extract_svg, jobs, load_problems, sha

MODEL = "claude-sonnet-5-5"      # pin this; write it in decisions.md
TEMPERATURE = 0.7                # fixed for the whole study
MAX_TOKENS = 8192
PRICE_PER_M = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
               "claude-opus-5-5": (4.0, 20.0)}   # USD per million tokens (input, output), Dec 2026
OUT = ROOT / "outputs" / "claude.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", help="run one problem id only, e.g. P1")
    ap.add_argument("--condition", default="none",
                    choices=["none", "placebo", "kg_concepts", "kg_scene", "all"],
                    help="KG experiment condition (see KG_EXPERIMENT.md); default: the original prompts")
    ap.add_argument("--limit", type=int, help="stop after this many calls (for smoke tests)")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between calls")
    ap.add_argument("--dry-run", action="store_true", help="estimate jobs and cost, make no calls")
    args = ap.parse_args()

    done = done_job_ids(OUT)
    todo = [j for j in jobs(load_problems(), args.condition) if j["job_id"] not in done
            and (not args.only or j["problem_id"] == args.only)]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} done, {len(todo)} to run with {args.model} -> {OUT}")

    if args.dry_run:
        pin, pout = PRICE_PER_M.get(args.model, (float("nan"),) * 2)
        in_tok = sum(len(j["prompt"]) / 4 for j in todo)          # rough: 4 characters per token
        out_tok = 3000 * len(todo)                               # assume ~3k output tokens per call
        print(f"~{in_tok/1e6:.3f}M input + ~{out_tok/1e6:.3f}M output tokens "
              f"= about US${in_tok/1e6*pin + out_tok/1e6*pout:.2f} at standard prices")
        print("\nFirst prompt:\n" + (todo[0]["prompt"] if todo else "(nothing to run)"))
        return

    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY from the environment

    total_in = total_out = 0
    for i, job in enumerate(todo, 1):
        record = {**{k: job[k] for k in ("job_id", "condition", "problem_id", "variant", "regime", "sample")},
                  "model": args.model, "temperature": TEMPERATURE, "seed": None,
                  "prompt_sha": sha(job["prompt"]),
                  "time": dt.datetime.now(dt.timezone.utc).isoformat()}
        for attempt in range(4):
            try:
                resp = client.messages.create(
                    model=args.model, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                    messages=[{"role": "user", "content": job["prompt"]}])
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                record.update(raw=text, svg=extract_svg(text), error=None,
                              stop_reason=resp.stop_reason,
                              input_tokens=resp.usage.input_tokens,
                              output_tokens=resp.usage.output_tokens)
                total_in += resp.usage.input_tokens
                total_out += resp.usage.output_tokens
                break
            except Exception as e:                       # rate limit, overload, network
                record.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
                wait = 20 * (attempt + 1)
                print(f"  {job['job_id']}: {record['error'][:120]} -> retry in {wait}s")
                time.sleep(wait)
        append_jsonl(OUT, record)
        if record.get("stop_reason") == "max_tokens":
            status = "TRUNCATED (hit max_tokens)"
        else:
            status = "ok" if record["svg"] else ("ERROR" if record["error"] else "no <svg> in reply")
        print(f"[{i}/{len(todo)}] {job['job_id']}: {status}")
        time.sleep(args.sleep)

    pin, pout = PRICE_PER_M.get(args.model, (float("nan"),) * 2)
    print(f"\nThis run: {total_in} input + {total_out} output tokens "
          f"= about US${total_in/1e6*pin + total_out/1e6*pout:.2f}")


if __name__ == "__main__":
    main()

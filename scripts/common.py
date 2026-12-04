"""Shared helpers for the pilot: loading problems, building prompts, jobs, SVG extraction."""
import hashlib
import json
import os
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
VARIANTS = ["dense", "plain"]
REGIMES = ["zero_shot", "planning_cot"]
SAMPLES = 3


def load_problems(include_todo=False):
    data = json.loads((ROOT / "problems" / "problems.json").read_text(encoding="utf-8"))
    probs = data["problems"]
    if not include_todo:
        probs = [p for p in probs if "TODO" not in (p["dense"] + p["plain"])]
    return probs


def load_template(regime):
    return (ROOT / "prompts" / f"{regime}.txt").read_text(encoding="utf-8")


def build_prompt(regime, problem, variant):
    roles = "\n".join(f"   - {r['role']}: {r['describe']}" for r in problem["roles"])
    return load_template(regime).format(problem_text=problem[variant], role_list=roles)


def jobs(problems, condition="none"):
    """Every (problem, wording, prompt, sample) combination, in a fixed order.

    condition "none" gives the original pilot jobs, ids unchanged. Any other condition
    (see kg.py) adds knowledge-graph text to the prompt and prefixes the job id with it,
    e.g. kg_concepts__P1__dense__zero_shot__s1, so all conditions can share one output file.
    """
    conds = ["none", "placebo", "kg_concepts", "kg_scene"] if condition == "all" else [condition]
    for cond in conds:
        for p in problems:
            for v in VARIANTS:
                for r in REGIMES:
                    prompt = build_prompt(r, p, v)
                    if cond != "none":
                        from kg import add_to_prompt
                        prompt = add_to_prompt(prompt, cond, p["id"])
                    for s in range(1, SAMPLES + 1):
                        base = f"{p['id']}__{v}__{r}__s{s}"
                        yield {"job_id": base if cond == "none" else f"{cond}__{base}",
                               "condition": cond, "problem_id": p["id"],
                               "variant": v, "regime": r, "sample": s, "prompt": prompt}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def extract_svg(text):
    """Return the last complete <svg ...>...</svg> block in a reply, or None."""
    if not text:
        return None
    blocks = re.findall(r"<svg\b.*?</svg>", text, flags=re.S | re.I)
    return blocks[-1] if blocks else None


def done_job_ids(jsonl_path):
    path = pathlib.Path(jsonl_path)
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec.get("error"):
                ids.add(rec["job_id"])
    return ids


def append_jsonl(path, record):
    """Append one record as one line, in a single write, so two processes can share a file."""
    data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)

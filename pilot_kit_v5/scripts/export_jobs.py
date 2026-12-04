"""Write every job's exact prompt to jobs/<condition>.jsonl, for runs outside these scripts
(Kaggle, a local GPU). Every model then sees byte-identical prompts.

    python scripts/export_jobs.py --condition all       # jobs/all.jsonl, 240 jobs
    python scripts/export_jobs.py --condition kg_scene  # one condition, 60 jobs
"""
import argparse
import json

from common import ROOT, jobs, load_problems, sha

ap = argparse.ArgumentParser()
ap.add_argument("--condition", default="all", choices=["none", "placebo", "kg_concepts", "kg_scene", "all"])
a = ap.parse_args()
(ROOT / "jobs").mkdir(exist_ok=True)
path = ROOT / "jobs" / f"{a.condition}.jsonl"
n = 0
with open(path, "w", encoding="utf-8") as f:
    for j in jobs(load_problems(), a.condition):
        f.write(json.dumps({**j, "prompt_sha": sha(j["prompt"])}, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} jobs -> {path}")

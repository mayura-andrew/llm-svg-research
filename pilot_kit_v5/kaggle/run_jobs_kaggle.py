"""Run an exported jobs file on Kaggle (or any GPU) with an open-weight model.

1. On your machine: python scripts/export_jobs.py --condition all   -> jobs/all.jsonl
2. Upload jobs/all.jsonl as a Kaggle Dataset; attach it to a notebook with a GPU.
3. Paste this file into a cell, set the three TODO lines, run. Restartable: done jobs are skipped.
4. Download OUT and put it in the kit's outputs/ folder, named after the model
   (e.g. outputs/open__google_gemma-4-12B-it.jsonl: appending to the pilot's file is fine).

Settings match the pilot's Kaggle runs (temperature 0.7, top-p 0.95), so the old runs remain
the "none" baseline. Prompts come from the jobs file, never rebuilt here.
"""
import datetime as dt
import hashlib
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

JOBS = "/kaggle/input/svg-kg-jobs/all.jsonl"      # TODO: your dataset path
MODEL_ID = "google/gemma-4-12B-it"               # TODO: the same pinned id as the pilot run
OUT = "/kaggle/working/open_kg.jsonl"
CONDITIONS = {"placebo", "kg_concepts", "kg_scene"}  # TODO: add "none" only to re-run baselines (e.g. P3 plain)
ONLY = None                                       # e.g. "P1" for a first test
TEMPERATURE, TOP_P, MAX_NEW = 0.7, 0.95, 4096


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()[:12]


def extract_svg(text):
    blocks = re.findall(r"<svg\b.*?</svg>", text or "", flags=re.S | re.I)
    return blocks[-1] if blocks else None


jobs = [json.loads(line) for line in open(JOBS, encoding="utf-8")]
jobs = [j for j in jobs if j["condition"] in CONDITIONS and (not ONLY or j["problem_id"] == ONLY)]

done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8"):
        rec = json.loads(line)
        if not rec.get("error"):
            done.add(rec["job_id"])
print(f"{len(done)} done, {sum(j['job_id'] not in done for j in jobs)} to run")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto")
model.eval()

for job in jobs:
    if job["job_id"] in done:
        continue
    assert sha(job["prompt"]) == job["prompt_sha"], "jobs file was edited: re-export it"
    seed = int(sha(job["job_id"]), 16) % 2**31
    torch.manual_seed(seed)
    rec = {k: job[k] for k in ("job_id", "condition", "problem_id", "variant", "regime", "sample", "prompt_sha")}
    rec.update(model=MODEL_ID, temperature=TEMPERATURE, seed=seed, time=dt.datetime.utcnow().isoformat())
    try:
        ids = tok.apply_chat_template([{"role": "user", "content": job["prompt"]}],
                                      add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE,
                                 top_p=TOP_P, pad_token_id=tok.eos_token_id)
        new = out[0][ids.shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        rec.update(raw=text, svg=extract_svg(text), output_tokens=int(new.shape[0]),
                   truncated=bool(new.shape[0] >= MAX_NEW and not extract_svg(text)), error=None)
    except Exception as e:
        rec.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(job["job_id"], "ok" if rec["svg"] else ("ERROR " + str(rec["error"])[:100] if rec["error"] else "no <svg>"))
print("finished ->", OUT)

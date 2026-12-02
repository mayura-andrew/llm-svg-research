"""Open-weight run on Kaggle (Dec 8-9). Paste into one Kaggle notebook cell.

Kaggle setup:
  1. Settings -> Accelerator -> GPU T4 x2.  Settings -> Internet -> On (to download the model).
  2. Upload this kit's problems/ and prompts/ folders as a Kaggle Dataset, add it to the
     notebook, and set KIT below to its path.
  3. Run once with ONLY = "P1" to test, then set ONLY = None for the full 60 jobs.
  4. Download /kaggle/working/open_weight.jsonl and put it in outputs/.

Keep prompts, temperature and sample count IDENTICAL to the Gemini run.
"""
# !pip install -q -U transformers accelerate
import datetime as dt
import hashlib
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Each setting can be overridden with an environment variable (the Colab notebook does this).
KIT = os.environ.get("PILOT_KIT", "/kaggle/input/svg-pilot-kit")              # TODO: your dataset path
MODEL_ID = os.environ.get("PILOT_MODEL", "Qwen/Qwen2.5-7B-Instruct")          # TODO: pick a current 7-9B instruct model and pin it
ONLY = os.environ.get("PILOT_ONLY", "P1") or None                             # "" (or None here) for the full run
OUT = os.environ.get("PILOT_OUT", "/kaggle/working/open_weight.jsonl")
LOAD_4BIT = os.environ.get("PILOT_4BIT", "0") == "1"                          # needed on a single 16 GB GPU (Colab T4); report it
TEMPERATURE, TOP_P, MAX_NEW = 0.7, 0.95, 4096
VARIANTS, REGIMES, SAMPLES = ["dense", "plain"], ["zero_shot", "planning_cot"], 3


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()[:12]


def extract_svg(text):
    blocks = re.findall(r"<svg\b.*?</svg>", text or "", flags=re.S | re.I)
    return blocks[-1] if blocks else None


problems = [p for p in json.load(open(f"{KIT}/problems/problems.json"))["problems"]
            if "TODO" not in p["dense"] + p["plain"]]
templates = {r: open(f"{KIT}/prompts/{r}.txt").read() for r in REGIMES}

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        rec = json.loads(line)
        if not rec.get("error"):
            done.add(rec["job_id"])

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if LOAD_4BIT:
    from transformers import BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=quant, device_map="auto")
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto")
model.eval()

for p in problems:
    if ONLY and p["id"] != ONLY:
        continue
    roles = "\n".join(f"   - {r['role']}: {r['describe']}" for r in p["roles"])
    for v in VARIANTS:
        for r in REGIMES:
            prompt = templates[r].format(problem_text=p[v], role_list=roles)
            for s in range(1, SAMPLES + 1):
                job_id = f"{p['id']}__{v}__{r}__s{s}"
                if job_id in done:
                    continue
                seed = int(sha(job_id), 16) % 2**31
                torch.manual_seed(seed)
                rec = {"job_id": job_id, "problem_id": p["id"], "variant": v, "regime": r,
                       "sample": s, "model": MODEL_ID, "temperature": TEMPERATURE, "seed": seed,
                       "prompt_sha": sha(prompt), "time": dt.datetime.utcnow().isoformat()}
                try:
                    # return_dict=True gives the same shape on transformers 4.x and 5.x
                    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                     add_generation_prompt=True, return_tensors="pt",
                                                     return_dict=True).to(model.device)
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True,
                                             temperature=TEMPERATURE, top_p=TOP_P,
                                             pad_token_id=tok.eos_token_id)
                    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                    rec.update(raw=text, svg=extract_svg(text), error=None)
                except Exception as e:
                    rec.update(raw=None, svg=None, error=f"{type(e).__name__}: {e}")
                with open(OUT, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(job_id, "ok" if rec["svg"] else ("ERROR " + str(rec["error"])[:100] if rec["error"] else "no <svg>"))
print("finished ->", OUT)

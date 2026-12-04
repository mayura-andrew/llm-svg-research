# KG experiment: does structured mathematical knowledge help models draw the right diagram?

Pilot design, 4 December 2026. Same models, same problems (P1-P5), same prompts and scoring as the
capability pilot; the only change is a block of knowledge-graph (KG) text added before the problem.

## Question

Does giving a model the concepts and prerequisites a problem uses, taken from a small mathematics
knowledge graph, make its SVG diagram more often geometrically correct? And does it make up for
dense textbook wording?

This joins the project's two threads: the wording study (Study 1) and the prerequisite-knowledge KG
of Alahakoon & Ranasinghe (IEEE SLAAI-ICAI 2025). It is also a first test of the KG step in
*Unpack* (Study 3).

## The knowledge graph (`kg/math_kg.json`, kg-v1)

- **24 concept nodes**, each one plain sentence, with prerequisite edges ("builds on").
  Kinds: concepts (similar triangles, cross-section, related rates, hydrostatic force, ...),
  diagram conventions (scale drawing, SVG's downward y-axis), and **Mathematical English
  vocabulary** ("inverted", "altitude", "stretched", "leaning against"): the words whose meaning
  carries geometry, which the pilot showed models and learners misread.
- **Generic by rule:** no concept node names a problem, holds a problem's number or states an
  answer. Formulas are written in words (no integral sign), because P1 and P4 list "integral" and
  "∫" as answer leaks. `python scripts/kg.py --check` enforces this.
- **Problem links** (which concepts each problem uses) and **scenes** (each problem's situation
  as object | relation | value facts) are curated by hand. So this pilot tests a gold-standard
  KG: an upper bound for what automatic linking could achieve.
- **Placebo nodes:** 21 true but irrelevant maths facts (primes, logarithms, sets, ...).

Have your supervisor read `kg/math_kg.json` and `kg/example_prompts_P3.txt` before any run. A wrong
node would be a wrong treatment.

## Conditions

| Condition | Added before "Problem:" | What it isolates |
| --- | --- | --- |
| `none` | nothing (the capability pilot's prompts, unchanged) | baseline |
| `placebo` | irrelevant maths facts, same header, length within 10% of `kg_concepts` | the effect of a longer prompt that mentions maths |
| `kg_concepts` | the problem's linked concepts and all their prerequisites, prerequisites first | general knowledge and vocabulary |
| `kg_scene` | `kg_concepts` plus the scene facts | the situation spelled out (overlaps Unpack's specification) |

Crossed with wording (dense, plain), prompt (zero-shot, planning) and 3 samples: 60 jobs per
condition per model. The `none` jobs already exist for the two small open models; for the three
API models they come from the capability pilot runs. New work: 180 jobs per model, 900 in all.

## Hypotheses (write these into the pre-registration before looking at results)

| | Prediction | Test (paired: same model, prompt, problem, wording, sample) |
| --- | --- | --- |
| H-KG1 | `kg_concepts` beats `placebo` | McNemar, kg_concepts vs placebo |
| H-KG2 | The KG gain is larger for dense than for plain wording | gain vs none, dense minus plain |
| H-KG3 | `kg_concepts` mainly cuts comprehension errors (C1, C2, C4), less so drawing errors (D1, D2) | share of diagrams with any C vs any D code, by condition |
| H-KG4 | `kg_scene` beats `kg_concepts` | McNemar, kg_scene vs kg_concepts |
| Check | `placebo` vs `none` is about zero | McNemar; a gain here is a length effect |
| Safety | The KG does not raise answer leaks (G) | G count by condition |

H-KG2 is the one that matters most for the thesis: if knowledge makes up for dense wording, the
wording gap is a knowledge gap, and a KG is a fix that does not need the learner to rewrite anything.

## Analysis

`python scripts/pilot_report.py` adds, when KG runs are present:

- `results/kg_compare.csv`: correct rate (95% Wilson interval), C-error and D-error rates and
  leaks, by model, condition, prompt and wording, and pooled.
- `results/kg_paired.csv` and a table in `summary.md`: every paired comparison above, overall and
  by wording, with net gain and exact McNemar p. Stale baselines (prompts that no longer match,
  i.e. the small models' old P3 plain) are left out of pairs.
- `results/fig_kg.png`: correct rate by condition, zero-shot and planning side by side.
- `results/poster_kg.csv` and `\GainKgConceptsDense`-style macros for the poster.

For the thesis (not the pilot): a mixed-effects logistic model,
correct ~ condition x wording x prompt + (1 | model) + (1 | problem).

With 15 diagrams per model and cell this pilot can show direction and size, not significance.
Report rates, intervals and paired counts.

## Threats to validity

- **Gold links and scenes were written by the person who knows the answers.** Mitigate: supervisor
  review, the generic-node rule and the leak check. Next step: link concepts automatically from the
  problem text with your LLM + KG framework. Note that automatic linking itself depends on wording
  (dense "inverted" points to the vocabulary node; plain "point at the bottom" does not need it),
  which is a finding in its own right.
- **`kg_scene` gives orientation away.** That is intended: it is the upper bound. Do not present it
  as a fair comparison with `none`; compare it with `kg_concepts`.
- **Placement and framing.** The block always sits before the problem, under the same header for
  placebo and KG, so the model cannot tell them apart by format.
- **Small n, five problems.** Treat this as a pilot for the LiME-50 study.

## Run plan

```
python scripts/kg.py --check                                   # must print ALL KG BLOCKS OK
python scripts/run_claude.py --condition all --only P1 --limit 4   # smoke test
python scripts/run_claude.py --condition all                   # ~US$7.50 (240 jobs; 'none' may already be done)
python scripts/run_gemini.py --model gemini-3.8-flash --condition all
python scripts/run_gemini.py --model gemma-4-31b-it --condition all
python scripts/export_jobs.py --condition all                  # for Kaggle: jobs/all.jsonl
#   then kaggle/run_jobs_kaggle.py for Gemma 4 12B and Qwen3.5 9B (add "none" to re-run P3 plain)
python scripts/pilot_report.py
```

`--condition all` includes `none`; jobs already done are skipped, so the capability pilot's runs
are reused, not repeated.

# Pilot study kit: does problem wording change LLM-drawn SVG diagrams?

This kit runs the December pilot end to end: problem pairs → prompts → two models →
validation and rendering → blind hand scoring → automatic checks → results and poster numbers.
Every script has been tested on made-up outputs; none of the numbers it will give you exist yet.


## New in kit v5: the KG experiment

Same models and problems, with knowledge-graph text added to the prompt (four conditions:
none, placebo, kg_concepts, kg_scene). Design, hypotheses and run plan: `KG_EXPERIMENT.md`.
The KG itself: `kg/math_kg.json`. Example prompts: `kg/example_prompts_P3.txt`.

## Capability pilot for the poster (kit v4, December 2026)

Goal: measure what current models can and cannot draw, on P1-P5, before the poster on 20 December.
Five models, same 60 jobs each (5 problems x 2 wordings x 2 prompts x 3 samples):

| Tier | Model | How | Status |
|---|---|---|---|
| Frontier | `claude-sonnet-5-5` | `python scripts/run_claude.py` | to run (~US$2) |
| Frontier | `gemini-3.8-flash` | `python scripts/run_gemini.py --model gemini-3.8-flash` | to run (~US$1) |
| Open, large | `gemma-4-31b-it` | `python scripts/run_gemini.py --model gemma-4-31b-it` (add `--no-seed` if refused) | to run (free tier) |
| Open, small | Gemma 4 12B, Qwen3.5 9B | Kaggle, done 3 Dec | in `outputs/` already |

Steps (about one evening, mostly waiting):

1. Set your keys as environment variables yourself (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`). Never paste them into a file or a chat.
2. Smoke test each model: `--only P1 --limit 2`. Check the two replies contain `<svg` and were not cut off.
3. Full runs: the three commands above. Each writes its own file in `outputs/`. A run can be restarted: finished jobs are skipped.
4. Re-run anything cut off (the runner logs `TRUNCATED`): run the same command again.
5. `python scripts/pilot_report.py` -> everything in `results/` (see the top of that script).
6. Open `results/contact/*.png`, pick the poster's example drawings, and check that the
   automatic verdicts look right. Where the checker and your eyes disagree, your eyes win:
   do the blind hand scoring (`validate_render.py`, `make_scoring_sheet.py`, score, then
   `pilot_report.py --hand scoring/scoring_sheet.csv`), which also reports checker-vs-human kappa.
7. Copy `results/poster_numbers.tex`, `poster_chart.csv` and `poster_errors.csv` next to `poster.tex`, and recompile.

Note: P3's plain wording was fixed on 4 Dec (it had lost "stretched"; see `plain_history` in
problems.json). The two small open models ran the old wording; the three new models run the new one.
Say so in the poster caption, or re-run the two small models on Kaggle for P3 only.

## 0. Start here: the experiments, in order

The kit now has five complete problem pairs (P1-P5) and a Claude runner. Run the experiments in
this order; each one checks the step before it, so a problem is caught when it is cheapest to fix.

| # | Experiment | Command | Calls | Approx. cost | Stop and fix if... |
|---|---|---|---|---|---|
| E0 | Pair check | `python scripts/check_pairs.py` | 0 | free | any pair shows `numbers match False` |
| E1 | Dry run | `python scripts/run_claude.py --dry-run` | 0 | free | the prompt printed looks wrong |
| E2 | Smoke test | `python scripts/run_claude.py --only P1 --limit 2` | 2 | < US$0.10 | no `<svg>` in the reply, or output truncated |
| E3 | One problem | `python scripts/run_claude.py --only P1` then `validate_render.py` | 12 | ~US$0.40 | renders are blank or the data-role tags are missing |
| E4 | Full pilot, Claude | `python scripts/run_claude.py` | 60 | ~US$2 | more than 10% errors |
| E5 | Full pilot, Gemini 3.8 Flash and Gemma 4 31B | `run_gemini.py --model ...` (once per model) | 120 | ~US$1-3 | more than 10% errors, or the seed is rejected (use `--no-seed`) |
| E6 | Score and analyse | `validate_render.py`, `make_scoring_sheet.py`, blind scoring, `auto_check.py`, `analyze.py` | 0 | free | unscored rows remain |

**Before E2:** paste the exact OpenStax wording into the `dense` field of P3-P5 (the problem file
names each exercise), keep the numbers identical, and run E0 again. Then write `decisions.md`
(section 3) and do not change prompts or problems after that.

**Which models (pilot):** run all three; together they cost a few US dollars.

| Tier | Model ID | Command |
|---|---|---|
| Frontier 1 | `claude-sonnet-5-5` | `python scripts/run_claude.py` |
| Frontier 2 | `gemini-3.8-flash` | `python scripts/run_gemini.py --model gemini-3.8-flash` |
| Open-weight | `gemma-4-31b-it` | `python scripts/run_gemini.py --model gemma-4-31b-it` (add `--no-seed` if it rejects the seed) |

Each model writes to its own file in `outputs/`. Never use `-latest` aliases or `preview`
models: they change underneath you. Leave Gemini's thinking level at its default and record it
in `decisions.md`. Running Gemma through the API is fine for the pilot because its weights are
public; the Kaggle script stays available if you want to run it yourself.

**After E4:** run `validate_render.py` and open a few PNGs before going further. If most
drawings are blank or off-canvas, the prompt needs fixing, which means starting the pilot again
from E2 with the new prompt and noting the change in `decisions.md`.

## 1. What the pilot is for

A pilot answers practical questions, not the research question:

1. **Does the pipeline work?** Can you generate, render, score and analyse 120 outputs without manual fixes?
2. **Does a dense-vs-plain gap appear at all, and roughly how big?** This sets the sample size for the full study.
3. **Which errors happen?** This is the first draft of your error taxonomy.
4. **Can the automatic checker be trusted?** Compare it with your blind hand scores.

With 30 outputs per cell, **do not claim statistical significance**. Report percentages, 95%
intervals and the paired counts. A null result is still a result: report it.

## 2. Design (freeze this)

| Factor | Levels |
|---|---|
| Problems | 5 (P1-P5) |
| Wording | dense, plain (same numbers, shapes and unknown) |
| Prompt | zero-shot, planning chain-of-thought |
| Model | 1 frontier (Claude API, or Gemini), 1 open-weight (Kaggle) |
| Samples | 3 per condition, temperature 0.7, seed fixed from the job ID |

5 × 2 × 2 × 3 = **60 outputs per model, 120 in total.**

**Primary outcome:** `geometric_correct`, your blind hand score (definition in section 5).
**Secondary:** valid SVG rate, answer leakage, error codes, agreement between the script and you.

## 3. Before you run anything: write `decisions.md` (Dec 6)

Write half a page and commit it to your repo **before** the first model call. It protects you from
fitting the story to the results afterwards.

- H1: geometric_correct is lower for dense than for plain wording.
- H2: the gap is smaller under the planning prompt.
- Primary outcome and its definition (section 5).
- The exact model IDs, temperature, prompts (file hashes), and the rule that prompts do not change after today.
- "I will report all four cells and the paired counts whatever they show."

## 4. Day by day (matches the Sprint plan tab)

**Dec 3: choose problems.** Keep P1 and P2 or replace them with OpenStax exercises of the same
type. Fill P3-P5 in `problems/problems.json`: optimisation, hydrostatic force or volume, and one
algebraic-modelling problem. Pick problems whose set-up has a clear picture with checkable
proportions and orientation.

**Dec 4: plain rewrites and ground truth.** Rules for a plain rewrite (in the spirit of Abedi & Lord, 2001):

1. Keep every number, unit, shape and the unknown identical. The script checks the numbers.
2. One fact per sentence; short sentences.
3. Replace everyday words used in a technical sense ("inverted", "altitude", "falling") with plain
   descriptions. Keep real mathematical terms (radius, rate) that students must learn.
4. State spatial relations explicitly: where the point is, what "top" and "depth" are measured from.
5. Active verbs instead of nominalisations ("the work integral" becomes "an integral for the work").
6. Put the question last.

Then fill each problem's ground truth:
- `roles`: the objects the model must tag. **Descriptions must be neutral** ("the outline of the
  tank", never "the inverted tank"); they are shown with both wordings.
- `checks`: what the script verifies (see the top of `scripts/auto_check.py` for check types).
- `forbidden`: the answer and anything that gives it away (for "set up the integral", the integral itself).

**Dec 5: check the pairs.**
```
python scripts/check_pairs.py
```
Every pair must show `numbers match True`, and the plain wording should have the lower
Flesch-Kincaid grade. Send the pairs to a colleague to confirm each one is mathematically identical.
Create your GitHub repo with this kit in it.

**Dec 6: freeze the prompts.** Paste one P1 prompt by hand into Google AI Studio for each regime.
Fix only wording that is plainly broken, then freeze `prompts/`. Write `decisions.md`.

**Dec 7: first frontier test.**
```
pip install -r requirements.txt
python scripts/run_gemini.py --list-models
python scripts/run_gemini.py --model <exact-id> --only P1
```
Check `outputs/frontier.jsonl`: 12 records for P1, each with an `svg`.

**Dec 8: full frontier run, then Kaggle.**
```
python scripts/run_gemini.py --model <exact-id>
```
It resumes where it stopped. Then set up `kaggle/run_open_weight_kaggle.py` (instructions inside) and test it with `ONLY = "P1"`.

**Dec 9: open-weight run.** Set `ONLY = None`, run, download `open_weight.jsonl` into `outputs/`.

**Dec 10: validate and render.**
```
python scripts/validate_render.py
```
This writes PNGs named by random IDs to `renders/`. **Do not open `scoring/blind_key.csv`.**

**Dec 11-12: blind hand scoring.**
```
python scripts/make_scoring_sheet.py
```
Score every row in `scoring/scoring_sheet.csv` with the rubric below, looking only at
`renders/<blind_id>.png` and the problem (P1-P5). When **all** rows are scored, run
```
python scripts/auto_check.py
```
Run it after scoring, so its verdicts cannot influence yours.

**Dec 13: un-blind and analyse.**
```
python scripts/analyze.py
```
Read `results/pilot_summary.md`, then paste `results/poster_numbers.tex` into the poster's
PILOT RESULTS section and switch `\pilotreadytrue`. Choose the case-study pair: the same problem,
model, prompt and sample number, dense vs plain.

## 5. Scoring rubric (1 = yes, 0 = no)

| Column | Score 1 when |
|---|---|
| `entities_ok` | Every object the problem describes is drawn, and nothing important is invented. |
| `orientation_ok` | Every object is the right way up and in the right place relative to the others. |
| `proportions_ok` | Key lengths match the problem's ratios within about 10%. Judge clear cases by eye; for borderline ones measure on screen. |
| `labels_ok` | The given quantities are labelled and attached to the right part. |
| `clutter_or_overlap` | Labels overlap, are cut off or cannot be read (1 = problem present). |
| `answer_leak` | The drawing shows the unknown's value, the formula or integral the student is asked for, or any value that must be calculated. |
| **`geometric_correct`** | **entities_ok AND orientation_ok AND proportions_ok AND labels_ok.** Leakage is scored separately. |

An output that did not render scores 0 everywhere and gets error code E7.

## 6. Error codes (start of your taxonomy)

| Code | Error |
|---|---|
| E1 | Orientation flipped (e.g. tank point up) |
| E2 | Proportion wrong (e.g. water at half height instead of two-thirds) |
| E3 | Object missing |
| E4 | Label missing, wrong value, or on the wrong part |
| E5 | Labels overlap or are cut off |
| E6 | Answer leaked |
| E7 | Invalid, truncated or empty SVG |
| E8 | Drawing off-canvas or viewBox wrong |
| E9 | Invented object or detail not in the problem |
| E10 | 3D attempt that breaks the geometry |

Several codes can apply to one output (`E1;E4`). If you need a new code, add it here with a one-line definition before you use it.

## 7. Keeping the pilot honest

- Never open `blind_key.csv` before every row is scored.
- Never change prompts or problems after Dec 6. If you must, rerun everything and note it in `decisions.md`.
- Never delete outputs or failed runs; errors are data.
- Do not re-prompt a model that produced a broken SVG. Re-prompting is the render-and-repair baseline for the full study, not part of the pilot.
- **Known trade-off:** giving the model role names makes automatic checking possible, but it also hands the model part of the structure in both wordings, which may shrink the wording gap. Mention this in the limitations.

## 8. When something goes wrong

| Problem | Fix |
|---|---|
| Gemini 429 / quota errors | Raise `--sleep`; spread the run over two mornings. It resumes automatically. |
| Kaggle out of memory | Choose a smaller model, or load in 4-bit and report that you did. |
| `cairosvg` will not install | Run `validate_render.py` in Kaggle or Colab; it still writes the `.svg` files locally. |
| Model wraps the SVG in markdown fences | `extract_svg` already finds the `<svg>…</svg>` block inside any text. |
| Auto-check disagrees with you | Look at the drawing again. Neither is automatically right; note the cases for the full study. |

## Folder layout

```
problems/problems.json      problem pairs, roles, checks, forbidden strings
prompts/                    zero_shot.txt, planning_cot.txt  (frozen after Dec 6)
scripts/check_pairs.py      Dec 5   numbers match, readability, neutral roles
scripts/run_claude.py       Dec 7-8 frontier run with Claude (resumable, logs tokens)
scripts/run_gemini.py       alternative frontier run with Gemini
kaggle/run_open_weight_kaggle.py   Dec 8-9 open-weight run
scripts/validate_render.py  Dec 10  parse, render, blind IDs
scripts/make_scoring_sheet.py      Dec 11  blind scoring sheet
scripts/auto_check.py       Dec 12  geometry and leakage checks (after hand scoring)
scripts/analyze.py          Dec 13  tables, paired counts, poster numbers
outputs/ renders/ scoring/ results/   filled by the scripts
```

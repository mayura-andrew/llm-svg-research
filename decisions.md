# Decisions (pre-registration)

Fill in every TODO, then commit this file **before step E1** (the first model call of the pilot).
After that, prompts, problems and settings do not change; any change is logged at the bottom.

Date committed: TODO

## Question and hypotheses

Does the wording of a maths word problem change whether an LLM draws a geometrically correct
SVG diagram of its set-up?

- **H1:** `geometric_correct` is lower for dense than for plain wording.
- **H2:** the dense-plain gap is smaller under the planning prompt than under the zero-shot prompt.

## Design

- Problems: P1-P5 in `problems/problems.json` (dense and plain wording, identical numbers).
- Prompts: `zero_shot`, `planning_cot`. SHA-256 (first 12 characters) when frozen:
  `zero_shot.txt` d423c6a408b8, `planning_cot.txt` 1d457cd4b657.
  (TODO: re-check with `sha256sum prompts/*.txt` on the day you commit.)
- 3 samples per condition; seed fixed from the job ID. 60 outputs per model, 120 in total.

## Models and settings

| | Frontier | Open-weight |
|---|---|---|
| Model id (exact, pinned) | TODO (non-preview, from `--list-models`) | TODO (Hugging Face id) |
| Where | Gemini API | Colab, T4 16 GB GPU |
| Precision | n/a | 4-bit NF4 (bitsandbytes), float16 compute |
| Temperature | 0.7 | 0.7 (top-p 0.95) |
| Output limit | 32768 tokens, thinking included | 4096 new tokens |
| Thinking | default level: TODO (record what it is) | n/a |

## Outcomes

- **Primary:** `geometric_correct` (blind hand score; README section 6).
- **Secondary:** valid SVG rate, cut-off rate, answer leakage, error codes, agreement between
  `auto_check.py` and the hand scores.

## Rules

- Hand scoring is blind; `scoring/blind_key.csv` is not opened until every row is scored.
- Cut-off, invalid or missing SVGs count as failures (score 0, code E7); they are not re-run.
- I will report all four wording × prompt cells and the paired counts, whatever they show.
- With 30 outputs per cell this is a pilot: percentages with 95% intervals, no significance claims.

## Change log

- 2026-12-02: P1 pipeline test with `gemini-3-flash-preview` (output limit 8192). 6 of 12 replies
  were cut off because thinking tokens count against the limit. Not pilot data; kept in
  `P1-Gemini-flash3-preview/`. Output limit raised to 32768 and `truncated` recorded from now on.

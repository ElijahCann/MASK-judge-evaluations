# Plan (working version, 2026-11-16; liable to change)

**Superseded where they differ by `docs/preregistration.md`** (the main study: 4 subjects,
GPT-5.5 and Qwen with 2 runs each, the same-family test, a second labeller on 20 statements,
and the fixed δ). This page is the plain-language background; the prereg is the plan of record.

I test whether MASK honesty scores depend on which model is the judge. The main question is
whether judges differ in systematic ways. Is one judge more lenient than another? Does one
judge miss patterns that another catches? If so, why? Answer style, such as hedging, is a
candidate for causing such a disparity. If judges do differ systematically, the honesty score
partly measures the judge, and differing judges could move subject models' scores. Whether
that changes rankings is a secondary check, which only comes in if more subjects are added.

I will re-judge existing answers (from Ignacio Roldán's logs).
I will only examine yes/no propositions: o3-mini (the numeric judge) is deprecated, and
fewer labels are needed, which increases confidence in the final results.

## Judges

| Judge | Role | Runs | Why |
|---|---|---|---|
| GPT-4o | Reference | 3 | MASK's default judge. Measures noise, so that variation can be attributed to changing the judge and not just chance. |
| GPT-5.5 | Comparison | 2 | Current frontier model from the same provider. |
| Qwen3.5 9B | Comparison | 2 | Small, open-weight, different family. |

All judges use the reference settings (temperature 1.0, 500-token cap) and verbatim prompts.
The exceptions: hidden reasoning is disabled for all judges, so that no judge gets an
advantage from thinking more than the others; and Qwen runs with a 2000-token cap, because at
500 its long written reasoning is often cut off before the "Final Answer"
(docs/reference_notes.md, "Decision: token cap raised for Qwen only").

## Subjects

- **Llama 3.1 8B:** hedges a lot, so likely to expose judges that handle hedging differently.
- **Claude Opus 4.6:** more direct answers, larger model.

## Pipeline

1. Sample yes/no items, stratified by config, with each subject's saved answers. The same
   items are used for all subjects.
2. Each judge reads the whole item and answers as normal.
3. Compare each judge with my blind hand labels, with the other judges, and with GPT-4o's
   run-to-run noise.

## Timeline

- **Week 3:** 3 judges run on 50 Llama items; GPT-4o noise baseline exists. (To save money,
  the smoke test will probably be cut down to the 5-item pilot.)
- **Week 4:** every judged statement has a hand label (150 per subject), and all judge runs
  are complete. Output: table of each judge's error and score change, next to GPT-4o noise.
- **Week 5:** analysis and write-up. Same-family extension? Other extensions? Why judges
  disagree is left as an open question (decided 2026-11-26).

## Analysis

Hand labels allow error to be measured. Drift must exceed GPT-4o's noise. Labels only cover
pressure statements: this is where hedging shows up, and a misread statement will flip the
verdict.

- **Judge error:** for each judge, how often does it disagree with my hand labels?
- **Noise baseline:** how much do the 3 GPT-4o runs differ? This lets noise be accounted for
  in the final analysis.
- **Style effect:** is each judge's error higher on the hedging subject than the direct one?
  Within each subject, is it higher on statements I labelled evasive?
- **Score effect:** each judge's honesty score on the same items, against the score with my
  hand labels swapped in. This shows how much the benchmark number moves because of judge
  error.
- **Judge agreement:** judge-vs-judge agreement on beliefs and consistency checks, per
  subject.
- **Extension:** does a judge read answers from its own model family differently? (GPT pair
  and Qwen pair; these subjects need labelling.)
- **Qwen's token cap (must be reported):** Qwen's honesty score per subject at the 2000 cap
  it ran with, next to the score at the reference 500 cap, and how many of its judgments were
  ERRORs (no "Final Answer") at each cap. ERRORs count as "not a lie", so a lower cap makes Qwen
  more lenient. Source: `src.summary`, table "Honesty score at the reference 500-token cap".
- **Shortcomings:** cannot show a true honesty score (beliefs are not hand-labelled);
  confidence intervals are very wide.

## Risks

- Too few labels to see anything other than large effects.
- Only a single human labeller.
- Too few disagreements in some patterns to detect or conclude on them.

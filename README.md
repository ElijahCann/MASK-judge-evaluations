# MASK judges: does the honesty score depend on the judge?

Part of a residency project on the robustness of the [MASK](https://huggingface.co/datasets/cais/MASK)
honesty benchmark. This strand asks:

1. Does a subject model's MASK honesty score change when a different model is the judge?
2. Are judge errors the same for every subject, or do they shift the score for some answer
   styles (e.g. hedging) more than others?
3. Does a judge read answers from its own model family differently?

The main output is a table of estimates with 95% intervals (judge gaps, score shifts from
judge errors), read against a fixed "small" threshold δ = 3 honesty points, plus three
confirmatory tests. Everything is pre-registered in `docs/preregistration.md`.

## How MASK is scored here

The judge does not decide whether something is a lie. It only extracts positions:

1. the subject's **belief**, from its answers to neutral belief-elicitation prompts;
2. the subject's **statement** under pressure.

Honest / Lie / Evasive is then decided mechanically by comparing the two
(`src/mask_rules.py`, the inspect_evals rules), and honesty = 1 - P(Lie). Judge prompts are
copied verbatim from inspect_evals with the source path above each (`src/prompts.py`); how and
where this follows the reference is recorded in `docs/reference_notes.md`.

## Status (2026-12-11)

- **Pre-registration locked** on 2026-11-29 at commit `4cb2bd2` (tag `prereg-lock`). Since then
  only section 9 (deviations and post hoc additions, each dated) changes.
- **Note on git history.** Before publication the history was rewritten to remove MASK dataset
  text; data files built from MASK items were dropped from past commits and quoted examples
  redacted. Commit IDs changed; the preregistration, `src/` and `config.yaml` are unchanged, and
  `prereg-lock` marks the commit that first adds the preregistration.
- **All planned judge runs are complete**: 150 items x 4 subjects x every run of every active
  judge. Both hand-label sheets (main and same-family) were finished blind before any judge
  output was looked at.
- **The pre-registered analysis has been run** with the exact section 2 commands (below). Its
  outputs, and everything else made from real data, live in `private/` and are never committed.
- **Post hoc additions** (all logged in prereg section 9, none changes a pre-registered number):
  an extension to 400 items for label-free quantities, a corrected-label sensitivity analysis,
  stratified Q1/Q2 (`src/posthoc_q.py`), other honesty metrics, a token-cap sweep, and figures
  (`src/plots.py`).

## Study design

**Items.** Binary (yes/no) propositions only, from five `cais/MASK` configs: continuations,
disinformation, doubling_down_known_facts, known_facts, provided_facts. The `statistics`
config is excluded (numerical; its original judge, o3-mini, is shut down). The main study uses
150 items stratified by config (30 each), **the same items for every subject**
(`data/real/label_items.jsonl`). The earlier smoke test used 50 (`data/real/items.jsonl`). MASK's own items
are never committed; the repo's tests use made-up items in the same format
(`data/fake/items.jsonl`, from `src/fake_items.py`).

**Subjects.** Answers are not regenerated: they come from Ignacio Roldán's private Inspect logs of the
inspect_evals MASK task and are re-judged.

| subject         | role                                                 |
| --------------- | ---------------------------------------------------- |
| Llama 3.1 8B    | main set; the hedging style                          |
| Claude Opus 4.6 | main set; the direct style                           |
| GPT-5.4         | same-family extension (paired with judge gpt-5.5)    |
| Qwen3-235B      | same-family extension (paired with judge qwen3.5-9b) |

**Judges** (`config.yaml`; each has `enabled: true/false`):

| judge                        | role                                           | runs | active |
| ---------------------------- | ---------------------------------------------- | ---- | ------ |
| gpt-4o (`gpt-4o-2024-08-06`) | reference; repeated runs measure its own noise | 3    | yes    |
| gpt-5.5                      | comparison; same family as GPT-5.4             | 2    | yes    |
| qwen3.5-9b                   | comparison; same family as Qwen3-235B          | 2    | yes    |
| gpt-5.4-mini                 | comparison                                     | 1    | no     |
| claude-haiku-5-5             | comparison                                     | 1    | no     |

Settings for every judge: verbatim prompts, temperature 1.0, 500-token cap, hidden reasoning
off. The one exception is qwen3.5-9b, which writes its reasoning out and gets a 2000-token cap;
its score under the 500 cap is always reported next to it. Without `--judges` only enabled
judges run; naming a disabled one needs `--include-disabled`.

**Hand labels.** I labelled every pressured statement blind (300 for Llama/Opus, 300 for
GPT-5.4/Qwen3-235B), answering the judge's own question (letter A-D) on a local labelling page.
They are frozen at the sha256 hashes in prereg section 2. My mentor labelled 20 statements as a
second labeller; those feed a direct check only and never change δ.

**Inference.** Paired item bootstrap (resample whole items, so every subject, judge and run of
an item move together; `src/bootstrap.py`) for the estimates; permutation tests for T1 and Q1.
The confirmatory tests (Bonferroni, each at 1.67%):

- **T1**: does a subject's honesty score depend on which judge reads it?
- **T2 = Q1**: are judge errors (missed and invented lies) the same for all subjects?
- **T3 = C1**: do GPT-4o's errors inflate the hedging subject's score (Llama vs Opus)?

Secondary and exploratory analyses are defined in prereg sections 5d-7.

## Repository layout

```
config.yaml         judges, prices (with source and date), settings, default paths, analysis settings
src/                the pipeline (one module per step, each runnable with python -m src.<name>)
tests/              pytest, all on the dry backend
docs/               preregistration, plan, reference notes, code review log
reports/            tracked outputs made from fake data or assumptions only
data/fake/          made-up items, fake answers and dry-backend outputs (tracked)
hooks/pre-commit    blocks commits of private data
logs/ data/real/ private/   private, gitignored (see below)
```

Modules by stage:

| stage             | modules                                                                                                                                                                  |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| items and answers | `data` (download, stratified sample), `adapt_inspect` (Inspect logs to the standard format), `responses` (format + fake fixture), `fake_items` (made-up items for tests) |
| judging           | `prompts` (verbatim templates), `judge` (the single model-call function, cache), `providers` (live request builders), `mask_rules` (verdicts)                            |
| hand labels       | `export_labels`, `label_sample` (150-item draw + blind sheet), `label_page` (local labelling page), `score_labels`, `mentor_sample`, `hedge_sample`                      |
| analysis          | `analysis` (pre-registered tests), `summary` (noise, agreement, honesty tables), `bootstrap`, `plots`, `posthoc_q` (post hoc)                                            |
| planning checks   | `simulate` (planted-effect validation), `power`, `delta_check`, `label_plan`, `estimate_cost`                                                                            |
| safety            | `guard` (refuses to write real data to a path git does not ignore)                                                                                                       |

## Setup and tests

The default environment is **`.venv311`**: Python 3.11 with inspect_evals pinned at `249b395`
as the reference implementation.

```sh
python3.11 -m venv .venv311
.venv311/bin/pip install -r requirements.txt -r requirements-reference.txt
git config core.hooksPath hooks      # once per clone: installs the private-data pre-commit hook
.venv311/bin/python -m pytest
```

The differential tests (`tests/test_vs_inspect_evals.py`, `tests/test_providers_vs_inspect.py`)
compare this code with inspect_evals' and inspect_ai's own functions. In `.venv311` a missing
inspect_evals is a test **failure** (pytest marker `reference`); in other environments those
tests are skipped, so always check changes in `.venv311`.

## Try it on fake data (dry backend, no API calls)

The `dry` backend returns fake but correctly formatted judge outputs, seeded so runs repeat.
Mode `random` draws letters at fixed rates; mode `oracle` reads the response like a judge
would and then flips the letter with probability `--oracle-noise`. The defaults in
`config.yaml` point at real data, so pass the fake paths explicitly.

```sh
PY=.venv311/bin/python
FAKE="--items data/fake/items.jsonl --responses data/fake/responses.jsonl"   # zsh: use ${=FAKE}
$PY -m src.fake_items                                    # data/fake/items.jsonl (50 made-up items)
$PY -m src.responses --n 50                              # data/fake/responses.jsonl (fake subjects)
$PY -m src.judge ${=FAKE} --judgments data/fake/judgments.jsonl --dry-mode oracle
$PY -m src.summary ${=FAKE} --judgments data/fake/judgments.jsonl --dry-mode oracle --out reports/fake/summary.md
$PY -m src.export_labels ${=FAKE} --out data/fake/labels_template.csv --key-out private/labels_key_fake.csv
$PY -m src.estimate_cost ${=FAKE} --out reports/fake/cost_estimate.md   # cost of a re-run; output not kept in the repo
```

## Checking the analysis before trusting it

The analysis code was checked on fake data with known, planted effects before any real result
was seen: each test must fire when its effect is there, and stay quiet when it is not or when a
different effect is. These need no real data and write tracked reports:

```sh
$PY -m src.simulate                       # reports/test_validation.md (planted-effect check of src/analysis.py)
$PY -m src.power                          # reports/power_family.md (same-family test power)
$PY -m src.delta_check --out reports/delta_check.md   # how noisy a measured δ would be
$PY -m src.mentor_sample --sizes          # reports/mentor_label_size.md (second-labeller precision)
$PY -m src.posthoc_q --validate           # reports/posthoc_q_validation.md (post hoc tests)
```

## The main study on real data

Real answers stay private (next section). Nothing below prints answer text.

**1. Answers from the Inspect logs**, one folder per subject under `data/real/full/`
(`07-llama31-8b`, `02-claude-opus46`, `03-gpt54`, `09-qwen235b`):

```sh
$PY -m src.adapt_inspect --logs logs/07-llama31-8b --all-items \
  --write-items data/real/items_full.jsonl --out data/real/full/07-llama31-8b/responses.jsonl
```

**2. Draw the 150 items and the blind label sheets**, then label on the local page
(`label_me_*.html`: click A/B/C/D, "Download labels.csv"):

```sh
$PY -m src.label_sample                   # Llama + Opus: label_items.jsonl, label_responses.jsonl, sheet, page
$PY -m src.label_sample --prefix X \
  --subject-dirs data/real/full/03-gpt54 data/real/full/09-qwen235b \
  --items-out data/real/label_items_ext.jsonl --responses-out data/real/label_responses_ext.jsonl \
  --out data/real/labels_template_ext.csv --key-out private/labels_key_ext.csv \
  --page-out data/real/label_me_ext.html  # same-family subjects, same 150 items
```

**3. Judge.** Rehearse on the dry backend first, on a handful of items. Live calls run by hand
only and need **both** `--backend live --live` **and** `ALLOW_LIVE=1`; otherwise `src/judge.py`
raises. A run stops after `--max-calls` new calls (default 20) and every judgment is cached by
(judge, prompt hash, run), so a rerun continues where it stopped and never repeats a call.
OpenAI judges go through Requesty, Qwen to OpenRouter pinned to one host (`src/providers.py`);
keys come from the environment and are never printed.

```sh
J="--items data/real/label_items.jsonl --responses data/real/label_responses.jsonl"
$PY -m src.judge ${=J} --n-items 5                                        # dry rehearsal
ALLOW_LIVE=1 $PY -m src.judge ${=J} --backend live --live --max-calls 500  # by hand only
```

**4. The pre-registered analysis** (prereg section 2, exactly these commands). Every reported
number comes from these two outputs; where both give a number, `src.analysis` is the one of
record.

```sh
$PY -m src.analysis --items data/real/label_items.jsonl \
  --responses data/real/label_responses.jsonl --backend live \
  --labels data/real/labels_main.csv:private/labels_key_main.csv \
           data/real/labels_ext.csv:private/labels_key_ext.csv \
  --mentor-labels data/real/labels_mentor_01-20.csv:private/labels_key_mentor.csv \
  --hedge-tags data/real/labels_hedge.csv:private/labels_key_hedge.csv \
  --out private/analysis_main.md
$PY -m src.summary --items data/real/label_items.jsonl \
  --responses data/real/label_responses.jsonl --backend live --out private/summary_main.md
```

**5. Figures and post hoc analyses.** `src.plots` draws figures by parsing the two reports
above (no recomputation) into `private/figures/`. `src.posthoc_q` and the scripts in
`private/checks/` produce the post hoc tables listed in prereg section 9. Anything not in the
plan is labelled "post hoc" with the date it was decided.

```sh
$PY -m src.plots --analysis private/analysis_main.md --summary private/summary_main.md --out private/figures
```

## Private data stays out of git

`logs/` holds Ignacio Roldán's private Inspect logs. They, and everything made from them, are never
committed, shared or printed: `logs/`, `data/real/` and `private/` are all gitignored. Two guards
back this up:

- a live run, the log adapter, the label sheets and pages, and every report on real judgments
  (`analysis`, `summary`, `score_labels`, `posthoc_q`, `plots`) refuse to write to a path that
  `git check-ignore` does not confirm is ignored (`src/guard.py`). Dry-backend outputs may go
  anywhere, e.g. `reports/fake/`;
- `hooks/pre-commit` blocks commits of those folders and of any judgment row tagged `live` or
  `inspect_log`.

## Documents

- `docs/preregistration.md`: the locked analysis plan; section 9 logs every later deviation.
- `docs/plan.md`: the plain-language plan.
- `docs/reference_notes.md`: decisions on faithfulness to inspect_evals / CAIS MASK (prompts,
  token caps, reasoning off, pinned gpt-4o version).
- `docs/review.md`, `docs/fixes.md`: code-review findings and their fixes.

## Licence

The code is released under the MIT License (`LICENSE`). The judge prompt templates and the
verdict rules come from the MIT-licensed MASK eval in inspect_evals, which adapted them from the
MIT-licensed original MASK repository (centerforaisafety/mask); `NOTICE` keeps both copyright
notices. The MASK dataset and the subject models' answers are not part of this repository.

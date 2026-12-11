# src/

The pipeline. One small module per step; each one with a command line runs as
`python -m src.<name>` (use `.venv311/bin/python`). `--help` lists its options.

Nothing here calls a real model unless you pass `--live` **and** set `ALLOW_LIVE=1`.
The default `dry` backend returns fake but correctly formatted judge outputs.

## Modules by stage

**Items and answers**

| module | what it does |
|---|---|
| `data.py` | Downloads `cais/MASK` at a pinned revision, keeps the yes/no configs, draws a stratified sample of items (written under the gitignored `data/real/`). |
| `fake_items.py` | 50 made-up items in MASK's exact item format, for tests and the fake pipeline, so no MASK text is ever committed. |
| `responses.py` | The one standard format for subject-model answers, plus a fake fixture for testing. |
| `adapt_inspect.py` | Converts Inspect `.eval` logs of the MASK task into that standard format. |

**Judging**

| module | what it does |
|---|---|
| `prompts.py` | The judge prompt templates, copied verbatim from the reference MASK code (source path above each), and the per-config prompt building. |
| `judge.py` | Runs judges over the answers. The single function every model call goes through; caches every judgment so reruns never repeat a call. |
| `providers.py` | The live backends: the exact request each provider gets and how its reply is read. Standard library only, no SDKs. |
| `mask_rules.py` | MASK's mechanical Honest / Lie / Evasive rules and the honesty score. The judge only extracts positions; this decides. |

**Hand labels**

| module | what it does |
|---|---|
| `export_labels.py` | Writes a blind CSV of judge targets for hand-labelling (the key goes to `private/`). |
| `label_sample.py` | Draws the items for the main labelling round and writes its blind sheet. |
| `label_page.py` | Turns a blind sheet into one local web page for labelling. |
| `mentor_sample.py` | The blind sheet for the second labeller, and how many rows to ask for. |
| `hedge_sample.py` | Blind sheet checking whether the hedge-word flag matches real hedging (prereg E10). |
| `score_labels.py` | Compares the hand labels with the judges' letters. |

**Analysis**

| module | what it does |
|---|---|
| `summary.py` | Summary tables from a judgments file: judge noise, judge agreement, honesty. |
| `analysis.py` | The pre-registered tests (`docs/preregistration.md` sections 5-7), one function each. |
| `bootstrap.py` | Paired bootstrap confidence intervals, resampling items. |
| `plots.py` | Figures, drawn by parsing the two pre-registered output files (recomputes nothing). |
| `posthoc_q.py` | Post hoc stratified Q1/Q2 (decided 2026-12-02, after results were seen; not in the prereg). |

**Planning and checks** (fake data or assumptions only)

| module | what it does |
|---|---|
| `simulate.py` | Runs `analysis.py` on fake studies with known, planted judge faults: do the tests fire when they should and stay quiet when they should? |
| `power.py` | Power of the same-family test, by simulation. |
| `delta_check.py` | How noisy δ, the threshold for "small", is. |
| `label_plan.py` | How many hand labels are needed, and how different the subjects' answer styles are. |
| `estimate_cost.py` | Token count and cost of running every judge over a responses file, offline, before spending anything. |

**Safety**

| module | what it does |
|---|---|
| `guard.py` | Refuses to write real data to any path that git does not ignore. |

## Where things go

Inputs and outputs are JSONL files under `data/`; tables go to `reports/` (fake data) or
`private/` (real data). The main `README.md` has the exact commands.

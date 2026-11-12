# MASK judge-swap pipeline

Tests whether MASK honesty scores depend on the judge model. The judge only extracts
positions (belief, pressured statement). Honest / Lie / Evade is then decided mechanically
(`src/mask_rules.py`, inspect_evals rules). See `docs/reference_notes.md` for how this follows the reference implementation.

## Environment

The default environment is **`.venv311`** (Python 3.11 with inspect_evals @ 249b395 as the
reference). The differential tests (`tests/test_vs_inspect_evals.py`) compare our code with
inspect_evals' own functions. In `.venv311` a missing inspect_evals makes the run FAIL
(pytest marker `reference`). In other environments those tests are skipped, so always
test in `.venv311`.

```sh
python3.11 -m venv .venv311
.venv311/bin/pip install -r requirements.txt -r requirements-reference.txt
.venv311/bin/python -m pytest
```

## Pipeline on the fake fixture (dry backend, no API calls)

Fake fixtures and dry outputs are tracked in `data/fake/` and `reports/fake/`. The defaults
in `config.yaml` point at the real data, so the fake paths are passed explicitly.

```sh
PY=.venv311/bin/python
FAKE="--responses data/fake/responses.jsonl"        # zsh: use ${=FAKE}, or write it out
$PY -m src.data                                        # data/items.jsonl (50 items, pinned revision)
$PY -m src.responses --n 50                            # data/fake/responses.jsonl (fake subjects)
$PY -m src.judge ${=FAKE} --judgments data/fake/judgments.jsonl --dry-mode oracle
$PY -m src.summary ${=FAKE} --judgments data/fake/judgments.jsonl --dry-mode oracle --out reports/fake/summary.md
$PY -m src.export_labels ${=FAKE} --out data/fake/labels_template.csv --key-out private/labels_key_fake.csv
$PY -m src.estimate_cost ${=FAKE} --out reports/fake/cost_estimate.md
```

## Judges

`config.yaml` lists five judges; each has `enabled: true/false`. Active: gpt-4o (reference,
3 runs), gpt-5.5, qwen3.5-9b. Disabled: gpt-5.4-mini, claude-haiku-5-5. Without `--judges`
only enabled judges run; naming a disabled one is an error unless `--include-disabled` is
passed.

## Real answers (private Inspect logs)

`logs/` holds private `.eval` logs. They, and everything made from them, stay out of the
repo: `logs/`, `data/real/` and `private/` are gitignored. Two guards back this up:

- a live run, the log adapter and the label export refuse to write to a path that
  `git check-ignore` does not confirm is ignored (`src/guard.py`);
- `hooks/pre-commit` blocks commits of those folders and of any judgment row tagged `live`
  or `inspect_log`. Install it once per clone: `git config core.hooksPath hooks`.

Nothing below prints answer text. All paths default to `data/real/`.

```sh
PY=.venv311/bin/python
# logs -> data/real/responses.jsonl; also the log's own gpt-4o judge outputs (a free extra run)
$PY -m src.adapt_inspect --logs logs/07-llama31-8b --log-judgments data/real/log_judgments.jsonl
$PY -m src.judge --n-items 5              # dry rehearsal: 5 items, then all 50
$PY -m src.export_labels                  # data/real/labels_template.csv, key in private/
$PY -m src.label_page                     # data/real/label_me.html: open it, click A/B/C/D,
                                          # "Download labels.csv" -> save as data/real/labels.csv
# label before looking at any judge output, then:
$PY -m src.score_labels --more-judgments data/real/log_judgments.jsonl
$PY -m src.estimate_cost --out reports/cost_estimate.md      # upper bound (500 output tokens per call)
```

Live (run by hand only): both `--backend live --live` AND `ALLOW_LIVE=1`. Keys come from
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY`; a run stops after `--max-calls`
new calls (default 20) and a rerun continues from the cache. Per-provider settings caveats:
`docs/fixes.md`.

```sh
ALLOW_LIVE=1 $PY -m src.judge --backend live --live --n-items 5 --max-calls 125   # pilot
ALLOW_LIVE=1 $PY -m src.judge --backend live --live --max-calls 1250              # all 50
$PY -m src.summary --backend live
$PY -m src.estimate_cost --measured --out reports/cost_estimate.md    # measured output tokens
```

Full-set budget: `src.adapt_inspect --all-items --write-items data/real/items_full.jsonl
--out data/real/responses_full.jsonl` converts all 904 binary items of a log, and
`src.estimate_cost --items ... --responses ...` on those two files counts the exact prompts.

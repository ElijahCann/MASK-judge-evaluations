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

## Pipeline (dry backend, no API calls)

```sh
PY=.venv311/bin/python
$PY -m src.data                                         # data/items.jsonl (50 items, pinned revision)
$PY -m src.responses --n 10                             # data/responses_fake.jsonl (fake subjects)
$PY -m src.judge --responses data/responses_fake.jsonl  # data/judgments.jsonl
$PY -m src.summary --responses data/responses_fake.jsonl  # reports/summary.md
$PY -m src.export_labels --responses data/responses_fake.jsonl  # blind label sheet
$PY -m src.estimate_cost --responses data/responses_fake.jsonl
```

Real judge backends only run with BOTH `--backend live --live` AND `ALLOW_LIVE=1`.
They read keys from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` and stop
after `--max-calls` new calls (default 20). Per-provider settings caveats: `docs/fixes.md`.

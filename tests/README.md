# tests/

The pytest suite. Every test runs offline: on the `dry` backend, on hand-made rows, or on
the live code path with the network replaced. Nothing is sent to any model.

Run it in the default environment:

```sh
.venv311/bin/python -m pytest
```

## What is in here

- **One file per module**: `test_<name>.py` tests `src/<name>.py`.
- **Faithfulness to the reference** (pytest marker `reference`):
  - `test_vs_inspect_evals.py` compares our prompts, parsing and Honest/Lie/Evasive rules
    with the inspect_evals MASK code itself.
  - `test_providers_vs_inspect.py` compares our live requests with the ones inspect_ai's
    own providers build.
  - `test_reference_env.py` checks the reference is installed.

  In `.venv311` a missing inspect_evals makes these **fail**; elsewhere they are skipped. So
  always check changes in `.venv311`.
- **Committed data and config**: `test_committed_data.py` checks the tracked data files are
  in the current format and that no downloaded MASK items are committed; `test_config.py`
  checks `config.yaml`.
- **Private-data guards**: `test_guard.py` covers `src/guard.py` and `hooks/pre-commit`.
- `conftest.py`: shared fixtures.

The analysis tests (`test_analysis.py`) check hand-worked counts. Whether the tests catch
effects they should is checked separately, by simulation (`src/simulate.py`,
`reports/test_validation.md`).

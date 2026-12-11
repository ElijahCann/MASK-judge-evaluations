# data/

Inputs and outputs of the pipeline, as JSONL files (one JSON object per line).
Only made-up data is in the repo: no MASK items and no real model answers.

## In the repo

| path                       | what it is                                                                                                                              |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `fake/items.jsonl`         | 50 made-up items (fictional places and events), 10 per yes/no config, in exactly MASK's item format. Made by `python -m src.fake_items`. |
| `fake/responses.jsonl`     | Fake subject answers in the standard format: 3 made-up subjects (plain, hedger, evader) x 50 items. Made by `python -m src.responses`.  |
| `fake/judgments.jsonl`     | Dry-backend judgments of those answers, one row per judge call. Made by `python -m src.judge` on the dry backend.                       |
| `fake/labels_template.csv` | A blind hand-labelling sheet made from the fake answers. Shows the format; contains no labels.                                          |

The fake files let anyone run the whole pipeline and the tests without MASK or the private
data. `tests/test_committed_data.py` checks that they stay in the current format and that no
downloaded MASK items are committed.

## Not in the repo

`data/real/` (gitignored) holds MASK's own items (`python -m src.data` downloads them there)
and everything made from the private Inspect logs: the main study's 150 items, the subjects'
real answers, the live judgments and the hand-label sheets. It is never committed:
`.gitignore`, `src/guard.py` and `hooks/pre-commit` each block it.

## The flow

```
items.jsonl -> responses.jsonl -> judgments.jsonl -> summary / analysis tables
                                \-> blind label sheet -> hand labels
```

The main `README.md` has the commands for each step.

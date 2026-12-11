# hooks/

Git hooks shared with the repo. Git does not turn them on by itself: run this once per
clone.

```sh
git config core.hooksPath hooks
```

## `pre-commit`

Runs before every commit and cancels it if:

1. a staged file is under `logs/`, `data/real/` or `private/` (the private folders; this
   catches files forced in with `git add -f`), or
2. a staged `.json` / `.jsonl` file holds judgment rows from a real judge or the private
   logs (backend tag `live` or `inspect_log`), wherever it is.

It is the last of three guards against committing private data, after `.gitignore` and
`src/guard.py`. It protects against accidents only: `git commit --no-verify` skips it.
Tested in `tests/test_guard.py`.

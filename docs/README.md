# docs/

The written plan, the reference decisions, and the record of how the code was reviewed.

| file | what it is |
|---|---|
| `preregistration.md` | **The plan of record.** The pre-analysis plan, locked on 2026-11-29 at commit `4cb2bd2` (tag `prereg-lock`). After the lock only section 9 (deviations and post hoc additions) changes. Every reported number comes from the commands in its section 2. |
| `plan.md` | Plain-language background to the study. Where it differs from the preregistration, the preregistration wins. A good place to start reading. |
| `reference_notes.md` | How the code follows the reference MASK implementation (inspect_evals, and the original CAIS code), and every place it deliberately differs, with reasons. Code comments point here. |
| `review.md` | The round-3 code review of the pipeline. Earlier rounds are in git history. |
| `fixes.md` | What was done about each review finding, and the test that covers it. |

To check the lock yourself:

```sh
git rev-parse --short prereg-lock^{commit}                    # 4cb2bd2
git show prereg-lock:docs/preregistration.md | shasum -a 256  # begins 1eefe
```

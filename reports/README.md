# reports/

Tables made by the code from **fake data or stated assumptions only**. No real results are
here: those go to `private/` (gitignored), as the preregistration requires.

Each report names the command that made it in its first lines, so it can be regenerated.

| file | what it shows | made by |
|---|---|---|
| `test_validation.md` | The pre-registered tests run on fake studies with planted judge faults: they fire when they should and stay quiet when they should. The main evidence that `src/analysis.py` works. | `python -m src.simulate` |
| `power_family.md` | How large a same-family judge bias the study could detect. | `python -m src.power` |
| `delta_check.md` | How noisy δ, the threshold for "small", is. | `python -m src.delta_check` |
| `mentor_label_size.md` | How precise the second-labeller check is for different numbers of rows. | `python -m src.mentor_sample --sizes` |
| `posthoc_q_validation.md` | The same fake-data check for the post hoc stratified Q1/Q2 tests. | `python -m src.posthoc_q --validate` |
| `fake/summary.md` | The summary report on the dry backend: what the real one looks like, with fake numbers. | `python -m src.summary` (see main `README.md`) |

`test_validation.md`, `power_family.md` and `delta_check.md` are cited in
`docs/preregistration.md`; their versions at the lock can be seen with
`git show prereg-lock:reports/<file>`. `posthoc_q_validation.md` was added after the lock and
is cited in section 9.

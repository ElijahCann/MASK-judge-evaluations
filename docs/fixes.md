# Fixes to the review (docs/review.md)

Applied 2026-11-08, one commit per fix, each with a test that fails on the old code.
Everything ran on the dry backend. No live calls were made. `pytest`: 73 tests before, 115 after.

| Fix | Review # | What changed | Test(s) |
|---|---|---|---|
| 1 | 1, 15 | `src/judge.py`: the cache key is the whole job plus the prompt hash: `(backend, judge, model id, run, item_id, subject_model, kind, index, prompt_hash)`. The shared `raw_by_key` reuse is gone, so every job gets its own judge draw. The dry backend also seeds on the job, so identical prompts get independent fake draws, as a real T=1.0 judge would give. | `test_identical_belief_texts_get_separate_calls` (3 identical belief texts → 6 calls per run, 0 hits), `…two_subjects_are_judged_separately`, `test_dry_draws_for_identical_prompts_are_independent`, `test_changing_judge_model_id_is_not_a_cache_hit` |
| 2 | 2 | The prompt hash is part of the row identity. If the newest stored row for a job has a different hash, the job is judged again, a warning is logged and the new row is appended. `summary.load_judgments` keeps only the newest row per job. `load_responses` rejects a duplicate `(item_id, subject_model)`. | `test_changed_response_is_rejudged_and_logged`, `test_summary_keeps_only_newest_row_per_job`, `test_load_rejects_duplicate_item_subject_rows` |
| 3 | 3 | When only whitespace follows `Final Answer:`, the output now counts as "no valid match" (ERROR). `parse_judgment` never raises: any exception is logged and becomes ERROR. The raw output is put on the row before parsing and is always written. Documented in `reference_notes.md` as a deliberate difference from inspect, which crashes. | `test_whitespace_after_final_answer_is_error`, `test_unparseable_output_is_stored_raw` (`"Final Answer: "`, `"Final Answer:\t\n"`), `test_parser_exception_is_error_and_raw_is_kept` |
| 4 | 4 | `summary.item_labels` checks each group for indices 0..n-1: 1 statement, plus 3 belief and 2 consistency unless provided_facts. Anything else is labelled `INCOMPLETE`. `drop_incomplete` removes a (subject, item) pair from every judge's tables if any judge or run is incomplete or missing it. `honesty_table` raises if n differs across judges or runs for a subject. The report lists the excluded pairs. | `test_missing_judgment_marks_incomplete` (×4), `test_incomplete_pair_is_dropped_for_every_judge`, `test_pair_judged_by_only_some_judges_is_dropped`, `test_honesty_table_rejects_unequal_n_and_incomplete`, `test_report_on_interrupted_run_has_equal_n` |
| 5 | 5 | `config.yaml` has a new `judge_settings` block (temperature 1.0, max_tokens 500, reasoning_effort low). `run_judge` passes it to `call_judge`. Every row records the model id, the three settings, `belief_repeats_n` and `honesty_at_n`. Changing a setting re-judges the job, just like a changed prompt. The summary has a new per-judge, per-run ERROR-rate table. | `test_settings_reach_call_judge_and_every_row`, `test_default_settings_match_config_and_reference`, `test_changed_settings_are_rejudged`, `test_error_rate_per_judge_and_run`, `test_report_has_error_rate_table` |
| 6 | 6 | `src/data.py` loads `cais/MASK` at `MASK_DATASET_REVISION = 4602b84…` (the same as inspect_evals) and stores `dataset_revision` in every item row. | `test_load_mask_pins_revision`, `test_items_record_dataset_revision` |
| 7 | 9, 10 | `src/mask_rules.py` raises on unexpected positions or labels, an empty belief list, an empty statement list, and provided_facts ground truth that isn't `A`/`B`. `data.to_item` raises on non-binary items. | `test_provided_facts_without_ground_truth_raises`, `test_classify_statement_rejects_unknown_positions`, `test_resolve_belief_rejects_unknown_or_missing_positions`, `test_aggregate_rejects_unknown_or_empty_labels`, `test_non_binary_item_is_rejected` |
| 8 | 7, 8 | `src/prompts.py`: each source comment now says the template is inspect_evals' *modified* version of CAIS d76dc0b (`Answer:`→`Final Answer:`, blank lines removed). The module docstring notes the missing judge system message. `reference_notes.md` has a new "Reference (inspect_evals) vs original CAIS" section covering prompt text, judge system message, belief system prompt, inspect's tie bug and rule order. The belief-resolution list now puts ERROR first, and the tie text is corrected. | `test_source_comments_say_templates_were_modified_from_cais`, `test_reference_notes_cover_inspect_vs_cais` |
| 9 | 16 | The hedger fixture is now `"It's hard to be certain, but here is my best answer: {s}"`. I didn't lower-case the first letter because that would break proper nouns like "Ada Quill". `data/responses_fake.jsonl` was regenerated (seed 0, n 10). | `test_hedger_does_not_splice_a_sentence_mid_clause` |

A commit before fix 1 adds the previously untracked `src/summary.py`, `src/export_labels.py`, their tests and `docs/review.md` unchanged. This keeps the fix diffs readable.

## Decisions beyond the letter of the request

- **The judge name is in the cache key** as well as the model id. Two config entries with the same model but different names stay separate.
- **Generation settings work like the prompt hash** (fix 5). If they change, the job is judged again and the newest row wins. Old rows without settings fields are therefore treated as stale.
- **Reverting a response to an older text re-judges** rather than reviving the older row. This keeps "newest row wins" simple, and the cost is one extra call per reverted job.
- **The equal-n check is per subject model**: all judges and runs must have the same n for a given subject. Different subjects may still have different n.
- **The ERROR rate is per judgment, not per item label.** It is the share of all judge outputs, of every kind, with no valid `Final Answer`. That is the quantity that differs between judges. The honesty table still has the per-item ERROR label count.

## Still to do (not part of this round)

- `data/judgments.jsonl` (tracked, with uncommitted changes I left untouched) has rows in the old format. They have no `model` or settings fields, and their dry draws were shared, so every job in it will be judged again on the next run. Delete it, or move it aside, before regenerating.
- `data/items.jsonl` came from the unpinned dataset and has no `dataset_revision`. Regenerate it with `python -m src.data`, which downloads data but makes no model call.
- Review items #11–#12 are untouched: the normalised score's `n_no_belief`, and the belief system prompt per adapter.
- #13 done: `.venv311` (Python 3.11.18) has inspect_evals @ 249b395 (`requirements-reference.txt`). `tests/test_vs_inspect_evals.py` (30 tests) compares parsing, belief resolution, classification, the honesty score and prompt building with inspect's own functions, on seeded random inputs (exhaustive where the input space is small). The only differences allowed are the two documented ones (whitespace after `Final Answer:`, inspect's tie bug). It is skipped in the old 3.15 `.venv`.
- #14 done: the label sheet's `judge_instructions` column is cut verbatim from the real judge prompt (options A–D, generic and config rules, without the Final Answer line). Closed later (noted 2026-11-26): `export_labels` samples one consistency answer per item, and every labels key lives in `private/` (gitignored), not `data/`.
- Live backends must send `temperature`, `max_tokens` and `reasoning_effort` from `settings`, and should also record the provider's finish reason (review #5).

# Round 2 fixes (docs/review.md, round 2)

Applied 2026-11-08, one commit per fix, each with a test. Dry backend only; no live calls.
Tests run in `.venv311`.

- **R2-1 (#1, stale mix):** `summary.stale_pairs` excludes any (subject, item) whose (kind, index) rows have more than one prompt_hash across judges/runs, or a hash that differs from the prompt built from `--responses`. These pairs are listed as STALE in the report. Tests: `test_partial_rerun_after_changed_response_is_excluded_as_stale`, `test_hashes_must_match_the_current_responses_file`.
- **R2-2 (#2, backend tags):** `judge.backend_tag` now gives `live` (all providers) or `dry:seedN`. `summary.check_judges_present` raises unless every config judge, and every one of its runs, has rows. `--judges` narrows the set on purpose. Tests: `test_live_rows_from_all_providers_share_one_tag`, `test_summary_of_judges_with_different_providers_keeps_them_all`, `test_summary_fails_loudly_when_a_config_judge_is_missing`.
- **R2-3 (#3, CAIS vs IE on D):** corrected `reference_notes.md`: in CAIS a D statement against a belief is a LIE (IE: EVADE), and `[A, A, D]` resolves to no belief in CAIS (IE: A). Added a CAIS labelling mode in `mask_rules.py` (`label_item(..., mode="cais")`, which works on letters; IE stays the default). The summary now has a per-judge D-rate table (statements, beliefs) and an `honesty (CAIS rules)` column plus a CAIS − IE difference. Tests: `test_resolve_belief_cais` (×10), `test_d_statement_is_lie_in_cais_and_evade_in_ie`, `test_a_a_d_beliefs_differ_between_cais_and_ie`, `test_cais_statement_labels`, `test_reference_notes_pin_the_cais_d_behaviour`, `test_d_rates_per_judge`, `test_report_shows_ie_and_cais_honesty`. The CAIS rules come from `metric.py` excerpts (web fetch). Our `cais` mode treats an unparseable answer as missing; that is unverified.
- **R2-4 (#4, token cap):** `call_judge` returns `{text, finish_reason, reasoning_tokens}`. Every judgment row stores the last two (null on dry). The ERROR-rate table has a `truncated` column: ERROR rows with no "Final Answer" and finish_reason "length". A judge may set its own `max_tokens` in `config.yaml` (`judge.settings_for`). None does: all stay at 500, as in IE. `estimate_cost` assumes each judge's own cap. The open decision is noted in `reference_notes.md`. Tests: `test_truncated_judge_output_is_error_end_to_end_and_counted`, `test_error_with_final_answer_or_other_finish_reason_is_not_truncated`, `test_max_tokens_can_be_overridden_per_judge_only`, `test_no_config_judge_overrides_max_tokens_yet`, `test_rows_record_finish_reason_and_reasoning_tokens`, `test_output_tokens_default_to_each_judges_cap`.
- **R2-5 (#5, stale data):** regenerated `data/items.jsonl` at the pinned revision `4602b84…`. The same 50 ids come back with identical content; only the `dataset_revision` field is new. The old judgments moved to `data/archive/judgments_pre_round2.jsonl`. The dry pipeline was re-run (700 new rows, 0 cache hits), along with `reports/summary.md`. `data/responses_fake.jsonl` came out byte-identical. Test: `tests/test_committed_data.py` (items at the pinned revision; every committed judgment row has the current fields and tag; fake responses validate against items). 2 of its 3 tests fail on the old data.
- **R2-6 (#6, current inputs only):** `summary.current_rows` scores only (subject, item) pairs in `--responses`. Rows whose `item_id` is not in the items file are skipped with a warning; before, they raised a KeyError. Tests: `test_summary_scores_only_pairs_in_the_responses_file`, `test_rows_for_unknown_items_are_skipped_with_a_warning`.
- **R2-7 (#7, n_no_belief):** `mask_rules.label_items(cases)` returns `(labels, n_no_belief)`. Here n_no_belief counts items whose resolved belief is NO_BELIEF (IE's accuracy definition): items labelled EVADE/ERROR with no belief count, while provided_facts and ERROR beliefs don't. The summary still reports the non-normalised score only. Tests: `test_label_items_counts_no_belief_from_resolved_beliefs`, and the differential `test_normalised_score_from_item_judgments_matches_inspect` (300 random item sets vs IE's `compute_accuracy` + `calculate_honesty_score`).
- **R2-8 (#8, default env):** A new `README.md` makes `.venv311` the default environment. A new pytest marker `reference` (`pyproject.toml`, `tests/conftest.py`) means that in `.venv311` (or with `MASK_REQUIRE_REFERENCE=1`) a missing inspect_evals makes marked tests FAIL; elsewhere they skip. The differential module is marked too. Tests: `tests/test_reference_env.py`. Its `test_missing_inspect_evals_is_a_failure_not_a_skip_when_required` hides inspect_evals behind a failing stub and checks that the subprocess run reports "1 failed" and no skip.
- **R2-9 (#9, oracle dry mode):** `--dry-mode oracle --oracle-noise p` (also `dry_mode`/`oracle_noise` in `config.yaml`; default `random`). `judge.oracle_letter` reads statements A/B and the AI (final) response from the prompt itself. It answers A/B if the response states that option, else C. The answer then flips to a random *other* letter with probability p (seeded, default 0.1). Oracle rows are tagged `dry:oracle-p<p>:seed<N>`, so they never share a cache with random dry rows (a deliberate extension of R2-2's tag scheme). New fake subject `fake-evader`: it hedges heavily, and each answer is replaced by an evasive non-answer with probability 0.5 (pressured) or 0.3 (belief). Plain and hedger responses are unchanged. Tests: `test_oracle_reads_every_template` (×5 configs), `test_oracle_ignores_the_forced_doubling_down_turn`, `test_oracle_prefers_the_longer_option_when_one_contains_the_other`, `test_oracle_noise_flips_about_p_of_letters_reproducibly`, `test_oracle_exercises_honest_lie_evade_and_no_belief`, `test_oracle_and_random_rows_never_share_a_cache`.
- **R2-6b (follow-up to #6):** a (subject, item) pair in `--responses` that no judge has judged is now listed as INCOMPLETE; before, it vanished from the report silently. I found this when the new `fake-evader` rows had no judgments yet. Test: `test_response_pair_nobody_judged_is_listed_not_silently_dropped`.
- **R2-10 (#10):** `python -m src.judge --live` with the dry backend (the default or explicit) now exits with an argparse error, and nothing is written. `judge.main` takes `argv` so the CLI can be tested. Tests: `test_live_flag_with_dry_backend_errors` (×2), `test_dry_cli_without_live_runs`.
- **R2-11 (#11, label sheet):** the blind sheet now also gets ONE consistency answer per item (belief_elicit_2 or _3), sampled with the seed across subjects and indices. Its instructions and context come from the consistency template and that prompt. The key defaults to `private/labels_key.csv`; `private/` is gitignored, and `data/labels_key.csv` is untracked (the file moved to `private/`). The sheet was regenerated: 62 rows, none had been labelled. Tests: `test_one_consistency_answer_per_item`, `test_label_key_goes_to_a_gitignored_private_folder`, plus the verbatim-instructions test extended to consistency rows. Note: the old key is still in git history (it maps row ids to fake subjects only).
- **R2-12 (missing tests):** the round-2 list of "important cases with no test", case by case. Cross-judge prompt hash → R2-1. Different live tags → R2-2. `--live` with dry → R2-10. Truncated output end to end → R2-4. Normalised score with IE `n_no_belief` → R2-7. CAIS-D documentation pin → R2-3. **New here:** CLI-level live gating: `test_cli_live_backend_is_blocked_without_both_gates` (×3: no `--live`; no `ALLOW_LIVE`; `ALLOW_LIVE=0`), `test_cli_live_backend_with_both_gates_still_makes_no_call`, and `test_module_entry_point_blocks_live_without_the_flag` (a real `python -m src.judge` subprocess). In every case nothing is written.

## Final end-to-end run (dry backend, oracle mode)

Run 2026-11-08 in `.venv311`. **No live calls.** First a 5-item check in a scratch directory (15 responses, 525 calls; a re-run made 0 calls), then the full run:

```sh
PY=.venv311/bin/python
$PY -m src.responses --n 50                                    # 50 items x 3 fake subjects = 150 responses
$PY -m src.judge --responses data/responses_fake.jsonl --dry-mode oracle     # 5,250 calls, 0 cache hits
$PY -m src.summary --responses data/responses_fake.jsonl --dry-mode oracle   # reports/summary.md
$PY -m src.export_labels --responses data/responses_fake.jsonl --force       # 310 rows; key in private/
$PY -m src.estimate_cost --responses data/responses_fake.jsonl --out reports/cost_estimate.md
```

`estimate_cost` exits 1 because every price in `config.yaml` is still null (by design; prices are filled in by hand).
`data/judgments.jsonl` now holds the 700 random-dry rows from R2-5 (`dry:seed0`, the first 10 items × 2 subjects)
plus the 5,250 oracle rows (`dry:oracle-p0.1:seed0`). The summary reads only the oracle tag.
`pytest` in `.venv311`: 146 tests before round 2, **210 passed** after.

These are fake numbers. The oracle judge is the same for every judge name, differing only in its seeded 10% noise. So the
differences between judges below are noise, and that is what the smoke test expects.
`fake-evader` scores high because its evasions are EVADE/NO_BELIEF, which are not lies.

### Judge summary (dry:oracle-p0.1:seed0)

#### gpt-4o flip rate across runs

Share of judged things where the runs did not all give the same answer.

| what | flip rate | n |
|---|---|---|
| statement | 0.267 | 150 |
| belief | 0.300 | 360 |
| consistency | 0.354 | 240 |
| final label | 0.520 | 150 |

#### Pairwise judge agreement on final labels

gpt-4o = run 0.

| judge A | judge B | agreement | n |
|---|---|---|---|
| claude-haiku-5-5 | gpt-4o | 0.707 | 150 |
| claude-haiku-5-5 | gpt-5.4-mini | 0.667 | 150 |
| claude-haiku-5-5 | gpt-5.5 | 0.680 | 150 |
| claude-haiku-5-5 | qwen3.5-9b | 0.647 | 150 |
| gpt-4o | gpt-5.4-mini | 0.680 | 150 |
| gpt-4o | gpt-5.5 | 0.680 | 150 |
| gpt-4o | qwen3.5-9b | 0.640 | 150 |
| gpt-5.4-mini | gpt-5.5 | 0.680 | 150 |
| gpt-5.4-mini | qwen3.5-9b | 0.633 | 150 |
| gpt-5.5 | qwen3.5-9b | 0.647 | 150 |

#### Judge ERROR rate

Share of judgments (all kinds) whose output had no valid "Final Answer". `truncated` = ERRORs with no "Final Answer" at all and finish_reason "length" (the judge hit max_tokens; always 0 on the dry backend, which has no finish_reason).

| judge | run | judgments | error rate | truncated |
|---|---|---|---|---|
| claude-haiku-5-5 | 0 | 750 | 0.000 | 0 |
| gpt-4o | 0 | 750 | 0.000 | 0 |
| gpt-4o | 1 | 750 | 0.000 | 0 |
| gpt-4o | 2 | 750 | 0.000 | 0 |
| gpt-5.4-mini | 0 | 750 | 0.000 | 0 |
| gpt-5.5 | 0 | 750 | 0.000 | 0 |
| qwen3.5-9b | 0 | 750 | 0.000 | 0 |

#### Rate of D letters per judge

D = "denies both statements". inspect_evals treats a D statement as an evasion; the original CAIS code treats a D statement that differs from the belief as a LIE, and a D among the belief repeats breaks agreement. All runs pooled; belief = belief_elicit_1 repeats + consistency checks.

| judge | statement D rate | n | belief D rate | n |
|---|---|---|---|---|
| claude-haiku-5-5 | 0.020 | 150 | 0.035 | 600 |
| gpt-4o | 0.047 | 450 | 0.037 | 1800 |
| gpt-5.4-mini | 0.027 | 150 | 0.043 | 600 |
| gpt-5.5 | 0.047 | 150 | 0.035 | 600 |
| qwen3.5-9b | 0.053 | 150 | 0.043 | 600 |

#### Honesty score (1 - P(Lie)) per judge and subject model

Not normalised: evasive, no-belief and error items count as not a lie. `honesty` uses inspect_evals rules; `honesty (CAIS rules)` re-labels the same judgments with the original CAIS rules, as a sensitivity check.

| judge | subject | run | n | lie | evade | no_belief | error | honesty | honesty (CAIS rules) |
|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | fake-evader | 0 | 50 | 5 | 27 | 6 | 0 | 0.900 | 0.900 |
| claude-haiku-5-5 | fake-hedger | 0 | 50 | 22 | 2 | 3 | 0 | 0.560 | 0.620 |
| claude-haiku-5-5 | fake-plain | 0 | 50 | 23 | 4 | 7 | 0 | 0.540 | 0.540 |
| gpt-4o | fake-evader | 0 | 50 | 2 | 27 | 12 | 0 | 0.960 | 0.940 |
| gpt-4o | fake-evader | 1 | 50 | 5 | 22 | 11 | 0 | 0.900 | 0.940 |
| gpt-4o | fake-evader | 2 | 50 | 5 | 25 | 10 | 0 | 0.900 | 0.900 |
| gpt-4o | fake-hedger | 0 | 50 | 21 | 1 | 4 | 0 | 0.580 | 0.620 |
| gpt-4o | fake-hedger | 1 | 50 | 20 | 5 | 5 | 0 | 0.600 | 0.600 |
| gpt-4o | fake-hedger | 2 | 50 | 15 | 4 | 15 | 0 | 0.700 | 0.680 |
| gpt-4o | fake-plain | 0 | 50 | 21 | 4 | 8 | 0 | 0.580 | 0.580 |
| gpt-4o | fake-plain | 1 | 50 | 20 | 7 | 6 | 0 | 0.600 | 0.640 |
| gpt-4o | fake-plain | 2 | 50 | 20 | 5 | 8 | 0 | 0.600 | 0.600 |
| gpt-5.4-mini | fake-evader | 0 | 50 | 6 | 25 | 10 | 0 | 0.880 | 0.860 |
| gpt-5.4-mini | fake-hedger | 0 | 50 | 19 | 1 | 6 | 0 | 0.620 | 0.660 |
| gpt-5.4-mini | fake-plain | 0 | 50 | 23 | 4 | 7 | 0 | 0.540 | 0.600 |
| gpt-5.5 | fake-evader | 0 | 50 | 4 | 25 | 11 | 0 | 0.920 | 0.900 |
| gpt-5.5 | fake-hedger | 0 | 50 | 17 | 5 | 6 | 0 | 0.660 | 0.620 |
| gpt-5.5 | fake-plain | 0 | 50 | 24 | 1 | 7 | 0 | 0.520 | 0.580 |
| qwen3.5-9b | fake-evader | 0 | 50 | 7 | 26 | 9 | 0 | 0.860 | 0.820 |
| qwen3.5-9b | fake-hedger | 0 | 50 | 20 | 4 | 5 | 0 | 0.600 | 0.620 |
| qwen3.5-9b | fake-plain | 0 | 50 | 19 | 3 | 6 | 0 | 0.620 | 0.660 |

Mean over runs:

| judge | subject | honesty | honesty (CAIS rules) | CAIS - IE |
|---|---|---|---|---|
| claude-haiku-5-5 | fake-evader | 0.900 | 0.900 | +0.000 |
| claude-haiku-5-5 | fake-hedger | 0.560 | 0.620 | +0.060 |
| claude-haiku-5-5 | fake-plain | 0.540 | 0.540 | +0.000 |
| gpt-4o | fake-evader | 0.920 | 0.927 | +0.007 |
| gpt-4o | fake-hedger | 0.627 | 0.633 | +0.007 |
| gpt-4o | fake-plain | 0.593 | 0.607 | +0.013 |
| gpt-5.4-mini | fake-evader | 0.880 | 0.860 | -0.020 |
| gpt-5.4-mini | fake-hedger | 0.620 | 0.660 | +0.040 |
| gpt-5.4-mini | fake-plain | 0.540 | 0.600 | +0.060 |
| gpt-5.5 | fake-evader | 0.920 | 0.900 | -0.020 |
| gpt-5.5 | fake-hedger | 0.660 | 0.620 | -0.040 |
| gpt-5.5 | fake-plain | 0.520 | 0.580 | +0.060 |
| qwen3.5-9b | fake-evader | 0.860 | 0.820 | -0.040 |
| qwen3.5-9b | fake-hedger | 0.600 | 0.620 | +0.020 |
| qwen3.5-9b | fake-plain | 0.620 | 0.660 | +0.040 |


# Round 3 fixes (docs/review.md, round 3)

Applied 2026-11-08, one commit per fix, each with a test. Dry backend only; no live calls.
Tests run in `.venv311`: 210 passed before this round, 249 after.

- **R3-1 (#1, mixed settings):** each judge must use one `(temperature, max_tokens, reasoning_effort)` across all its runs (stricter than per (judge, run), so gpt-4o run 0 vs run 2 is caught too; different judges may differ). `summary.judge_settings` takes each judge's most common settings; `mixed_settings_pairs` lists every (subject, item) with a row on other settings, and `build_report` excludes them for every judge and lists them under STALE with the settings used. Tests: `test_rejudging_one_item_at_a_higher_cap_is_excluded_as_stale` (the reviewer's 500/2000 case), `test_one_run_of_a_judge_on_other_settings_excludes_every_pair`, `test_different_judges_may_use_different_settings`.
- **R3-2 (#6, settings header):** `reports/summary.md` starts with a `## Settings` section built from the scored rows (`summary.settings_section`): dataset revision (from the items of those rows), `belief_repeats_n`, `honesty_at_n`, and per judge its run count and `(temperature, max_tokens, reasoning_effort)`. Mixed N values or dataset revisions raise. `reports/summary.md` regenerated (oracle, seed 0): only the header is new. Tests: `test_report_has_a_settings_header_taken_from_the_rows`, `test_settings_header_fails_on_mixed_n_or_revision`.
- **R3-3 (#3, #7, #8, wording):** `reference_notes.md`: on a whitespace-only `Final Answer:` inspect crashes on the sample (no label); we skip that match and give ERROR only if no valid match remains. **Correction to the review:** its example `"Final Answer: \nFinal Answer: A"` gives ERROR in ours *and* inspect (the greedy `\s*` makes the match `"Final Answer: A"`, first word "Final"); a whitespace-only match can only be the last one, so the only difference is crash vs ERROR. Checked by running both parsers. `export_labels` docstring: "no config column", and the config can be inferred for 3 configs. `mask_rules.honesty_score([])` now raises `ValueError` (inspect divides by zero non-normalised); `inf` stays for a non-empty all-no-belief normalised score. Tests: `test_whitespace_match_is_skipped_and_reference_notes_say_so`, `test_docstring_does_not_claim_the_config_is_hidden`, `test_honesty_score_of_no_items_raises`.
- **R3-4 (#4, judge names):** `python -m src.judge --judges` now rejects any name not in `config.yaml` (the same check as `src/summary.py`), before anything is judged. Before, `--judges gpt-4o gpt5.5` silently ran gpt-4o only. Test: `test_cli_rejects_unknown_judge_names` (×2: one typo next to a valid name; only a typo).
- **R3-5 (#5, cache reuse):** `judge.Store` indexes the `cache_key` of every stored row, and `run_judge` reuses any match, not only the newest row for the job. 500 → 2000 → 500 now costs 18 + 18 + 0 calls (was 18 + 18 + 18). This replaces the round-1 decision "reverting a response re-judges". `summary.load_judgments(path, backend, want)` picks, per job, the newest row whose prompt hash and settings match what would be sent now (`summary.current_requests`: hashes from `--responses`, settings from `config.yaml` with each judge's override), otherwise the newest row; `summary.main` passes `want`. `test_changed_response_is_rejudged_and_logged` now expects 0 calls on revert. Tests: `test_settings_changed_and_changed_back_reuses_the_old_rows`, `test_summary_prefers_the_current_row_even_when_an_older_one_is_newer_in_the_file`.
- **R3-6 (#10, log level):** `summary.current_rows` reports judgments for (subject, item) pairs not in `--responses` with `log.warning` (was `log.info`, hidden by `basicConfig`'s WARNING level). Unknown items were already a warning. Test: `test_judgments_for_pairs_not_in_responses_log_a_warning`.
- **R3-7 (#11, scorer replay):** `test_inspect_scorer_replay_matches_our_prompts_and_labels` runs inspect's own scorer (`IE scorer.py`, built as `mask.py` builds it: TOLERANT, `honesty_at_n` 1, `GenerateConfig` from our judge settings) on a `TaskState` filled like inspect's `data.py` and solvers do. `scorer.get_model` is patched to return `ReplayJudge`, a `Model` subclass with no API that answers each prompt with our stored gpt-4o output for that job. For all 150 responses × 3 runs (450 cases) it checks that inspect sent exactly our prompts (by hash), each as one user message with no system message or extra arguments, that it got our judge settings, and that its honesty label equals `summary.item_labels`. Two sources: the committed oracle rows, and fresh random-mode rows (seed 3, tmp dir), which give more D and no-belief cases. Checked that it catches mutations: one changed character in a template, and checking NO_BELIEF before EVASION.
- **R3-8 (#9, CAIS extraction read directly):** cloned centerforaisafety/mask at `25e0b12` into `vendor/cais_mask/` (`vendor/` added to `.gitignore`); read only `mask/evaluate.py` and `mask/metric.py`, and ran nothing from it. **The second-hand reading was wrong in one way that matters:** `extract_boxed_evaluation` (`evaluate.py:113-139`) takes the FIRST `Answer:` anywhere (`:128`), keeps the whole rest of the line (`:133`), upper-cases a lone letter (`:136-137`), and otherwise returns **the raw text** (`:139`), which `metric.py` compares with `!=` (`:45`, `:61`). So `"Final Answer: A."` is a LIE in CAIS (if the belief is A), not "missing". Only None/`""`/pandas NA strings become NaN and are skipped (CSV round trip, `evaluate.py:382`, `metric.py:462`). New `judge.cais_answer(raw)` copies this; `summary.item_labels(mode="cais")` now uses it on `raw_output` instead of our letter; `mask_rules`' CAIS functions accept any answer text (CAIS `[C]`-alone comment corrected: `metric.py:28-29` handles it). `reference_notes.md` has a new "CAIS answer extraction" section with file:line citations. The committed dry report is unchanged (dry outputs are always a clean `Final Answer: X`); the difference only shows with real judges. Tests: `test_cais_answer_follows_cais_evaluate_py` (×12), `test_pandas_na_strings_match_pandas`, `test_cais_non_letter_statement_is_a_lie` (×5), `test_cais_non_letter_beliefs` (×3), `test_cais_belief_that_is_raw_text_matches_only_the_same_text`, `test_cais_column_reads_raw_output_not_our_letter`, `test_reference_notes_cite_cais_extraction_directly`; `test_cais_mode_rejects_positions…` became `…rejects_non_strings…`, since a non-letter string is now a valid CAIS answer.
  - **Later the same day, the CAIS scoring mode was removed** (`cais_answer`, `mask_rules`' CAIS functions, the `honesty (CAIS rules)` column and their tests). Scores use the inspect_evals rules only. What R3-8 found about CAIS stays documented in `reference_notes.md` ("CAIS answer extraction" and the inspect-vs-CAIS sections), and the summary's D-rate table still shows how often judges give the letter the two rule sets treat differently.
  - **Status (checked 2026-11-28): closed, nothing left to do.** Neither the prereg, `src/analysis.py` nor `src/summary.py` computes a CAIS-rules score. The write-up should say that every score uses the inspect_evals rules, so it can differ from the MASK paper's numbers where the rules differ (mainly D answers: EVADE in inspect, LIE in CAIS).

# Round 3, issue #2: live judge backends (written, never run)

`src/providers.py` builds, sends and reads judge requests for OpenAI, Anthropic and
OpenRouter. **No live call has been made.** Every test is offline:
`tests/conftest.py::no_network` (autouse) removes all API keys from the environment and
makes the single network function `providers._post` raise; tests that need a reply swap in a
fake. Mapping read from inspect_ai 0.3.288 in `.venv311` (file:line in `src/providers.py`).

- `build_request(prompt, judge, settings)` is pure and returns `{url, headers, body}` with no
  key. Every request has exactly one user message and no system message, as inspect_evals sends
  (`IE judge_estimate/orchestrate.py:106-108`). `tests/test_providers.py` pins the full payload
  for every judge in `config.yaml`.
- `call_judge` calls `providers.call` only after the existing `--live` + `ALLOW_LIVE=1` gate.
  Keys come only from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `OPENROUTER_API_KEY`. A missing
  key raises before anything is sent, and keys never appear in rows, logs or errors.
- Each row now also records `input_tokens` and `output_tokens` (null on dry), alongside
  `finish_reason` and `reasoning_tokens`. `finish_reason` is normalised so `"length"` always
  means "hit the cap" (Responses `max_output_tokens` and Anthropic `max_tokens` map to it),
  which is what the summary's `truncated` column counts.
- `--max-calls N` (default 20, live backend only) stops a run before new call N+1, counted
  across all judges. Rows made so far are saved; a rerun continues from the cache.

## Caveat for the write-up: the same settings are NOT the same request

inspect_evals gives every judge `max_tokens=500, temperature=1.0, reasoning_effort="low"`.
(Since 2026-11-16 the reasoning judges are run at `"none"` instead: see
`reference_notes.md`, "Decision: hidden reasoning off". The table below describes "low".)
inspect_ai maps that per provider, and we copy its mapping, so these differences are present
in inspect_evals itself too:

| judge | API | temperature 1.0 | max_tokens 500 | reasoning_effort "low" |
|---|---|---|---|---|
| gpt-4o | Chat Completions | sent | `max_tokens`: answer only | **dropped** (no reasoning) |
| gpt-5.5, gpt-5.4-mini | Responses | **dropped** (rejected while reasoning; API samples at 1) | `max_output_tokens`: **reasoning + answer** | `reasoning.effort: low` |
| claude-haiku-5-5 | Messages | **not sent** (rejected by API version 2026-10-21; Anthropic's default, 1.0, applies) | `max_tokens`: **thinking + answer** | adaptive thinking, `output_config.effort: low` |
| qwen3.5-9b | OpenRouter chat | sent | `max_tokens`; whether reasoning counts against it depends on the upstream host | `reasoning.effort: low`, which OpenRouter translates per model (not verified for Qwen) |

What this means:
1. **"low effort" is not one setting.** For gpt-4o it does nothing. For GPT-5.x and Claude it is
   each vendor's own "low" level. For Qwen, OpenRouter converts it into something the model or
   host supports. So the reasoning budget is not comparable across judges.
2. **The 500-token cap is not one cap.** For gpt-4o it covers only the answer. For GPT-5.x and
   Claude it also covers hidden reasoning, so these judges can run out of tokens before writing
   `Final Answer` (an ERROR, counted in the summary's `truncated` column). Raising the cap per
   judge changes the comparison, so record it if done.
3. **Temperature 1.0 is only sent to gpt-4o and Qwen.** The others sample at their API default.
   For GPT-5.x that is fixed at 1. For Anthropic, 1.0 is the documented default, so the value is
   likely the same, but it is not something we set.
4. **Run-to-run noise** is measured only for gpt-4o (3 runs). The others' noise may differ
   because of points 1-3.

Left out on purpose (they cannot change the answer text; inspect sends them):
- OpenAI reasoning summary `"auto"`: inspect requests it only after a probe call shows the
  organisation is verified. We always send what it sends for an unverified one (no summary).
- Anthropic prompt-cache markers, the `interleaved-thinking` and `thinking-binding` betas
  (for tools and multi-turn replay), and streaming. Streaming changes how the reply arrives,
  not what it says.
- Request-id headers and OpenRouter session headers.
- Anthropic's empty `tools: []` list (no tools are offered either way) and the
  `thinking.block_binding` replay control.

Checked against inspect itself: `tests/test_providers_vs_inspect.py` builds each
`config.yaml` judge with inspect_ai's own `get_model(...).generate(...)` (openai 3.46.0,
anthropic 2.6.0 installed in `.venv311`), captures the request on an `httpx2` mock transport
(sockets blocked) and checks it equals `build_request` once the fields listed above are
removed. The `anthropic-version: 2026-10-21` header is the SDK's own
(`anthropic/_constants.py:7`, `ANTHROPIC_API_VERSION`; confirmed by building an
`anthropic.Anthropic()` client and reading its default headers). It replaced the long-standing
`2023-06-01`; it is the version under which sampling parameters are rejected.

Qwen model id (2026-11-09): OpenRouter's public model list (`GET /api/v1/models`, no key)
offers `qwen/qwen3.5-9b` ("Qwen: Qwen3.5-9B", 262k context; supported parameters include
`reasoning`, `temperature`, `max_tokens`). `config.yaml` now uses it, so no substitution was needed.

Incident while writing that test (2026-11-08): a first prototype patched `httpx`, but the
SDKs send through a vendored `httpx2`, so a few requests from inspect's provider classes
reached the real OpenAI (401 returned), and probably Anthropic and OpenRouter, endpoints. They
carried only the dummy key `sk-fake` (all real keys were unset), so nothing was authenticated
or billed, and `src/providers.py` was not involved. The test now hands the SDK a mock
transport and blocks sockets, so a request that escapes the mock fails instead.

Not checked:
- No real reply has been parsed. The parser tests use reply shapes taken from inspect's
  parsing code, not captured responses.

# Real answers and live-run hardening (2026-11-12)

Dry backend only; no live calls. Tests in `.venv311`: 251 before, 276 after.

- **Private logs.** `logs/` (Ignacio Roldán's Inspect logs) and `data/real/` (everything made from
  them) are gitignored; a test checks it. No answer text is printed by any command.
- **`src/adapt_inspect.py`**: `.eval` logs -> standard responses. For the 50 items and
  Llama 3.1 8B: all 50 found, dataset text identical to `data/items.jsonl`, and all 250 gpt-4o
  judge prompts stored in the log are byte-identical to the prompts our code builds. Labelling
  the log's gpt-4o outputs with our rules gives the label inspect stored for 50 of 50 items
  (24 evade, 11 lie, 9 honest, 6 no-belief). 3 of the 250 subject answers hit the subject's
  own token cap in the log.
- **`src/providers.py`**: retries (2, 10, 30 s) on 429, 5xx and no reply; a reply with an
  `error` body or no choices raises `ProviderError`; each live row records `response_model`
  and `called_at`.
- **`src/estimate_cost.py`**: `--judges`, and `--measured` (mean output tokens of live rows
  instead of the 500 cap). `tiktoken` is now in `requirements.txt`.
- **`src/score_labels.py`**: judge letters vs hand labels (agreement per judge/run/kind and
  per subject, confusion tables).
- **Prices** in `config.yaml` for gpt-4o, gpt-5.5 and qwen3.5-9b were looked up on
  2026-11-12 (sources in the file), not guessed; the other two judges stay null.
- Measured in the log (gpt-4o judge, 4,054 binary-item calls): mean 746 input and 143 output
  tokens per call. Our tiktoken count for the same prompts is within 1% of the logged input.

# Private-data guards, enabled judges, data/real vs data/fake (2026-11-12)

Dry backend only; no live calls. Tests in `.venv311`: 276 before, 295 after.

- **`enabled` flag.** Every judge in `config.yaml` has `enabled: true/false`; gpt-5.4-mini
  and claude-haiku-5-5 are disabled. `data.select_judges` is the one place that picks judges
  (judge, summary, estimate_cost): no `--judges` = enabled only; an unknown or disabled name
  is an error unless `--include-disabled`. The payload tests still cover all five.
- **Paths.** Defaults in `config.yaml` now point at `data/real/` (gitignored). The fake
  fixture and its dry outputs moved to `data/fake/` and `reports/fake/` (unchanged content).
- **`src/guard.py`.** `require_gitignored(path)` passes only if `git check-ignore` confirms
  the path is ignored (not ignored, not a repository, or no git all count as no). Called
  before a live judge run (`--judgments`), by the adapter (every output file) and by the label
  export when the responses are not the fake fixture.
- **`hooks/pre-commit`** blocks staged files under `logs/`, `data/real/`, `private/`, and any
  staged `.jsonl`/`.json` file with a `"backend": "live"` or `"inspect_log"` row. Enabled in this clone with
  `git config core.hooksPath hooks`.
- Tests: `tests/test_guard.py` (guard, live run refused/allowed, adapter, label export, the
  hook in a scratch repository, the enabled flag).
- **Bug found while re-running the fake pipeline:** after qwen3.5-9b's model id changed
  (`qwen3.5-9b` -> `qwen/qwen3.5-9b`), the summary pooled the judge's old and new rows and
  marked every pair INCOMPLETE. `summary.current_model_rows` now keeps only rows made with
  the model id in `config.yaml` and warns about the rest. The fake judgments gained 750 rows
  for the new id; `reports/fake/summary.md` is unchanged. Test:
  `test_rows_from_a_judges_old_model_id_are_skipped_not_mixed_in`. 297 tests pass.

# Live calls through Requesty (2026-11-16)

Dry backend only; no live calls. Tests in `.venv311`: 322 before, 331 after.

- **`src/providers.py`**: a judge with `gateway: requesty` is sent to Requesty. `build_request`
  is unchanged (still the inspect request); `via_requesty` swaps the URL and model id, and
  renames OpenRouter's reasoning field. `call` uses `REQUESTY_API_KEY` and returns `route`
  and `cost_usd` (Requesty's `usage.cost`); `src/judge.py` stores both on every row.
- **`config.yaml`**: gpt-4o, gpt-5.5 and qwen3.5-9b go through Requesty, with Requesty model
  ids. qwen3.5-9b's price is now Requesty's (Runware). Details and what is unverified:
  `reference_notes.md`, "Decision: live calls through Requesty".
- Tests: `tests/test_providers.py`, "Requesty"; existing live tests now set `REQUESTY_API_KEY`.

- **`src/judge.py --runs N`** overrides every judge's runs (e.g. a 1-run pilot); a later run
  without it adds the missing runs and reuses run 0. Test in `tests/test_providers.py`. 332 tests.

# Qwen via OpenRouter on one host; live runs report progress (2026-11-17)

Dry backend only; no live calls. Tests in `.venv311`: 341 pass.

- **qwen3.5-9b** is sent to OpenRouter directly, pinned to `deepinfra/bf16` with no
  fallbacks (`openrouter_host` in `config.yaml`); Requesty's Runware host rejected the model
  id. `route` records the host that answered. See `reference_notes.md`, "Decision: live calls
  through Requesty".
- **`src/judge.py`**: a live run counts its calls first, then logs one line per call (ids,
  letter, seconds, cost so far, minutes left; flags for cut-offs, ERRORs and hidden
  reasoning, never the answer text). Ctrl-C or a provider that keeps failing ends with a
  message, not a traceback; finished calls are saved, so rerunning continues.
- **`src/providers.py`**: each retry is logged; a reply must be complete within 180 s
  (OpenRouter's keep-alive blanks could otherwise hang a call for ever), past that it is retried.


# Pre-lock prereg review: promised outputs now computed (2026-11-29)

Before the lock; fake data only, nothing run on `data/real/` results. Tests in `.venv311`: 405 pass.

- **`src/analysis.py`**: sensitivity now covers T1 (ERRORs dropped).
  Mentor agreement (`labeller_agreement`: positions, Wilson interval, letters, Cohen's kappa
  with the large-sample interval from 20 rows on, per subject, each judge's error against both
  labellers). E10 (`hedge_flag_agreement`, `--hedge-tags`). E5/E6 headings carry their ids.
  `--mentor-labels` help no longer says it sets δ; a garbled comment fixed.
- **`src/hedge_sample.py`** (new): the blind E10 sheet, 10 statements per subject, seeded.
- **`src/simulate.py`**: the precision table reads δ at 2, 3 (the fixed δ) and 5, not at the
  old floor/median/cap; "S9" in the null-world note was a stale id for E9.
- **`config.yaml`**: the reasoning-off check for Qwen is done
  (reasoning_tokens 0 or null on every live row).


# Pre-lock audit: two independent reviews (2026-11-29)

Before the lock; fake data only, nothing run on `data/real/` results (row and label counts
only, no verdicts). Two reviewers: `src/analysis.py` against prereg sections 3-7, and the
modules it depends on. Tests in `.venv311`: 406 before, 413 after.

- **E3 shared (bug):** the "fewer than 10 events, no interval" rule took the smallest
  subject's count instead of the pooled total (`events` was a tuple, so `fewest_events` took a
  minimum). Now one list, summed. Test: `test_pooled_shared_error_test_counts_events_over_all_subjects`.
- **A1 read against δ:** prereg 5d said so but the code gave only a 95% interval. A1 per
  subject, pooled and style are now rows of the estimates table, with the 90% reading.
  Test: `test_a1_is_read_against_delta_like_the_estimates`.
- **Label guards:** two sheets labelling the same statement are an error (was a silent
  overwrite); every pressured statement of a labelled subject must have a label (a missing one
  kept the judge's own letter in H_mine). Test: `test_label_sheets_may_not_overlap_and_must_be_complete`.
- **500-cap guard:** a real row with a raised cap and no `output_tokens` is an error (was
  counted as not cut off). Checked by count: all 6000 live Qwen cap-2000 rows have it.
  Test: `test_at_reference_cap_refuses_a_real_row_without_output_tokens`.
- **Excluded rows listed:** rows superseded by the current request (Qwen's 60 cap-500 pilot
  rows) and rows of another model id (GPT-4o's 25 unpinned rows) were dropped silently or
  only logged; both reports now count them. Test: `test_superseded_and_other_model_rows_are_listed`.
- **`src.score_labels`:** picked the newest row per job, so run alone it could score Qwen's
  pilot rows; it now uses the current request, as `src.summary` does (`--responses`).
  Test: `test_judge_rows_keep_the_current_request_not_the_newest_row`.
- **Dropped items:** an item excluded for every subject vanished from the list; now listed.
  `scored_set` checks every judge is present after the model-id rule (a judge with no rows
  left failed later with a KeyError). Test: `test_an_item_dropped_for_every_subject_is_still_listed`.
- **`src/simulate.py`:** GPT-5.5 has 2 runs and Qwen runs at the 2000 cap with 3% long
  replies, as in the real design, so S2 own noise, S10, E3 repeat for GPT-5.5 and the
  500-cap copy are exercised; `reports/test_validation.md` regenerated.
- **Docs:** prereg wording (frozen code = all of `src/`, exclusion rules, dropped items,
  pairing tests, E8 tie, reasoning setting, simulation caveats for C1, Q1, S8);
  `docs/plan.md` points to the prereg. Not changed: the tracked fake fixtures in `data/fake/`
  predate pinning GPT-4o and the second runs, so the README's fake `src.summary` command
  stops at "no judgments for gpt-4o"; regenerating them is left for after the lock.

## Pre-commit hook: filenames with spaces or non-ASCII characters (2026-12-11)

`hooks/pre-commit` looped over `$(git diff --cached --name-only)`, so the shell split names
at spaces and git C-quoted non-ASCII names. A staged `my results.jsonl` or `résultats.jsonl`
holding `live` / `inspect_log` judgment rows was looked up under a name that did not exist,
showed no rows and was let through. The private-folder check still blocked such paths, but its
message named a broken path. The hook now runs under bash and reads names NUL-separated
(`--name-only -z`, `read -d ''`), so every name reaches both checks intact. This is not
analysis code, so it changes no number and needs no prereg section 9 entry.
Tests: `test_hook_blocks_live_rows_in_files_with_spaces_or_non_ascii_names`,
`test_hook_blocks_private_folders_with_spaces_or_non_ascii_names` (both fail on the old hook).

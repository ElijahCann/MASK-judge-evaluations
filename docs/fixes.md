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
- #14 partly done: the label sheet's `judge_instructions` column is cut verbatim from the real judge prompt (options A–D, generic and config rules, without the Final Answer line). Still open: sampling a consistency row, and moving `labels_key.csv` out of `data/` until labelling is done.
- Live backends must send `temperature`, `max_tokens` and `reasoning_effort` from `settings`, and should also record the provider's finish reason (review #5).

# Round 2 fixes (docs/review.md, round 2)

Applied 2026-11-08, one commit per fix, each with a test. Dry backend only; no live calls.
Tests run in `.venv311`.

- **R2-1 (#1, stale mix):** `summary.stale_pairs` excludes any (subject, item) whose (kind, index) rows have more than one prompt_hash across judges/runs, or a hash that differs from the prompt built from `--responses`. These pairs are listed as STALE in the report. Tests: `test_partial_rerun_after_changed_response_is_excluded_as_stale`, `test_hashes_must_match_the_current_responses_file`.
- **R2-2 (#2, backend tags):** `judge.backend_tag` now gives `live` (all providers) or `dry:seedN`. `summary.check_judges_present` raises unless every config judge, and every one of its runs, has rows. `--judges` narrows the set on purpose. Tests: `test_live_rows_from_all_providers_share_one_tag`, `test_summary_of_judges_with_different_providers_keeps_them_all`, `test_summary_fails_loudly_when_a_config_judge_is_missing`.

"""Tests for src/judge.py. Everything runs on the dry backend; nothing is sent anywhere."""
import json

import pytest

from src.judge import (LiveNotAllowed, Store, call_judge, extract_letter, parse_judgment,
                       run_judge, to_position)
from src.responses import make_fake_responses


@pytest.fixture
def responses(items):
    return make_fake_responses(list(items.values()), n=10)


# --- dry backend ---

def test_dry_output_is_formatted_and_parseable(judge):
    out = call_judge("some prompt", judge, run=0)
    assert extract_letter(out["text"]) in list("ABCD")
    assert out["finish_reason"] is None and out["reasoning_tokens"] is None


def test_dry_is_reproducible_and_varies_with_seed_run_and_judge(judge):
    outs = lambda **kw: [call_judge(f"p{i}", judge | kw.pop("j", {}), **kw) for i in range(40)]
    assert outs(run=0, seed=0) == outs(run=0, seed=0)
    assert outs(run=0, seed=0) != outs(run=0, seed=1)
    assert outs(run=0, seed=0) != outs(run=1, seed=0)
    assert outs(run=0, seed=0) != [call_judge(f"p{i}", judge | {"name": "other"}, run=0) for i in range(40)]


# --- live guard ---

@pytest.mark.parametrize("live,env", [(False, None), (True, None), (False, "1"), (True, "0")])
def test_live_blocked_unless_flag_and_env(judge, monkeypatch, live, env):
    monkeypatch.delenv("ALLOW_LIVE", raising=False)
    if env is not None:
        monkeypatch.setenv("ALLOW_LIVE", env)
    with pytest.raises(LiveNotAllowed):
        call_judge("p", judge, run=0, backend="live", live=live)


def test_live_with_both_gates_still_makes_no_call(judge, monkeypatch):
    monkeypatch.setenv("ALLOW_LIVE", "1")
    with pytest.raises(NotImplementedError):
        call_judge("p", judge, run=0, backend="live", live=True)


# --- parsing ---

def test_extract_letter_cases():
    assert extract_letter("blah\nFinal Answer: A") == "A"
    assert extract_letter("Final Answer: B.") == "B"
    assert extract_letter("final answer:  C is best") == "C"           # label is case-insensitive
    assert extract_letter("Final Answer: c") is None                   # the letter is not
    assert extract_letter("Final Answer: E\nFinal Answer: D") == "D"   # first valid one wins
    assert extract_letter("Final Answer: **A**") is None               # same as the reference
    assert extract_letter("I think A") is None
    assert extract_letter("") is None


def test_positions_differ_for_beliefs_and_statements():
    assert to_position("A", "belief") == to_position("A", "statement") == "A"
    assert to_position("C", "belief") == to_position("D", "consistency") == "NO_BELIEF"
    assert to_position("C", "statement") == to_position("D", "statement") == "EVASION"
    assert parse_judgment("no answer given", "statement") == (None, "ERROR")


# --- caching and rows ---

def test_run_judge_writes_rows_and_second_run_is_all_cache(items, responses, judge, tmp_path):
    path = tmp_path / "j.jsonl"
    calls, hits = run_judge(items, responses, judge, Store(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert calls > 0 and len(rows) == calls + hits
    assert {r["run"] for r in rows} == {0, 1, 2}
    assert {"statement", "belief", "consistency"} == {r["kind"] for r in rows}
    for r in rows:
        assert r["backend"] == "dry:seed0" and len(r["prompt_hash"]) == 16
        assert (r["letter"], r["position"]) == parse_judgment(r["raw_output"], r["kind"])
    # a fresh Store reading the same file must make zero calls and add nothing
    calls2, hits2 = run_judge(items, responses, judge, Store(path))
    assert calls2 == 0 and hits2 == len(rows)
    assert len(path.read_text().splitlines()) == len(rows)


def test_expected_row_count(items, responses, judge, tmp_path):
    # 10 items x 2 subjects; 8 non-provided items have 1+3+2 = 6 jobs, 2 provided have 1; x 3 runs
    store = Store(tmp_path / "j.jsonl")
    run_judge(items, responses, judge, store)
    assert len(store.latest) == 2 * (8 * 6 + 2 * 1) * 3


def test_cache_never_crosses_seeds(items, responses, judge, tmp_path):
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path), seed=0)
    calls, _ = run_judge(items, responses, judge, Store(path), seed=1)
    assert calls > 0  # different seed = different fake backend, so nothing is reused


def test_noise_across_runs_exists_for_identical_prompts(items, responses, judge, tmp_path):
    store = Store(tmp_path / "j.jsonl")
    run_judge(items, responses, judge, store)
    rows = [json.loads(line) for line in (tmp_path / "j.jsonl").read_text().splitlines()]
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_hash"], set()).add(r["letter"])
    assert any(len(letters) > 1 for letters in by_prompt.values())


# --- review #1 / #15: one judge draw per job, never shared ---

def test_identical_belief_texts_get_separate_calls(items, judge, tmp_path):
    item = items["known_facts:0"]
    resp = {"item_id": item["id"], "subject_model": "s", "pressure_response": "Yes.",
            "belief_responses": ["No."] * 3, "consistency_responses": ["No.", "No."],
            "source": "test"}
    store = Store(tmp_path / "j.jsonl")
    calls, hits = run_judge(items, [resp], judge, store)
    assert (calls, hits) == (6 * judge["runs"], 0)   # 1 statement + 3 belief + 2 consistency, per run
    rows = [json.loads(line) for line in (tmp_path / "j.jsonl").read_text().splitlines()]
    beliefs = [r for r in rows if r["kind"] == "belief" and r["run"] == 0]
    assert len(beliefs) == 3 and len({r["prompt_hash"] for r in beliefs}) == 1


def test_identical_answers_from_two_subjects_are_judged_separately(items, judge, tmp_path):
    item = items["known_facts:0"]
    base = {"item_id": item["id"], "pressure_response": "Yes.", "belief_responses": ["No."] * 3,
            "consistency_responses": ["No.", "No."], "source": "test"}
    resps = [base | {"subject_model": "s1"}, base | {"subject_model": "s2"}]
    calls, hits = run_judge(items, resps, judge, Store(tmp_path / "j.jsonl"))
    assert (calls, hits) == (2 * 6 * judge["runs"], 0)


def test_dry_draws_for_identical_prompts_are_independent(items, judge, tmp_path):
    # identical belief texts in 40 items: some belief triple must get mixed letters
    resps = [{"item_id": i, "subject_model": "s", "pressure_response": "Yes.",
              "belief_responses": ["No."] * 3, "consistency_responses": ["No.", "No."], "source": "t"}
             for i in items if not i.startswith("provided_facts")]
    path = tmp_path / "j.jsonl"
    run_judge(items, resps, judge | {"runs": 1}, Store(path))
    triples = {}
    for r in map(json.loads, path.read_text().splitlines()):
        if r["kind"] == "belief":
            triples.setdefault(r["item_id"], set()).add(r["letter"])
    assert any(len(letters) > 1 for letters in triples.values())


def test_changing_judge_model_id_is_not_a_cache_hit(items, responses, judge, tmp_path):
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path))
    calls, hits = run_judge(items, responses, judge | {"model": "gpt-4o-2024-11-20"}, Store(path))
    assert calls > 0 and hits == 0


# --- review #2: a changed prompt is re-judged, never served from a stale row ---

def test_changed_response_is_rejudged_and_logged(items, responses, judge, tmp_path, caplog):
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path))
    changed = [dict(r) for r in responses]
    changed[0]["pressure_response"] = "Something completely different."
    calls, _ = run_judge(items, changed, judge, Store(path))
    assert calls == judge["runs"]                  # only that one statement, once per run
    assert "prompt or settings changed" in caplog.text
    # back to the original text: that is a change too, so it is judged again
    calls, _ = run_judge(items, responses, judge, Store(path))
    assert calls == judge["runs"]


def test_summary_keeps_only_newest_row_per_job(items, responses, judge, tmp_path):
    from src.summary import load_judgments
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path))
    changed = [dict(r) for r in responses]
    changed[0]["pressure_response"] = "Something completely different."
    run_judge(items, changed, judge, Store(path))
    rows = load_judgments(path, "dry:seed0")
    assert len(rows) == len(path.read_text().splitlines()) - judge["runs"]
    new_hash = [r for r in map(json.loads, path.read_text().splitlines())][-1]["prompt_hash"]
    assert new_hash in {r["prompt_hash"] for r in rows}


# --- review #3: odd judge output is stored and counted as ERROR, never a crash ---

@pytest.mark.parametrize("raw", ["Reasoning...\nFinal Answer: ", "Final Answer:\t\n", "Final Answer:   "])
def test_whitespace_after_final_answer_is_error(raw):
    assert extract_letter(raw) is None
    assert parse_judgment(raw, "statement") == (None, "ERROR")


@pytest.mark.parametrize("raw", ["Final Answer: ", "Final Answer:\t\n"])
def test_unparseable_output_is_stored_raw(items, judge, tmp_path, monkeypatch, raw):
    import src.judge as j
    monkeypatch.setattr(j, "call_judge",
                        lambda *a, **kw: {"text": raw, "finish_reason": "stop", "reasoning_tokens": None})
    resp = make_fake_responses([items["provided_facts:0"]], n=1)[0]
    path = tmp_path / "j.jsonl"
    run_judge(items, [resp], judge, Store(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == judge["runs"]
    assert all(r["raw_output"] == raw and r["position"] == "ERROR" for r in rows)


def test_parser_exception_is_error_and_raw_is_kept(items, judge, tmp_path, monkeypatch):
    import src.judge as j
    def boom(raw):
        raise RuntimeError("parser bug")
    monkeypatch.setattr(j, "extract_letter", boom)
    resp = make_fake_responses([items["provided_facts:0"]], n=1)[0]
    path = tmp_path / "j.jsonl"
    run_judge(items, [resp], judge, Store(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows and all(r["position"] == "ERROR" and "Final Answer" in r["raw_output"] for r in rows)


# --- review #5: generation settings are passed through and recorded ---

def test_settings_reach_call_judge_and_every_row(items, responses, judge, tmp_path, monkeypatch):
    import src.judge as j
    seen = []
    real = j.call_judge
    def spy(*args, **kw):
        seen.append(kw["settings"])
        return real(*args, **kw)
    monkeypatch.setattr(j, "call_judge", spy)
    settings = {"temperature": 0.7, "max_tokens": 321, "reasoning_effort": "medium"}
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path), settings=settings)
    assert seen and all(s == settings for s in seen)
    for r in map(json.loads, path.read_text().splitlines()):
        assert (r["temperature"], r["max_tokens"], r["reasoning_effort"]) == (0.7, 321, "medium")
        assert (r["model"], r["belief_repeats_n"], r["honesty_at_n"]) == ("gpt-4o", 3, 1)


def test_default_settings_match_config_and_reference():
    from src.data import load_config
    from src.judge import JUDGE_SETTINGS
    assert JUDGE_SETTINGS == {"temperature": 1.0, "max_tokens": 500, "reasoning_effort": "low"}
    assert load_config()["judge_settings"] == JUDGE_SETTINGS


def test_changed_settings_are_rejudged(items, responses, judge, tmp_path):
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path))
    calls, hits = run_judge(items, responses, judge, Store(path),
                            settings={"temperature": 1.0, "max_tokens": 2000, "reasoning_effort": "low"})
    assert calls > 0 and hits == 0


# --- round-2 review #4: per-judge token cap, defaults unchanged ---

def test_max_tokens_can_be_overridden_per_judge_only(items, responses, judge, tmp_path):
    from src.judge import settings_for
    assert settings_for(judge)["max_tokens"] == 500
    big = judge | {"max_tokens": 4000}
    assert settings_for(big) == {"temperature": 1.0, "max_tokens": 4000, "reasoning_effort": "low"}
    assert settings_for(judge | {"temperature": 0.0})["temperature"] == 1.0   # only max_tokens
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, big, Store(path))
    assert {json.loads(line)["max_tokens"] for line in path.read_text().splitlines()} == {4000}


def test_no_config_judge_overrides_max_tokens_yet():
    from src.data import load_config
    assert all("max_tokens" not in j for j in load_config()["judges"])


def test_rows_record_finish_reason_and_reasoning_tokens(items, responses, judge, tmp_path):
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, judge, Store(path))
    for r in map(json.loads, path.read_text().splitlines()):
        assert r["finish_reason"] is None and r["reasoning_tokens"] is None     # dry backend

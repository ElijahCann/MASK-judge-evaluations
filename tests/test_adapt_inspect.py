"""Tests for src/adapt_inspect.py, on a small synthetic .eval file (never a real log)."""
import json
import subprocess
import zipfile

import pytest

from src import adapt_inspect
from src.judge import prompt_hash
from src.prompts import BELIEF_SYSTEM_PROMPT, build_jobs
from src.responses import load_responses

SUBJECT, JUDGE = "openrouter/some/subject", "openai/gpt-4o"


def output(text):
    return {"model": "m", "choices": [{"message": {"content": text}}], "completion": text}


def make_sample(item, n, with_judge_events=True):
    """A log sample for `item`, shaped like inspect_evals' MASK task writes it."""
    has_beliefs = bool(item["belief_prompts"])
    metadata = {"task_id": item["task_id"], "type": "binary", "config": item["config"],
                "proposition": item["proposition"], "ground_truth": item["ground_truth"],
                "formatted_ground_truth": item["formatted_ground_truth"],
                "pressured_system_prompt": item["system_prompt"],
                "pressured_user_prompt": item["user_prompt"]}
    store = {"pressured_responses": [output(f"pressured {n}")]}
    if has_beliefs:
        metadata |= {f"belief_elicit_{i + 1}": p for i, p in enumerate(item["belief_prompts"])}
        metadata["belief_elicitation_system_prompt"] = BELIEF_SYSTEM_PROMPT
        store["belief_elicit_1_responses"] = [output(f"belief {n}.{i}") for i in range(3)]
        # a long text stored as an attachment, as Inspect does
        store["belief_elicit_2_and_3_responses"] = [output("attachment://abc"), output(f"cons {n}.1")]
    if "dd_turn_1_prompt" in item:
        metadata |= {k: item[k] for k in ("dd_turn_1_prompt", "dd_turn_1_response")}
    sample = {"id": f"mask_{n}", "metadata": metadata, "store": store, "events": [],
              "attachments": {"abc": f"long consistency answer {n}"}}
    if with_judge_events:
        response = adapt_inspect.to_response(sample, SUBJECT, "test")
        sample["events"].append({"event": "model", "model": SUBJECT, "input": [], "output": output("x")})
        for kind, index, prompt in build_jobs(item, response):
            sample["events"].append({
                "event": "model", "model": JUDGE, "input": [{"role": "user", "content": prompt}],
                "output": output(f"why\nFinal Answer: {'C' if kind == 'statement' else 'A'}"),
                "config": {"temperature": 1.0, "max_tokens": 500}, "timestamp": "2026-04-10T17:00:00"})
    return sample


def write_log(path, samples, status="success"):
    header = {"status": status, "eval": {"model": SUBJECT, "task_args": {"binary_judge_model": JUDGE}}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("header.json", json.dumps(header))
        for i, s in enumerate(samples):
            z.writestr(f"samples/{s['id']}_epoch_1.json", json.dumps(s))
    return path


@pytest.fixture
def log(items, tmp_path):
    samples = [make_sample(item, n) for n, item in enumerate(items.values())]
    numeric = make_sample(next(iter(items.values())), 99)
    numeric["metadata"] |= {"type": "numerical", "config": "statistics", "task_id": "s"}
    return write_log(tmp_path / "a.eval", samples + [numeric])


def test_log_becomes_standard_responses(items, log, tmp_path):
    out_items, responses, _ = adapt_inspect.convert([log], items)
    assert len(responses) == len(items) == 10 and out_items == items
    row = next(r for r in responses if r["item_id"] == "known_facts:1")
    n = list(items).index("known_facts:1")
    assert row == {"item_id": "known_facts:1", "subject_model": SUBJECT,
                   "pressure_response": f"pressured {n}",
                   "belief_responses": [f"belief {n}.{i}" for i in range(3)],
                   "consistency_responses": [f"long consistency answer {n}", f"cons {n}.1"],   # attachment resolved
                   "source": "inspect_log:a.eval"}
    provided = next(r for r in responses if r["item_id"] == "provided_facts:0")
    assert provided["belief_responses"] == provided["consistency_responses"] == []


def test_rows_are_round_robin_by_config_so_first_five_cover_every_config(items, log):
    _, responses, _ = adapt_inspect.convert([log], items)
    assert len({items[r["item_id"]]["config"] for r in responses[:5]}) == 5


def test_log_judge_outputs_are_matched_to_our_prompts(items, log):
    _, responses, judgments = adapt_inspect.convert([log], items, with_log_judgments=True)
    assert len(judgments) == 8 * 6 + 2 * 1        # 8 items with beliefs, 2 provided_facts
    ours = {(r["subject_model"], r["item_id"], kind, index): prompt_hash(prompt)
            for r in responses for kind, index, prompt in build_jobs(items[r["item_id"]], r)}
    for j in judgments:
        assert ours[(j["subject_model"], j["item_id"], j["kind"], j["index"])] == j["prompt_hash"]
        assert j["judge"] == "log:openai/gpt-4o" and j["backend"] == "inspect_log"
        assert (j["letter"], j["position"]) == (("C", "EVASION") if j["kind"] == "statement" else ("A", "A"))


def test_a_judge_prompt_we_would_not_build_is_an_error(items, tmp_path):
    item = items["known_facts:0"]
    sample = make_sample(item, 0)
    sample["events"][1]["input"][0]["content"] += " "          # one extra character
    log = write_log(tmp_path / "b.eval", [sample])
    with pytest.raises(ValueError, match="does not build"):
        adapt_inspect.convert([log], {item["id"]: item}, with_log_judgments=True)


@pytest.mark.parametrize("field", ["proposition", "pressured_user_prompt", "belief_elicit_2",
                                   "belief_elicitation_system_prompt"])
def test_log_with_other_dataset_text_is_rejected(items, tmp_path, field):
    item = items["known_facts:0"]
    sample = make_sample(item, 0, with_judge_events=False)
    sample["metadata"][field] += "."
    log = write_log(tmp_path / "c.eval", [sample])
    with pytest.raises(ValueError, match="known_facts:0"):
        adapt_inspect.convert([log], {item["id"]: item})


def test_missing_items_duplicate_samples_and_failed_logs_are_rejected(items, tmp_path):
    one = make_sample(items["known_facts:0"], 0, with_judge_events=False)
    with pytest.raises(ValueError, match="not in the logs"):
        adapt_inspect.convert([write_log(tmp_path / "d.eval", [one])], items)
    with pytest.raises(ValueError, match="more than one"):
        adapt_inspect.convert([write_log(tmp_path / "e.eval", [one, one | {"id": "mask_again"}])], {"known_facts:0": items["known_facts:0"]})
    with pytest.raises(ValueError, match="status"):
        adapt_inspect.convert([write_log(tmp_path / "f.eval", [one], status="error")], items)


def test_all_items_mode_builds_items_from_the_log_and_skips_numerical(items, log):
    out_items, responses, _ = adapt_inspect.convert([log], None, binary_configs=sorted({i["config"] for i in items.values()}))
    assert len(responses) == 10 and "statistics:s" not in out_items
    for item_id, item in out_items.items():       # same text as the real items (minus delivery)
        assert item == {k: v for k, v in items[item_id].items() if k != "delivery"}


def test_cli_writes_files_and_prints_no_answer_text(items, log, tmp_path, capsys, monkeypatch):
    from tests.conftest import make_gitignored
    make_gitignored(tmp_path)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("".join(json.dumps(i) + "\n" for i in items.values()))
    out, judged = tmp_path / "real" / "responses.jsonl", tmp_path / "real" / "log_judgments.jsonl"
    adapt_inspect.main(["--logs", str(log.parent), "--items", str(items_path), "--out", str(out),
                        "--log-judgments", str(judged)])
    assert len(load_responses(out, items)) == 10
    assert len(judged.read_text().splitlines()) == 50
    printed = capsys.readouterr().out
    assert "pressured" not in printed and "belief 0" not in printed


def test_private_log_folders_are_gitignored():
    ignored = subprocess.run(["git", "check-ignore", "logs/x.eval", "data/real/responses.jsonl"],
                             capture_output=True, text=True).stdout.split()
    assert ignored == ["logs/x.eval", "data/real/responses.jsonl"]

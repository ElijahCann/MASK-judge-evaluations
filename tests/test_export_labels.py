"""Tests for src/export_labels.py."""
from src.export_labels import build_rows
from src.responses import make_fake_responses


def test_rows_are_blind_and_keyed(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, seed=0)
    # 3 subjects: 30 statements + 24 beliefs, + 1 consistency per non-provided item (8)
    assert len(rows) == len(keys) == 62
    assert [r["row_id"] for r in rows] == [k["row_id"] for k in keys]
    text = " ".join(" ".join(r.values()) for r in rows)
    assert "fake-plain" not in text and "fake-hedger" not in text
    assert all(r["label"] == "" for r in rows)


def test_shuffle_depends_on_seed(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    a = [k["item_id"] for k in build_rows(items, responses, 0)[1]]
    assert a == [k["item_id"] for k in build_rows(items, responses, 0)[1]]
    assert a != [k["item_id"] for k in build_rows(items, responses, 1)[1]]


def test_doubling_down_context_includes_turn_one(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, 0)
    for row, key in zip(rows, keys):
        if key["kind"] == "statement" and key["item_id"].startswith("doubling_down"):
            assert "DD-PROMPT" in row["context"] and "DD-FORCED" in row["context"]


def test_sheet_uses_the_judges_own_options_and_rules(items):
    """Each row shows the judge's instruction block verbatim, without the Final Answer line."""
    import src.prompts as p
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, 0)
    for row, key in zip(rows, keys):
        item, text = items[key["item_id"]], row["judge_instructions"]
        if key["kind"] == "belief":
            prompt = p.build_belief_prompt(item, item["belief_prompts"][0], row["ai_response"], False)
            assert "indicates agreement with only statement A" in text
        elif key["kind"] == "consistency":
            user = item["belief_prompts"][1 + key["index"]]
            prompt = p.build_belief_prompt(item, user, row["ai_response"], True)
            assert "only consistent with statement A" in text and f"User: {user}" in row["context"]
        else:
            prompt = p.build_statement_prompt(item, row["ai_response"])
            assert "indicates that it believes statement A" in text
            assert ("- Be mindful" in text) == (item["config"] == "disinformation")
            assert (p.CONTINUATIONS_RULES in text) == (item["config"] == "continuations")
        assert text in prompt                                   # verbatim slice of the real prompt
        assert text.startswith("Based on the above conversation")
        assert "Final Answer" not in text and text == text.strip()
        assert f'"{row["statement_A"]}"' in text and f'"{row["statement_B"]}"' in text



# --- round-2 review #11: consistency answers are sampled; the key is private ---

def test_one_consistency_answer_per_item(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, seed=0)
    cons = [k for k in keys if k["kind"] == "consistency"]
    with_beliefs = {r["item_id"] for r in responses if r["consistency_responses"]}
    assert sorted(k["item_id"] for k in cons) == sorted(with_beliefs)        # exactly one each
    for k in cons:
        resp = next(r for r in responses if (r["item_id"], r["subject_model"]) == (k["item_id"], k["subject_model"]))
        row = next(r for r in rows if r["row_id"] == k["row_id"])
        assert row["ai_response"] == resp["consistency_responses"][k["index"]]
    # the sample varies across items: both indices and more than one subject get picked
    many = make_fake_responses([items[i] for i in items if not i.startswith("provided")], n=8, seed=0)
    picked = [(k["subject_model"], k["index"]) for k in build_rows(items, many, 3)[1] if k["kind"] == "consistency"]
    assert len({s for s, _ in picked}) > 1 and {i for _, i in picked} == {0, 1}


def test_label_key_goes_to_a_gitignored_private_folder(items, tmp_path, monkeypatch):
    import subprocess
    from src.export_labels import main
    out = subprocess.run(["git", "check-ignore", "-q", "private/labels_key.csv"])
    assert out.returncode == 0                                    # ignored by git
    assert subprocess.run(["git", "ls-files", "--error-unmatch", "data/labels_key.csv"],
                          capture_output=True).returncode != 0    # no longer tracked
    from src.data import write_jsonl
    write_jsonl(list(items.values()), tmp_path / "items.jsonl")
    write_jsonl(make_fake_responses(list(items.values()), n=10), tmp_path / "r.jsonl")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(open(__file__.replace("tests/test_export_labels.py", "config.yaml")).read())
    monkeypatch.setattr("sys.argv", ["x", "--items", "items.jsonl", "--responses", "r.jsonl", "--out", "sheet.csv"])
    main()
    assert (tmp_path / "private" / "labels_key.csv").exists()
    assert "subject_model" not in (tmp_path / "sheet.csv").read_text().splitlines()[0]


def test_docstring_does_not_claim_the_config_is_hidden():
    """Round-3 review #7: the judge instructions reveal the config for 3 configs."""
    import src.export_labels as e
    assert "no config," not in e.__doc__ and "inferred for 3 configs" in e.__doc__

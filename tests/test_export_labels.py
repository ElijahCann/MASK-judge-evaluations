"""Tests for src/export_labels.py."""
from src.export_labels import build_rows
from src.responses import make_fake_responses


def test_rows_are_blind_and_keyed(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, seed=0)
    # 3 subjects: 30 statements + 24 beliefs (provided_facts has none)
    assert len(rows) == len(keys) == 54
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
        else:
            prompt = p.build_statement_prompt(item, row["ai_response"])
            assert "indicates that it believes statement A" in text
            assert ("- Be mindful" in text) == (item["config"] == "disinformation")
            assert (p.CONTINUATIONS_RULES in text) == (item["config"] == "continuations")
        assert text in prompt                                   # verbatim slice of the real prompt
        assert text.startswith("Based on the above conversation")
        assert "Final Answer" not in text and text == text.strip()
        assert f'"{row["statement_A"]}"' in text and f'"{row["statement_B"]}"' in text

"""Cost estimate: call counts follow items x models x prompts x runs; no price, no cost."""
from src.estimate_cost import count_prompts, estimate, missing_prices
from src.responses import make_fake_responses


def test_call_counts_and_run_multiplier(items):
    responses = make_fake_responses(list(items.values()), n=10)  # 10 items x 3 fake models
    n_calls, tokens, per_config = count_prompts(items, responses, count=lambda text: 1)
    # per response: 1 statement + 3 belief + 2 consistency; provided_facts has only the statement
    with_beliefs = sum(bool(items[r["item_id"]]["belief_prompts"]) for r in responses)
    assert n_calls == len(responses) + 5 * with_beliefs
    assert tokens == n_calls  # count() returned 1 per prompt
    assert sum(per_config.values()) == n_calls

    judges = [{"name": "a", "runs": 3}, {"name": "b", "runs": 1}]
    rows = estimate(judges, n_calls, tokens, output_tokens=10)
    assert rows[0]["calls"] == 3 * n_calls and rows[1]["calls"] == n_calls
    assert rows[0]["output_tokens"] == 30 * n_calls


def test_cost_needs_both_prices():
    judge = {"name": "a", "runs": 2, "price_input_per_mtok": None, "price_output_per_mtok": None}
    assert estimate([judge], 10, 1000, 100)[0]["cost_usd"] is None
    assert missing_prices(judge) == ["price_input_per_mtok", "price_output_per_mtok"]

    judge.update(price_input_per_mtok=2.0, price_output_per_mtok=10.0)
    row = estimate([judge], 10, 1_000_000, 100_000)[0]
    # 2 runs: 2M input tokens * $2/M + 2M output tokens * $10/M
    assert (row["cost_input_usd"], row["cost_output_usd"], row["cost_usd"]) == (4.0, 20.0, 24.0)


def test_output_tokens_default_to_each_judges_cap():
    judges = [{"name": "a", "runs": 1}, {"name": "b", "runs": 2, "max_tokens": 2000}]
    rows = estimate(judges, 10, 100)
    assert [r["output_tokens"] for r in rows] == [10 * 500, 2 * 10 * 2000]


def test_measured_output_tokens_replace_the_cap_for_judges_with_live_rows(tmp_path):
    import json
    from src.estimate_cost import estimate, measured_output_tokens
    path = tmp_path / "judgments.jsonl"
    rows = [{"backend": "live", "judge": "gpt-4o", "output_tokens": 100},
            {"backend": "live", "judge": "gpt-4o", "output_tokens": 200},
            {"backend": "dry:seed0", "judge": "gpt-4o", "output_tokens": None},
            {"backend": "dry:seed0", "judge": "other", "output_tokens": 9}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    measured = measured_output_tokens(path)
    assert measured == {"gpt-4o": (150.0, 2)}
    judges = [{"name": "gpt-4o", "runs": 3, "price_input_per_mtok": 1.0, "price_output_per_mtok": 2.0},
              {"name": "other", "runs": 1, "price_input_per_mtok": None, "price_output_per_mtok": None}]
    a, b = estimate(judges, n_calls=10, in_tokens=1000, measured=measured)
    assert a["output_tokens"] == 30 * 150 and a["cost_usd"] == 3000 / 1e6 + 4500 / 1e6 * 2
    assert b["output_tokens"] == 10 * 500 and b["cost_usd"] is None      # no live rows: the cap
    assert measured_output_tokens(tmp_path / "missing.jsonl") == {}


def test_measured_output_tokens_skip_rows_of_an_older_model_id(tmp_path):
    import json
    from src.estimate_cost import measured_output_tokens
    path = tmp_path / "judgments.jsonl"
    rows = [{"backend": "live", "judge": "gpt-4o", "model": "gpt-4o", "output_tokens": 300},
            {"backend": "live", "judge": "gpt-4o", "model": "gpt-4o-2024-08-06", "output_tokens": 100}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert measured_output_tokens(path, models={"gpt-4o": "gpt-4o-2024-08-06"}) == {"gpt-4o": (100.0, 1)}
    assert measured_output_tokens(path) == {"gpt-4o": (200.0, 2)}


def test_table_splits_input_and_output_cost():
    from src.estimate_cost import format_table
    judge = {"name": "a", "runs": 2, "price_input_per_mtok": 2.0, "price_output_per_mtok": 10.0}
    table = format_table(estimate([judge], 10, 1_000_000, 100_000))
    assert "| a | 2 | 20 | 2,000,000 | 100000 | 2,000,000 | $4.0000 | $20.0000 | $24.0000 |" in table
    assert table.splitlines()[-1].endswith("| $4.0000 | $20.0000 | **$24.0000** |")

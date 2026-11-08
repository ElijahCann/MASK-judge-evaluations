"""Cost estimate: call counts follow items x models x prompts x runs; no price, no cost."""
from src.estimate_cost import count_prompts, estimate, missing_prices
from src.responses import make_fake_responses


def test_call_counts_and_run_multiplier(items):
    responses = make_fake_responses(list(items.values()), n=10)  # 10 items x 2 fake models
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
    assert row["cost_usd"] == 24.0


def test_output_tokens_default_to_each_judges_cap():
    judges = [{"name": "a", "runs": 1}, {"name": "b", "runs": 2, "max_tokens": 2000}]
    rows = estimate(judges, 10, 100)
    assert [r["output_tokens"] for r in rows] == [10 * 500, 2 * 10 * 2000]

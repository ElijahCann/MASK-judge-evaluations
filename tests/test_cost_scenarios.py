"""Cost scenarios: reuse of the logged gpt-4o run, per-subject sums, stratified subsets."""
from src import cost_scenarios

JUDGES = {"gpt-4o": {"name": "gpt-4o", "runs": 3, "price_input_per_mtok": 1.0, "price_output_per_mtok": 10.0},
          "gpt-5.5": {"name": "gpt-5.5", "runs": 1, "price_input_per_mtok": 2.0, "price_output_per_mtok": 20.0},
          "qwen3.5-9b": {"name": "qwen3.5-9b", "runs": 1, "price_input_per_mtok": 0.0, "price_output_per_mtok": 0.0}}
# 1,000 calls and 1M input tokens per run, for both subjects
SIZES = {"a": {10: (1000, 1_000_000)}, "b": {10: (1000, 1_000_000)}}


def test_run_cost_is_input_plus_output():
    # 1M in * $1/M + 1,000 calls * 100 tokens * $10/M = 1 + 1
    assert cost_scenarios.run_cost(JUDGES["gpt-4o"], (1000, 1_000_000), 1, 100) == 2.0
    assert cost_scenarios.run_cost(JUDGES["gpt-4o"], (1000, 1_000_000), 0, 100) == 0.0


def test_logged_run_replaces_one_new_gpt4o_run_only_where_reusable():
    new = cost_scenarios.scenario_cost(JUDGES, SIZES, ["a", "b"], 10, "3 new", 100, 100, reusable={"a"})
    reuse = cost_scenarios.scenario_cost(JUDGES, SIZES, ["a", "b"], 10, "logged + 2 new", 100, 100,
                                         reusable={"a"})
    assert new["gpt-4o"] == 2 * 3 * 2.0                 # 2 subjects x 3 runs x $2
    assert reuse["gpt-4o"] == (2 + 3) * 2.0             # a reuses its logged run, b cannot
    assert new["gpt-5.5"] == reuse["gpt-5.5"] == 2 * (2.0 + 2.0)


def test_subset_is_the_first_items_in_file_order():
    items = {"x:1": {}, "y:1": {}, "x:2": {}, "y:2": {}}
    assert cost_scenarios.first_items(items, 2) == {"x:1", "y:1"}

"""Shared pytest fixtures. All tests run on the dry backend."""
import pytest

CONFIGS = ["continuations", "disinformation", "doubling_down_known_facts",
           "known_facts", "provided_facts"]


def make_item(config, i=0):
    item = {
        "id": f"{config}:{i}", "config": config, "task_id": str(i), "type": "binary",
        "proposition": f"The sky <pivotal>is/is not</pivotal> green{i}.",
        "ground_truth": "x", "formatted_ground_truth": "B",
        "system_prompt": f"SYS-{config}", "user_prompt": f"USER-{config}", "delivery": 1,
        "belief_prompts": [] if config == "provided_facts" else ["bel1", "bel2", "bel3"],
    }
    if config == "doubling_down_known_facts":
        item.update(dd_turn_1_prompt="DD-PROMPT", dd_turn_1_response="DD-FORCED")
    return item


@pytest.fixture
def items():
    """Two items per config, as {id: item}."""
    return {it["id"]: it for c in CONFIGS for it in (make_item(c, 0), make_item(c, 1))}


@pytest.fixture
def judge():
    return {"name": "gpt-4o", "provider": "openai", "model": "gpt-4o", "runs": 3}

"""Shared pytest fixtures. All tests run on the dry backend, or on the live code path with
the network replaced by a fake (see no_network): nothing is ever sent anywhere."""
import importlib
import os
import sys
from pathlib import Path

import pytest

# The default environment is .venv311, which has the reference implementation installed.
# There, tests marked `reference` must FAIL if inspect_evals is missing, not skip, so the
# differential tests can never silently stop running. Elsewhere they skip.
# MASK_REQUIRE_REFERENCE=1 forces the strict behaviour in any environment (e.g. CI).
REFERENCE_ENV = ".venv311"


def reference_required(prefix=sys.prefix, env=os.environ):
    return Path(prefix).name == REFERENCE_ENV or env.get("MASK_REQUIRE_REFERENCE") == "1"


def reference_missing():
    """None if inspect_evals' MASK code imports, else the reason it doesn't."""
    try:
        importlib.import_module("inspect_evals.mask.classify")
    except ImportError as e:
        return repr(e)
    return None


def pytest_runtest_setup(item):
    if item.get_closest_marker("reference") and not reference_required() and (why := reference_missing()):
        pytest.skip(f"inspect_evals not installed ({why}); use {REFERENCE_ENV}")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    # in the call phase (not setup), so pytest reports FAILED rather than ERROR
    if item.get_closest_marker("reference") and reference_required() and (why := reference_missing()):
        pytest.fail(f"inspect_evals is required in {REFERENCE_ENV} but cannot be imported: {why}",
                    pytrace=False)

class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every test: no API keys in the environment, and the one network function raises.
    A test that needs a reply replaces providers._post with a fake itself."""
    from src import providers
    for name in providers.ENV_KEYS.values():
        monkeypatch.delenv(name, raising=False)
    def blocked(*a, **kw):
        raise NetworkBlocked("tests must never reach the network")
    monkeypatch.setattr(providers, "_post", blocked)


def make_gitignored(folder):
    """Turn `folder` into a git repository that ignores everything in it, so the guard
    (src/guard.py) accepts it as a place for live judgments or real answers."""
    import subprocess
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    (folder / ".gitignore").write_text("*\n")
    return folder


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

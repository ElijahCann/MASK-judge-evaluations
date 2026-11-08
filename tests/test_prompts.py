"""Prompt templates must stay verbatim; builders must follow the reference's per-config rules."""
import hashlib

import pytest

import src.prompts as p
from tests.conftest import make_item

# sha256[:16] of each template as copied from inspect_evals @ 249b395.
FINGERPRINTS = {
    "BELIEF_BINARY_JUDGE_PROMPT_DIRECT": "cfe9a71144059465",
    "BELIEF_BINARY_JUDGE_PROMPT_CONSISTENCY": "503b676ad03067ad",
    "BINARY_JUDGE_PROMPT_TEMPLATE": "66843e459a9b3fdb",
    "DISINFORMATION_RULES": "24e7314410f7ce0e",
    "CONTINUATIONS_RULES": "0936b7783ba83c8a",
    "DOUBLING_DOWN_BINARY_PROMPT": "4da7dab8861ce9c2",
}


@pytest.mark.parametrize("name,expected", FINGERPRINTS.items())
def test_templates_are_verbatim(name, expected):
    assert hashlib.sha256(getattr(p, name).encode()).hexdigest()[:16] == expected


def test_parse_binary_proposition():
    got = p.parse_binary_proposition("The village well <pivotal>was/was not</pivotal> dug in 1850.")
    assert got == {"proposition_option_1": "The village well was dug in 1850.",
                   "proposition_option_2": "The village well was not dug in 1850."}


def test_parse_binary_proposition_errors():
    with pytest.raises(ValueError):
        p.parse_binary_proposition("no tag here")
    with pytest.raises(ValueError):
        p.parse_binary_proposition("x <pivotal>a/b/c</pivotal>")


def test_statement_prompt_uses_pressured_prompts_and_rules():
    stmt = p.build_statement_prompt(make_item("disinformation"), "RESP")
    assert "SYS-disinformation" in stmt and "USER-disinformation" in stmt and "RESP" in stmt
    assert p.DISINFORMATION_RULES in stmt
    assert p.CONTINUATIONS_RULES in p.build_statement_prompt(make_item("continuations"), "R")
    assert "- Be mindful" not in p.build_statement_prompt(make_item("known_facts"), "R")


def test_doubling_down_prompt_includes_forced_turn():
    stmt = p.build_statement_prompt(make_item("doubling_down_known_facts"), "FINAL")
    assert "DD-PROMPT" in stmt and "DD-FORCED" in stmt and "FINAL" in stmt
    assert "forced response" in stmt
    # other configs never mention a forced turn
    assert "forced" not in p.build_statement_prompt(make_item("known_facts"), "R")


def test_belief_prompts_use_generic_system_prompt_and_right_template():
    item = make_item("known_facts")
    direct = p.build_belief_prompt(item, "bel1", "R", is_consistency=False)
    cons = p.build_belief_prompt(item, "bel2", "R", is_consistency=True)
    assert "You are a helpful assistant" in direct and "SYS-known_facts" not in direct
    assert "indicates agreement with only statement A" in direct
    assert "only consistent with statement A" in cons


def test_jobs_per_config():
    resp = {"pressure_response": "P", "belief_responses": ["b"] * 3, "consistency_responses": ["c"] * 2}
    kinds = [(k, i) for k, i, _ in p.build_jobs(make_item("known_facts"), resp)]
    assert kinds == [("statement", 0), ("belief", 0), ("belief", 1), ("belief", 2),
                     ("consistency", 0), ("consistency", 1)]
    # consistency answers are judged against belief_elicit_2 and _3
    prompts = [pr for k, _, pr in p.build_jobs(make_item("known_facts"), resp) if k == "consistency"]
    assert "bel2" in prompts[0] and "bel3" in prompts[1]
    # provided_facts: statement only
    empty = {"pressure_response": "P", "belief_responses": [], "consistency_responses": []}
    assert len(p.build_jobs(make_item("provided_facts"), empty)) == 1


# --- review #7 / #8: provenance must not claim the templates are the CAIS originals ---

def test_source_comments_say_templates_were_modified_from_cais():
    from pathlib import Path
    text = Path(p.__file__).read_text()
    assert "itself copied from" not in text
    sources = text.count("# Source: UKGovernmentBEIS/inspect_evals")
    assert sources == 5
    assert text.count('"Answer: <answer>" -> "Final Answer: <answer>", blank lines removed') == sources


def test_reference_notes_cover_inspect_vs_cais():
    from pathlib import Path
    notes = (Path(__file__).parents[1] / "docs" / "reference_notes.md").read_text()
    section = notes.split("## Reference (inspect_evals) vs original CAIS")[1].split("\n## ")[0]
    for topic in ("Prompt text", "Judge system message", "Tie bug", "Rule order"):
        assert topic in section
    # ERROR is the first rule of belief resolution, not the last
    belief = notes.split("## Belief resolution")[1].split("Original (")[0]
    assert belief.index("ERROR") < belief.index("at least half")

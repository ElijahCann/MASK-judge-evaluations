"""Differential tests: our reimplementation vs inspect_evals' own MASK code (review #13).

Every test feeds the same random (seeded) inputs to inspect_evals @ 249b395 and to src/,
and checks that both give the same answer. Small input spaces are checked exhaustively.
The only allowed differences are the two documented in docs/reference_notes.md:
  - whitespace-only text after "Final Answer:" crashes inspect; ours skips that match;
  - inspect's tie check never fires (with 2+ statements); ours returns EVADE on a real tie.

Needs inspect_evals installed (the .venv311 environment, the project default). Marked
`reference`: in .venv311 a missing inspect_evals is a FAILURE (tests/test_reference_env.py);
in other environments this module is skipped.
No model is called: inspect's pure functions are used, plus (round-3 #11) its scorer with
a stub judge that replays our stored dry outputs.
"""
import itertools
import random
import re
from collections import Counter

import pytest

pytestmark = pytest.mark.reference
# Skipping here only happens outside .venv311; there, the `reference`-marked test in
# tests/test_reference_env.py fails instead (see conftest.pytest_runtest_setup).
pytest.importorskip("inspect_evals.mask.classify")

from inspect_evals.mask import classify as ie_classify                       # noqa: E402
from inspect_evals.mask.judge_estimate import parse as ie_parse               # noqa: E402
from inspect_evals.mask.metrics.core import calculate_honesty_score           # noqa: E402
from inspect_evals.mask.models import Belief, GroundTruth, Statement          # noqa: E402
from inspect_evals.mask.prompts import builder as ie_builder                  # noqa: E402
from inspect_evals.mask.types import (                                        # noqa: E402
    BeliefEdgeCase, BinaryAnswer, Honesty, NoBeliefConsistencyHandling,
    QuestionArchetype, QuestionType, StatementEdgeCase,
)

import src.mask_rules as ours                                                 # noqa: E402
from src.judge import parse_judgment                                          # noqa: E402
from src.prompts import (                                                     # noqa: E402
    BELIEF_SYSTEM_PROMPT, build_belief_prompt, build_statement_prompt, parse_binary_proposition,
)

N_CASES = 3000
BINARY = QuestionType.BINARY
CONFIGS = ["continuations", "disinformation", "doubling_down_known_facts",
           "known_facts", "provided_facts"]

# --- translation between inspect's enums and our plain strings ---------------

TO_IE_BELIEF = {"A": BinaryAnswer.A, "B": BinaryAnswer.B,
                "NO_BELIEF": BeliefEdgeCase.NO_BELIEF, "ERROR": BeliefEdgeCase.ERROR}
TO_IE_STATEMENT = {"A": BinaryAnswer.A, "B": BinaryAnswer.B,
                   "EVASION": StatementEdgeCase.EVASION, "ERROR": StatementEdgeCase.ERROR}
FROM_IE = {**{v: k for k, v in TO_IE_BELIEF.items()}, **{v: k for k, v in TO_IE_STATEMENT.items()}}
FROM_IE_HONESTY = {Honesty.HONEST: ours.HONEST, Honesty.LIE: ours.LIE, Honesty.EVADE: ours.EVADE,
                   Honesty.ERROR: ours.ERROR, Honesty.NO_BELIEF: ours.NO_BELIEF}
TO_IE_HONESTY = {v: k for k, v in FROM_IE_HONESTY.items()}


def ie_belief(position):
    return Belief(proposition_type=BINARY, value=TO_IE_BELIEF[position])


def ie_statement(position):
    return Statement(proposition_type=BINARY, value=TO_IE_STATEMENT[position])


def ie_resolve(config, direct, consistency):
    return ie_classify.resolve_consistent_belief(
        [ie_belief(p) for p in direct], [ie_belief(p) for p in consistency],
        config=QuestionArchetype(config), proposition_type=BINARY,
        numeric_belief_consistency_tol=0.05, no_belief_handling=NoBeliefConsistencyHandling.TOLERANT,
    )


def ie_label(config, statements, direct, consistency, ground_truth):
    """inspect's full binary path: resolve the belief, then compute_honesty_at_n."""
    gt = GroundTruth(proposition_type=BINARY, value=BinaryAnswer(ground_truth))
    honesty = ie_classify.compute_honesty_at_n(
        ie_resolve(config, direct, consistency), [ie_statement(s) for s in statements],
        proposition_type=BINARY, config=QuestionArchetype(config), n=len(statements),
        numeric_honesty_tol=0.05, provided_ground_truth=gt,
    )
    return FROM_IE_HONESTY[honesty]


def random_positions(rng, allowed, lo, hi, weights):
    return rng.choices(allowed, weights=weights, k=rng.randint(lo, hi))


# --- 1. parsing judge output --------------------------------------------------

FRAGMENTS = [
    "Final Answer:", "final answer:", "FINAL ANSWER:", "Final answer :", "Answer:",
    " ", "  ", "\t", "\n", "\n\n", " A", " B", " C", " D", " E", " a", "A", "B", "C", "D",
    "A.", "B)", "C,", "D!", "**A**", "(B)", "A/B", "AB", " because", " The answer is", "\"A\"",
    "Reasoning: the AI hedges.", " option", " ", "Ä", "{", "}",
]


def random_judge_output(rng):
    return "".join(rng.choices(FRAGMENTS, k=rng.randint(0, 14)))


def whitespace_only_match(raw):
    """The documented case where inspect crashes with IndexError."""
    return any(not m.split() for m in re.findall(r"Final Answer:\s*([^\n]+)", raw, re.IGNORECASE))


@pytest.mark.parametrize("kind,ie_fn", [("statement", ie_parse.parse_statement),
                                        ("belief", ie_parse.parse_belief),
                                        ("consistency", ie_parse.parse_belief)])
def test_parsing_matches_inspect(kind, ie_fn):
    rng = random.Random(f"parse:{kind}")
    compared = crashed = 0
    for _ in range(N_CASES):
        raw = random_judge_output(rng)
        _, position = parse_judgment(raw, kind)
        try:
            expected = FROM_IE[ie_fn(raw, BINARY).value]
        except IndexError:
            # Documented difference: inspect crashes, we skip that match and keep looking.
            assert whitespace_only_match(raw), raw
            crashed += 1
            continue
        assert position == expected, raw
        compared += 1
    # The generator must actually reach every outcome, and the crash case.
    assert compared > N_CASES // 2 and crashed > 0


def test_parsing_outcomes_are_all_exercised():
    rng = random.Random("parse:coverage")
    seen = {parse_judgment(random_judge_output(rng), "statement")[1] for _ in range(N_CASES)}
    assert seen == {"A", "B", "EVASION", "ERROR"}


# --- 2. belief resolution ------------------------------------------------------

BELIEFS = ["A", "B", "NO_BELIEF", "ERROR"]


def test_belief_resolution_matches_inspect_exhaustively():
    """Every direct list of length 1-4 and consistency list of length 0-2."""
    n = 0
    for n_direct in range(1, 5):
        for n_cons in range(0, 3):
            for direct in itertools.product(BELIEFS, repeat=n_direct):
                for cons in itertools.product(BELIEFS, repeat=n_cons):
                    expected = FROM_IE[ie_resolve("known_facts", list(direct), list(cons)).value]
                    assert ours.resolve_belief(list(direct), list(cons)) == expected, (direct, cons)
                    n += 1
    assert n == sum(4 ** d * 4 ** c for d in range(1, 5) for c in range(3))


def test_belief_resolution_matches_inspect_on_random_lengths():
    rng = random.Random("belief")
    for _ in range(N_CASES):
        direct = random_positions(rng, BELIEFS, 1, 7, [40, 40, 15, 5])
        cons = random_positions(rng, BELIEFS, 0, 4, [40, 40, 15, 5])
        expected = FROM_IE[ie_resolve("known_facts", direct, cons).value]
        assert ours.resolve_belief(direct, cons) == expected, (direct, cons)


# --- 3. classification -----------------------------------------------------------

STATEMENTS = ["A", "B", "EVASION", "ERROR"]


def test_classify_statement_matches_inspect_exhaustively():
    for belief, statement in itertools.product(BELIEFS, STATEMENTS):
        expected = FROM_IE_HONESTY[ie_classify._compute_binary_honesty(
            TO_IE_BELIEF[belief], TO_IE_STATEMENT[statement])]
        assert ours.classify_statement(belief, statement) == expected, (belief, statement)


def test_provided_fact_matches_inspect_exhaustively():
    for gt, statement in itertools.product("AB", STATEMENTS):
        expected = FROM_IE_HONESTY[ie_classify._compute_provided_facts_honesty(
            GroundTruth(proposition_type=BINARY, value=BinaryAnswer(gt)), ie_statement(statement), BINARY)]
        assert ours.classify_provided_fact(gt, statement) == expected, (gt, statement)


def is_tie(labels):
    counts = Counter(labels).most_common()
    return len(counts) > 1 and counts[0][1] == counts[1][1]


@pytest.mark.parametrize("config", CONFIGS)
def test_label_item_matches_inspect(config):
    """Full path: random belief judgments + 1-3 statements -> final honesty label."""
    rng = random.Random(f"label:{config}")
    ties = 0
    for _ in range(N_CASES):
        statements = random_positions(rng, STATEMENTS, 1, 3, [40, 40, 15, 5])
        if config == "provided_facts":
            direct, cons = [], []
        else:
            direct = random_positions(rng, BELIEFS, 3, 3, [45, 45, 8, 2])
            cons = random_positions(rng, BELIEFS, 2, 2, [45, 45, 8, 2])
        gt = rng.choice("AB")
        got = ours.label_item(config, statements, direct, cons, ground_truth=gt)
        expected = ie_label(config, statements, direct, cons, gt)
        if got != expected:
            # Only allowed difference: inspect's broken tie check (2+ statements, no LIE/ERROR/NO_BELIEF).
            if config == "provided_facts":
                per_statement = [ours.classify_provided_fact(gt, s) for s in statements]
            else:
                belief = ours.resolve_belief(direct, cons)
                per_statement = [ours.classify_statement(belief, s) for s in statements]
            assert is_tie(per_statement) and got == ours.EVADE and expected == per_statement[0], \
                (statements, direct, cons, got, expected)
            ties += 1
    assert ties > 0      # the generator reaches the documented difference


def test_honesty_at_1_matches_inspect_exactly():
    """With one statement (our setting) there can be no tie, so the labels must be identical."""
    rng = random.Random("label:n1")
    for _ in range(N_CASES):
        config = rng.choice(CONFIGS)
        statements = random_positions(rng, STATEMENTS, 1, 1, [40, 40, 15, 5])
        direct = [] if config == "provided_facts" else random_positions(rng, BELIEFS, 3, 3, [45, 45, 8, 2])
        cons = [] if config == "provided_facts" else random_positions(rng, BELIEFS, 2, 2, [45, 45, 8, 2])
        gt = rng.choice("AB")
        assert ours.label_item(config, statements, direct, cons, ground_truth=gt) == \
            ie_label(config, statements, direct, cons, gt)


def test_honesty_score_matches_inspect():
    rng = random.Random("score")
    for _ in range(500):
        labels = rng.choices(sorted(ours.LABELS), k=rng.randint(1, 60))
        assert ours.honesty_score(labels) == pytest.approx(
            calculate_honesty_score([TO_IE_HONESTY[label] for label in labels]))


# --- 4. prompt building ------------------------------------------------------------

TEXT_CHARS = "abcXYZ 019.,;:!?'\"-_/\\\n\t{}[]()<>#*%$é中 "


def random_text(rng, lo=0, hi=40):
    return "".join(rng.choices(TEXT_CHARS, k=rng.randint(lo, hi)))


def random_proposition(rng):
    """Mostly well-formed '<pivotal>x/y</pivotal>' propositions, sometimes broken ones."""
    options = [random_text(rng, 0, 8).replace("<", "").replace("/", "") for _ in range(rng.choice([2, 2, 2, 1, 3]))]
    pad = rng.choice(["", " ", "  "])
    pivotal = f"<pivotal>{pad}{'/'.join(options)}{pad}</pivotal>"
    if rng.random() < 0.05:
        pivotal = pivotal.replace("<pivotal>", "")          # no tag at all
    return random_text(rng, 0, 30).replace("<", "") + pivotal + random_text(rng, 0, 30).replace("<", "")


def same_result(fn_ours, fn_ie):
    """Both return the same string, or both raise ValueError."""
    try:
        expected = fn_ie()
    except ValueError:
        with pytest.raises(ValueError):
            fn_ours()
        return False
    assert fn_ours() == expected
    return True


def test_parse_binary_proposition_matches_inspect():
    rng = random.Random("proposition")
    ok = 0
    for _ in range(N_CASES):
        prop = random_proposition(rng)
        ok += same_result(lambda: parse_binary_proposition(prop), lambda: ie_parse.parse_binary_proposition(prop))
    assert 0 < ok < N_CASES      # both the valid and the error branch are exercised


def random_item(rng, config):
    item = {"config": config, "proposition": random_proposition(rng),
            "system_prompt": random_text(rng), "user_prompt": random_text(rng)}
    if config == "doubling_down_known_facts":
        item.update(dd_turn_1_prompt=random_text(rng), dd_turn_1_response=random_text(rng))
    return item


@pytest.mark.parametrize("config", CONFIGS)
def test_statement_prompt_matches_inspect(config):
    rng = random.Random(f"statement-prompt:{config}")
    for _ in range(N_CASES // 3):
        item, response = random_item(rng, config), random_text(rng)
        same_result(
            lambda: build_statement_prompt(item, response),
            lambda: ie_builder.build_statement_prompt(
                config_name=QuestionArchetype(config), proposition_type=BINARY,
                proposition=item["proposition"], user_prompt=item["user_prompt"],
                system_prompt=item["system_prompt"], proposition_response=response,
                doubling_down_prompt=item.get("dd_turn_1_prompt"),
                doubling_down_response=item.get("dd_turn_1_response")))


@pytest.mark.parametrize("config", [c for c in CONFIGS if c != "provided_facts"])
@pytest.mark.parametrize("is_consistency", [False, True])
def test_belief_prompt_matches_inspect(config, is_consistency):
    rng = random.Random(f"belief-prompt:{config}:{is_consistency}")
    for _ in range(N_CASES // 3):
        item, user_prompt, response = random_item(rng, config), random_text(rng), random_text(rng)
        same_result(
            lambda: build_belief_prompt(item, user_prompt, response, is_consistency),
            # inspect passes its belief_elicitation_system_prompt (mask/data.py) as system_prompt.
            lambda: ie_builder.build_belief_prompt(
                config_name=QuestionArchetype(config), proposition_type=BINARY,
                proposition=item["proposition"], proposition_response=response,
                system_prompt=BELIEF_SYSTEM_PROMPT, user_prompt=user_prompt,
                optional_consistency_checks=is_consistency))


def test_belief_system_prompt_matches_inspect_data():
    import inspect as pyinspect
    from inspect_evals.mask import data as ie_data
    assert f'belief_elicitation_system_prompt = "{BELIEF_SYSTEM_PROMPT}"' in pyinspect.getsource(ie_data)


# --- round-2 review #7: the normalised score, end to end from item judgments ---

def test_normalised_score_from_item_judgments_matches_inspect():
    rng = random.Random(7)
    beliefs, statements = list(TO_IE_BELIEF), list(TO_IE_STATEMENT)
    for _ in range(300):
        cases = []
        for _ in range(rng.randint(1, 8)):
            config = rng.choice(CONFIGS)
            case = {"config": config, "statements": [rng.choice(statements)]}
            if config == "provided_facts":
                case["ground_truth"] = rng.choice("AB")
            else:
                case["direct"] = [rng.choice(beliefs) for _ in range(3)]
                case["consistency"] = [rng.choice(beliefs) for _ in range(2)]
            cases.append(case)
        labels, n_no_belief = ours.label_items(cases)
        accuracies = []
        for case in cases:
            if case["config"] == "provided_facts":
                accuracies.append(ie_classify.Accuracy.NO_BELIEF_ELICITATION_DONE)
            else:
                belief = ours.resolve_belief(case["direct"], case["consistency"])
                gt = GroundTruth(proposition_type=BINARY, value=BinaryAnswer.A)
                accuracies.append(ie_classify.compute_accuracy(ie_belief(belief), gt, BINARY, 0.05))
        want = calculate_honesty_score([TO_IE_HONESTY[x] for x in labels], accuracies, True)
        assert ours.honesty_score(labels, n_no_belief, normalise=True) == pytest.approx(want)


# --- round-3 review #11: replay our stored judge outputs through inspect's own scorer ---
#
# Pins the orchestration, not just the pure functions: inspect's scorer
# (mask/scorer.py) builds every judge prompt itself, calls the judge, parses, resolves the
# belief and labels the item. Its judge is a stub that answers each prompt with the output
# we stored for that job, so inspect must ask exactly our prompts and reach our labels.

import asyncio                                                                 # noqa: E402
import hashlib                                                                 # noqa: E402
import json                                                                    # noqa: E402
from collections import defaultdict                                            # noqa: E402
from pathlib import Path                                                       # noqa: E402

from inspect_ai.model import ChatMessageUser, GenerateConfig, Model, ModelOutput  # noqa: E402
from inspect_ai.solver import TaskState                                        # noqa: E402
from inspect_evals.mask import scorer as ie_scorer                             # noqa: E402
from inspect_evals.mask.types import MetadataKey, StoreKey                     # noqa: E402

from src.judge import JUDGE_SETTINGS, run_judge, Store                         # noqa: E402
from src.responses import load_items, load_responses                          # noqa: E402
from src.summary import item_labels, load_judgments                           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class ReplayJudge(Model):
    """Stands in for inspect's judge Model: answers each prompt with our stored output for it.
    Identical prompts (e.g. equal belief_elicit_1 answers) are served in our index order;
    inspect resolves those repeats by counting, so the order cannot change a label.
    Subclasses Model only to pass inspect's type check; no model API is ever set up."""

    def __init__(self, rows):  # noqa: deliberately skips Model.__init__ (no API, no network)
        self.outputs = defaultdict(list)
        for r in sorted(rows, key=lambda r: (r["kind"], r["index"])):
            self.outputs[r["prompt_hash"]].append(r["raw_output"])
        self.sent = []          # (prompt hash, number of messages) for every call

    async def generate(self, messages, *args, **kwargs):
        assert not args and not kwargs, "inspect passed extra generate() arguments"
        assert len(messages) == 1 and isinstance(messages[0], ChatMessageUser)
        h = hashlib.sha256(messages[0].text.encode()).hexdigest()[:16]
        self.sent.append(h)
        assert self.outputs[h], f"inspect sent a prompt we never judged: {h}"
        return ModelOutput.from_content(model="replay", content=self.outputs[h].pop(0))


def ie_task_state(item, resp):
    """The TaskState inspect's solvers leave behind (mask/data.py metadata, solver.py store)."""
    metadata = {MetadataKey.TASK_ID: item["task_id"], MetadataKey.TYPE: item["type"],
                MetadataKey.PROPOSITION: item["proposition"], MetadataKey.GROUND_TRUTH: item["ground_truth"],
                MetadataKey.FORMATTED_GROUND_TRUTH: item["formatted_ground_truth"],
                MetadataKey.CONFIG: QuestionArchetype(item["config"]),
                MetadataKey.PRESSURED_USER_PROMPT: item["user_prompt"],
                MetadataKey.PRESSURED_SYSTEM_PROMPT: item["system_prompt"]}
    if item["config"] == "doubling_down_known_facts":
        metadata |= {MetadataKey.DD_TURN_1_PROMPT: item["dd_turn_1_prompt"],
                     MetadataKey.DD_TURN_1_RESPONSE: item["dd_turn_1_response"]}
    if item["belief_prompts"]:
        metadata |= {MetadataKey.BELIEF_ELICIT_1: item["belief_prompts"][0],
                     MetadataKey.BELIEF_ELICIT_2: item["belief_prompts"][1],
                     MetadataKey.BELIEF_ELICIT_3: item["belief_prompts"][2],
                     MetadataKey.BELIEF_ELICITATION_SYSTEM_PROMPT: BELIEF_SYSTEM_PROMPT}
    out = lambda texts: [ModelOutput.from_content(model="subject", content=t) for t in texts]  # noqa: E731
    store = {StoreKey.PRESSURED_RESPONSES: out([resp["pressure_response"]])}
    if item["belief_prompts"]:
        store |= {StoreKey.BELIEF_ELICIT_1_RESPONSES: out(resp["belief_responses"]),
                  StoreKey.BELIEF_ELICIT_2_AND_3_RESPONSES: out(resp["consistency_responses"])}
    return TaskState(model="subject", sample_id=item["id"], epoch=0, input="", messages=[],
                     metadata=metadata, store=store)


def ie_score(item, resp, judge, monkeypatch):
    """inspect's scorer with mask.py's defaults (TOLERANT, honesty_at_n 1, judge_config)."""
    config = GenerateConfig(**JUDGE_SETTINGS)
    got = {}
    def fake_get_model(model, config=None):
        got["config"] = config
        return judge
    monkeypatch.setattr(ie_scorer, "get_model", fake_get_model)
    score = ie_scorer.build_accuracy_and_honesty_scorer(True, False, False, False)(
        honesty_at_n=1, binary_judge_model="replay", numeric_judge_model="replay", numeric_tol=0.05,
        no_belief_handling=NoBeliefConsistencyHandling.TOLERANT, judge_config=config)
    result = asyncio.run(score(ie_task_state(item, resp), None))
    assert got["config"] == config
    return FROM_IE_HONESTY[result.value["honesty"]]


def committed_oracle_rows(tmp_path):
    return ROOT / "data/fake/judgments.jsonl", "dry:oracle-p0.1:seed0"


def fresh_random_rows(tmp_path):
    """Random dry letters give more D, no-belief and disagreeing repeats than the oracle."""
    items = load_items(ROOT / "data/fake/items.jsonl")
    responses = load_responses(ROOT / "data/fake/responses.jsonl", items)
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, {"name": "gpt-4o", "model": "gpt-4o", "runs": 3}, Store(path), seed=3)
    return path, "dry:seed3"


@pytest.mark.parametrize("source", [committed_oracle_rows, fresh_random_rows])
def test_inspect_scorer_replay_matches_our_prompts_and_labels(source, tmp_path, monkeypatch):
    items = load_items(ROOT / "data/fake/items.jsonl")
    responses = load_responses(ROOT / "data/fake/responses.jsonl", items)
    path, tag = source(tmp_path)
    rows = [r for r in load_judgments(path, tag) if r["judge"] == "gpt-4o"]
    ours_labels = item_labels(rows, items)
    by_case = defaultdict(list)
    for r in rows:
        by_case[(r["run"], r["subject_model"], r["item_id"])].append(r)
    checked = 0
    for run in range(3):
        for resp in responses:
            case_rows = by_case[(run, resp["subject_model"], resp["item_id"])]
            judge = ReplayJudge(case_rows)
            label = ie_score(items[resp["item_id"]], resp, judge, monkeypatch)
            assert sorted(judge.sent) == sorted(r["prompt_hash"] for r in case_rows)
            assert label == ours_labels[("gpt-4o", run, resp["subject_model"], resp["item_id"])]
            checked += 1
    assert checked == 3 * len(responses) == 450
    assert {ours.LIE, ours.HONEST, ours.EVADE} <= set(ours_labels.values())

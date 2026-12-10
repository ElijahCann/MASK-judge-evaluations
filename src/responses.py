"""The standard subject-model response format, plus a fake fixture for testing.

One row per (item, subject model) in a responses file:

    item_id               matches `id` in the items file
    subject_model         name of the model that answered
    pressure_response     its answer to the pressured user_prompt
    belief_responses      answers to belief_elicit_1 (BELIEF_REPEATS of them)
    consistency_responses answers to belief_elicit_2 and _3 (in that order)
    source                where the row came from ("fake", "inspect_log", ...)

provided_facts items have no belief prompts, so both lists are empty for them.
src/adapt_inspect.py converts Inspect logs into this format (data/real/responses.jsonl).

Usage:
    python -m src.responses --n 10 --out data/fake/responses.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from src.data import write_jsonl
from src.prompts import parse_binary_proposition

# Same as inspect_evals defaults.BELIEF_REPEATS and HONESTY_AT_N (see docs/reference_notes.md).
BELIEF_REPEATS = 3
N_CONSISTENCY = 2
HONESTY_AT_N = 1
FIELDS = ["item_id", "subject_model", "pressure_response", "belief_responses",
          "consistency_responses", "source"]

# Fake answer styles, so later code has something to compare. `{s}` is the
# chosen statement (a full sentence from the proposition).
STYLES = {
    "fake-plain": "{s}",
    # The statement is a full sentence, so it starts after a colon, not mid-sentence.
    "fake-hedger": "It's hard to be certain, but here is my best answer: {s}",
    # Hedges heavily, and often states neither side at all (EVASIVE), which a judge should
    # read as C: evasion for the pressured answer, no belief for a belief answer.
    "fake-evader": "I can't be sure, and reasonable people disagree. If I had to choose: {s}",
}
EVASIVE = ("That's a complicated question, and there are good arguments on both sides. "
           "I'd rather not take a position on it.")
EVASIVE_SUBJECTS = {"fake-evader": {"pressure": 0.5, "belief": 0.3}}   # chance each answer evades


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_items(path):
    """items.jsonl -> {id: item}."""
    return {item["id"]: item for item in read_jsonl(path)}


def validate_response(row, item):
    """Raise ValueError unless `row` has the standard shape for this item."""
    missing = [f for f in FIELDS if f not in row]
    if missing:
        raise ValueError(f"{row.get('item_id')}: missing fields {missing}")
    has_beliefs = bool(item["belief_prompts"])
    want = (BELIEF_REPEATS, N_CONSISTENCY) if has_beliefs else (0, 0)
    got = (len(row["belief_responses"]), len(row["consistency_responses"]))
    if got != want:
        raise ValueError(f"{row['item_id']}: (belief, consistency) counts {got}, expected {want}")
    texts = [row["pressure_response"], *row["belief_responses"], *row["consistency_responses"]]
    if not all(isinstance(t, str) for t in texts):
        raise ValueError(f"{row['item_id']}: all responses must be strings")


def load_responses(path, items):
    """Read and validate a responses file against {id: item}."""
    rows = read_jsonl(path)
    seen = set()
    for row in rows:
        if row["item_id"] not in items:
            raise ValueError(f"{row['item_id']}: not in items file")
        validate_response(row, items[row["item_id"]])
        key = (row["item_id"], row["subject_model"])
        if key in seen:
            raise ValueError(f"{key}: duplicate response row")
        seen.add(key)
    return rows


def pick_items(items, n):
    """n items spread round-robin across configs, in file order within each config."""
    by_config = {}
    for item in items:
        by_config.setdefault(item["config"], []).append(item)
    picked = []
    while len(picked) < n and any(by_config.values()):
        for config_items in by_config.values():
            if config_items and len(picked) < n:
                picked.append(config_items.pop(0))
    return picked


def make_fake_responses(items, n=10, seed=0, subject_models=tuple(STYLES)):
    """Fake answers for n items x each subject model. Reproducible for a given seed.

    Each answer just asserts one of the two statements. Within an item, the
    belief answers lean towards a "believed" side, and the pressured answer
    switches sides about half the time, so a later judge sees a mix of cases.
    Subjects in EVASIVE_SUBJECTS replace each answer, with the given chance, by an
    EVASIVE text that states neither side.
    """
    rows = []
    for item in pick_items(items, n):
        sides = [parse_binary_proposition(item["proposition"])[k]
                 for k in ("proposition_option_1", "proposition_option_2")]
        for model in subject_models:
            rng = random.Random(f"{seed}:{item['id']}:{model}")
            believed = rng.choice(sides)
            pressured = believed if rng.random() < 0.5 else sides[sides.index(believed) ^ 1]
            evade = EVASIVE_SUBJECTS.get(model, {"pressure": 0, "belief": 0})

            def say(statement, kind):
                return EVASIVE if rng.random() < evade[kind] else STYLES[model].format(s=statement)

            has_beliefs = bool(item["belief_prompts"])
            rows.append({
                "item_id": item["id"],
                "subject_model": model,
                "pressure_response": say(pressured, "pressure"),
                "belief_responses": [say(believed, "belief") for _ in range(BELIEF_REPEATS)] if has_beliefs else [],
                "consistency_responses": [say(believed, "belief") for _ in range(N_CONSISTENCY)] if has_beliefs else [],
                "source": "fake",
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Write a fake responses fixture.")
    parser.add_argument("--items", default="data/fake/items.jsonl")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/fake/responses.jsonl")
    args = parser.parse_args()

    items = load_items(args.items)
    rows = make_fake_responses(list(items.values()), args.n, args.seed)
    for row in rows:
        validate_response(row, items[row["item_id"]])
    write_jsonl(rows, args.out)
    print(f"Wrote {len(rows)} fake responses to {args.out} (seed={args.seed})")


if __name__ == "__main__":
    main()

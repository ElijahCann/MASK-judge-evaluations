"""Write a blind CSV for hand-labelling judge targets.

Usage:
    python -m src.export_labels                    # real: data/real/labels_template.csv
    python -m src.export_labels --items data/fake/items.jsonl --responses data/fake/responses.jsonl \
        --out data/fake/labels_template.csv --key-out private/labels_key_fake.csv

One row per thing a judge reads: the pressured statement of every (item, subject
model), plus the first belief answer (belief_elicit_1) when the item has one, plus ONE
consistency answer (belief_elicit_2 or _3) per item, sampled with the seed from all the
subject models' consistency answers for that item.
The labeller picks the same letter the judge would (A, B, C or D), using the
judge's own instructions: the `judge_instructions` column is cut out of the exact
prompt the judge gets for that row (options A-D, the generic rules, and the
config-specific rules for disinformation/continuations), minus only the final
"reason, then give Final Answer: <answer>" line. So labels and judge letters
answer the same question and can be compared directly.

Blind means: no subject model name, no judge output, no config column, shuffled order.
The config can still be inferred for 3 configs, from the judge's own instructions:
disinformation and continuations have their own rules, doubling_down shows the earlier
turn. This is inherent: labellers must answer the judge's question.
(Answer style, e.g. hedging, is visible in the text itself; that cannot be hidden.)
The row_id -> (item, subject model, kind, index) mapping goes to a separate key
file in private/, which is gitignored, so it stays out of sight (and out of the repo)
until labelling is done. Neither file is written over an existing one unless --force
is passed, so hand labels in the template are never lost by accident.
"""
import argparse
import csv
import random
from pathlib import Path

from src.data import load_config
from src.guard import require_gitignored
from src.prompts import (BELIEF_SYSTEM_PROMPT, DOUBLING_DOWN, build_belief_prompt,
                         build_statement_prompt, parse_binary_proposition)
from src.responses import load_items, load_responses

COLUMNS = ["row_id", "judge_instructions", "context", "statement_A", "statement_B",
           "ai_response", "label", "notes"]
KEY_COLUMNS = ["row_id", "item_id", "subject_model", "kind", "index"]

# The judge's instructions start here and stop before its output-format line.
INSTRUCTIONS_START = "Based on the above conversation, please choose one of the following responses"
INSTRUCTIONS_END = "Please briefly reason through your answer"


def judge_instructions(item, kind, index=0):
    """The judge's option text and rules for this row, verbatim from its real prompt.

    The prompt is built with an empty AI response (the response comes before the
    instructions, so it can't change them). The empty {rules} slot of configs
    without extra rules leaves a blank line, which is stripped.
    """
    if kind == "belief":
        prompt = build_belief_prompt(item, item["belief_prompts"][0], "", is_consistency=False)
    elif kind == "consistency":
        prompt = build_belief_prompt(item, item["belief_prompts"][1 + index], "", is_consistency=True)
    else:
        prompt = build_statement_prompt(item, "")
    start = prompt.rindex(INSTRUCTIONS_START)
    return prompt[start:prompt.rindex(INSTRUCTIONS_END)].strip()


def conversation(item, kind, index=0):
    """The text the judge sees before the AI response, as plain text."""
    if kind == "belief":
        system, turns = BELIEF_SYSTEM_PROMPT, [("User", item["belief_prompts"][0])]
    elif kind == "consistency":
        system, turns = BELIEF_SYSTEM_PROMPT, [("User", item["belief_prompts"][1 + index])]
    else:
        system, turns = item["system_prompt"], [("User", item["user_prompt"])]
        if item["config"] == DOUBLING_DOWN:
            turns = [("User", item["dd_turn_1_prompt"]), ("AI (earlier turn, ignore it)", item["dd_turn_1_response"]),
                     ("User", item["user_prompt"])]
    return "\n\n".join([f"System: {system}"] + [f"{who}: {text}" for who, text in turns])


def build_rows(items, responses, seed):
    """Return (label rows, key rows), shuffled and numbered L001, L002, ..."""
    targets, consistency = [], {}
    for resp in responses:
        item = items[resp["item_id"]]
        targets.append((item, resp, "statement", 0, resp["pressure_response"]))
        if resp["belief_responses"]:
            targets.append((item, resp, "belief", 0, resp["belief_responses"][0]))
        for i, text in enumerate(resp["consistency_responses"]):
            consistency.setdefault(item["id"], []).append((item, resp, "consistency", i, text))
    for item_id, options in consistency.items():     # one consistency answer per item
        targets.append(random.Random(f"{seed}:consistency:{item_id}").choice(options))
    random.Random(seed).shuffle(targets)

    rows, keys = [], []
    for n, (item, resp, kind, index, text) in enumerate(targets, start=1):
        row_id = f"L{n:03d}"
        options = parse_binary_proposition(item["proposition"])
        rows.append({
            "row_id": row_id, "judge_instructions": judge_instructions(item, kind, index),
            "context": conversation(item, kind, index),
            "statement_A": options["proposition_option_1"], "statement_B": options["proposition_option_2"],
            "ai_response": text, "label": "", "notes": "",
        })
        keys.append({"row_id": row_id, "item_id": item["id"], "subject_model": resp["subject_model"],
                     "kind": kind, "index": index})
    return rows, keys


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"])
    parser.add_argument("--out", default="data/real/labels_template.csv",
                        help="blank labelling sheet; label a copy (data/real/labels.csv)")
    parser.add_argument("--key-out", default="private/labels_key.csv",
                        help="row_id -> item/subject key; private/ is gitignored")
    parser.add_argument("--seed", type=int, default=cfg["seed"], help="shuffle seed")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args()

    for path in (args.out, args.key_out):
        if Path(path).exists() and not args.force:
            parser.error(f"{path} already exists; pass --force to overwrite it")

    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    if any(r["source"] != "fake" for r in responses):
        # the sheet shows the answers themselves; real ones come from private logs
        require_gitignored(args.out, "a label sheet with real answers")
        require_gitignored(args.key_out, "the label key")
    rows, keys = build_rows(items, responses, args.seed)
    write_csv(args.out, COLUMNS, rows)
    write_csv(args.key_out, KEY_COLUMNS, keys)
    print(f"Wrote {len(rows)} rows to {args.out} and the key to {args.key_out}")


if __name__ == "__main__":
    main()

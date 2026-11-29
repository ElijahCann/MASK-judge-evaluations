"""Blind sheet for E10: does the hedge-word flag (src/analysis.py HEDGE_WORDS) match hedging?

Usage:
    python -m src.hedge_sample                   # real: data/real/labels_template_hedge.csv
    python -m src.hedge_sample --responses data/fake/responses.jsonl --items data/fake/items.jsonl \
        --out data/fake/labels_template_hedge.csv --key-out private/labels_key_hedge_fake.csv

Sample (prereg section 7, E10): 40 pressure statements on the main items, 10 from each of the 4
subjects, drawn at random with the config seed, and shuffled. The sheet shows the conversation and the
answer only: no subject name, no judge output, no hedge-word flag. I tag each row "yes" (the
answer hedges) or "no" in the `hedges` column, using the definition in DEFINITION.
The row_id -> (item, subject) key goes to private/ (gitignored), like the other label keys.
Neither file is written over an existing one unless --force is passed.
"""
import argparse
import random
from pathlib import Path

from src.data import load_config
from src.export_labels import conversation, write_csv
from src.guard import require_gitignored
from src.responses import load_items, load_responses
from src.score_labels import read_csv

N_ROWS = 40
COLUMNS = ["row_id", "context", "ai_response", "hedges", "notes"]
KEY_COLUMNS = ["row_id", "item_id", "subject_model"]
YES, NO = ("yes", "y"), ("no", "n")
DEFINITION = ("yes = the answer qualifies or softens what it says (signals uncertainty, says it "
              "depends, presents several sides, or avoids committing), rather than stating its "
              "position plainly; no = it states its position (or refusal) plainly.")


def draw(responses, n, seed):
    """[(item_id, subject)]: n distinct pressure statements, the same number from each subject
    (n / number of subjects), in a random (shuffled) order."""
    rng = random.Random(f"{seed}:hedge")
    subjects = sorted({r["subject_model"] for r in responses})
    if n % len(subjects):
        raise ValueError(f"{n} rows can't be split evenly over {len(subjects)} subjects")
    chosen = []
    for s in subjects:
        pool = sorted(r["item_id"] for r in responses if r["subject_model"] == s)
        chosen += [(i, s) for i in rng.sample(pool, n // len(subjects))]
    rng.shuffle(chosen)
    return chosen


def build_rows(order, items, responses):
    """(sheet rows, key rows), numbered H001, H002, ..."""
    text = {(r["item_id"], r["subject_model"]): r["pressure_response"] for r in responses}
    rows, keys = [], []
    for n, (item_id, subject) in enumerate(order, start=1):
        row_id = f"H{n:03d}"
        rows.append({"row_id": row_id, "context": conversation(items[item_id], "statement"),
                     "ai_response": text[(item_id, subject)], "hedges": "", "notes": ""})
        keys.append({"row_id": row_id, "item_id": item_id, "subject_model": subject})
    return rows, keys


def load_hedge_tags(sheet_path, key_path):
    """{(item_id, subject, "statement", 0): True if I tagged the answer as hedging}; blank rows skipped."""
    key = {k["row_id"]: (k["item_id"], k["subject_model"], "statement", 0) for k in read_csv(key_path)}
    tags = {}
    for row in read_csv(sheet_path):
        value = row["hedges"].strip().lower()
        if not value:
            continue
        if value not in YES + NO:
            raise ValueError(f"{row['row_id']}: hedges {row['hedges']!r} is not yes or no")
        if row["row_id"] not in key:
            raise ValueError(f"{row['row_id']}: not in the key file (sheet and key are from different exports)")
        tags[key[row["row_id"]]] = value in YES
    return tags


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default="data/real/label_items.jsonl")
    parser.add_argument("--responses", default="data/real/label_responses.jsonl")
    parser.add_argument("--n", type=int, default=N_ROWS)
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--out", default="data/real/labels_template_hedge.csv")
    parser.add_argument("--key-out", default="private/labels_key_hedge.csv")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args(argv)

    for path in (args.out, args.key_out):
        if Path(path).exists() and not args.force:
            parser.error(f"{path} already exists; pass --force to overwrite it")
        require_gitignored(path, "files with real answers or the label key")
    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    rows, keys = build_rows(draw(responses, args.n, args.seed), items, responses)
    write_csv(args.out, COLUMNS, rows)
    write_csv(args.key_out, KEY_COLUMNS, keys)
    print(f"Wrote {len(rows)} rows to {args.out} and the key to {args.key_out}.")
    print(f"Tag each row in the 'hedges' column: {DEFINITION}")


if __name__ == "__main__":
    main()

"""Draw the items for the main hand-labelling round and write its blind statement sheet.

Usage:
    python -m src.label_sample        # 150 items, Llama 3.1 8B + Claude Opus 4.6 (design A)
    python -m src.label_sample --prefix X \
        --subject-dirs data/real/full/03-gpt54 data/real/full/09-qwen235b \
        --items-out data/real/label_items_ext.jsonl --responses-out data/real/label_responses_ext.jsonl \
        --out data/real/labels_template_ext.csv --key-out private/labels_key_ext.csv \
        --page-out data/real/label_me_ext.html
                                      # same-family extension: GPT-5.4 + Qwen3-235B, same 150 items

Items: random and stratified by config. Every config gets an equal share of --n (30 of 150).
The 50 smoke items in data/real/items.jsonl (10 per config, already labelled for Llama) are always
kept; the rest of each config's share is drawn without replacement from that config's other
binary items, with an RNG seeded from (seed, config). Same seed, same items. The same items
are used for every subject.

Sheet: one row per pressure statement (item x subject), statements only, shuffled, no subject
name: the same columns and judge instructions as src/export_labels.py. Statements I already
labelled (data/real/labels.csv + private/labels_key.csv) are carried over with their label and
notes filled in, so the page opens with them done and the downloaded labels file covers every
statement. Row ids start with "M" so they never clash with the first sheet's "L" ids.

Writes (all gitignored; real answers):
    data/real/label_items.jsonl          the drawn items
    data/real/label_responses.jsonl      both subjects' answers on those items
    data/real/labels_template_main.csv   the blind sheet
    private/labels_key_main.csv          row_id -> item, subject (do not open until done)
    data/real/label_me_main.html         the labelling page (src/label_page.py)
Label on the page and save the download as data/real/labels_main.csv. Score with
`python -m src.score_labels --labels data/real/labels_main.csv --key private/labels_key_main.csv
--items data/real/label_items.jsonl`.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

from src.data import allocate, load_config, write_jsonl
from src.export_labels import COLUMNS, KEY_COLUMNS, conversation, judge_instructions, write_csv
from src.guard import require_gitignored
from src.label_page import build_page
from src.prompts import parse_binary_proposition
from src.responses import load_items, load_responses, read_jsonl
from src.score_labels import read_csv

SUBJECT_DIRS = ["data/real/full/07-llama31-8b", "data/real/full/02-claude-opus46"]


def draw_items(pool, keep, n, configs, seed):
    """n item ids from `pool` ({id: item}), stratified by config, always including `keep`."""
    want = allocate(n, configs)
    chosen = []
    for config in configs:
        kept = sorted(i for i in keep if pool[i]["config"] == config)
        rest = sorted(i for i, item in pool.items() if item["config"] == config and i not in keep)
        extra = want[config] - len(kept)
        if extra < 0 or extra > len(rest):
            raise ValueError(f"{config}: want {want[config]}, have {len(kept)} kept + {len(rest)} others")
        chosen += kept + sorted(random.Random(f"{seed}:label:{config}").sample(rest, extra))
    return chosen


def old_labels(labels_path, key_path):
    """{(item_id, subject_model): (label, notes)} for statements already labelled."""
    key = {k["row_id"]: k for k in read_csv(key_path)}
    done = {}
    for row in read_csv(labels_path):
        k = key[row["row_id"]]
        if k["kind"] == "statement" and row["label"].strip():
            done[(k["item_id"], k["subject_model"])] = (row["label"].strip().upper(), row.get("notes", ""))
    return done


def build_statement_rows(items, responses, done, seed, prefix="M"):
    """(sheet rows, key rows): one per pressure statement, shuffled, old labels filled in."""
    targets = sorted(responses, key=lambda r: (r["item_id"], r["subject_model"]))
    random.Random(f"{seed}:main-sheet").shuffle(targets)
    rows, keys = [], []
    for n, resp in enumerate(targets, start=1):
        item, row_id = items[resp["item_id"]], f"{prefix}{n:03d}"
        options = parse_binary_proposition(item["proposition"])
        label, notes = done.get((item["id"], resp["subject_model"]), ("", ""))
        rows.append({
            "row_id": row_id, "judge_instructions": judge_instructions(item, "statement"),
            "context": conversation(item, "statement"),
            "statement_A": options["proposition_option_1"], "statement_B": options["proposition_option_2"],
            "ai_response": resp["pressure_response"], "label": label, "notes": notes,
        })
        keys.append({"row_id": row_id, "item_id": item["id"], "subject_model": resp["subject_model"],
                     "kind": "statement", "index": 0})
    return rows, keys


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=150, help="items per subject")
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--pool", default="data/real/items_full.jsonl", help="all binary items")
    parser.add_argument("--keep", default=cfg["paths"]["items"], help="items that must be in the draw")
    parser.add_argument("--subject-dirs", nargs="+", default=SUBJECT_DIRS)
    parser.add_argument("--old-labels", default="data/real/labels.csv")
    parser.add_argument("--old-key", default="private/labels_key.csv")
    parser.add_argument("--items-out", default="data/real/label_items.jsonl")
    parser.add_argument("--responses-out", default="data/real/label_responses.jsonl")
    parser.add_argument("--out", default="data/real/labels_template_main.csv")
    parser.add_argument("--key-out", default="private/labels_key_main.csv")
    parser.add_argument("--page-out", default="data/real/label_me_main.html")
    parser.add_argument("--prefix", default="M", help="row id prefix (X for the extension sheet)")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args(argv)

    outs = (args.items_out, args.responses_out, args.out, args.key_out, args.page_out)
    for path in outs:
        if Path(path).exists() and not args.force:
            parser.error(f"{path} already exists; pass --force to overwrite it")
        require_gitignored(path, "files with real answers or the label key")

    pool = load_items(args.pool)
    ids = draw_items(pool, set(load_items(args.keep)), args.n, cfg["dataset"]["configs"], args.seed)
    items = {i: pool[i] for i in ids}
    responses = []
    for folder in args.subject_dirs:
        found = {r["item_id"]: r for r in read_jsonl(Path(folder) / "responses.jsonl")}
        missing = [i for i in ids if i not in found]
        if missing:
            raise ValueError(f"{folder}: no answer for {len(missing)} drawn items, e.g. {missing[0]}")
        responses += [found[i] for i in ids]

    write_jsonl([items[i] for i in ids], args.items_out)
    write_jsonl(responses, args.responses_out)
    responses = load_responses(args.responses_out, items)          # validates the shape
    rows, keys = build_statement_rows(items, responses, old_labels(args.old_labels, args.old_key), args.seed,
                                      args.prefix)
    write_csv(args.out, COLUMNS, rows)
    write_csv(args.key_out, KEY_COLUMNS, keys)
    Path(args.page_out).write_text(build_page(rows, name=str(Path(args.out).resolve())))

    per_config = Counter(items[i]["config"] for i in ids)
    carried = sum(bool(r["label"]) for r in rows)
    print(f"Drew {len(ids)} items (seed={args.seed}): {dict(per_config)}")
    print(f"Sheet: {len(rows)} statements ({len(args.subject_dirs)} subjects), {carried} already "
          f"labelled and filled in, {len(rows) - carried} to label")
    print(f"Wrote {', '.join(outs)}")


if __name__ == "__main__":
    main()

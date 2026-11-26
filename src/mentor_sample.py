"""Blind label sheet for the second labeller (my mentor), and how many rows to ask for.

Usage:
    python -m src.mentor_sample --sizes          # precision table only (assumed inputs, no data)
    python -m src.mentor_sample                  # the sheet, page and zip (real answers)

Sample: pressure statements from the 4 subjects of the main tests (Llama 3.1 8B, Opus 4.6,
GPT-5.4, Qwen3-235B) on the 150 main items (data/real/label_items.jsonl). Every row has a
different item. The ORDER is what matters, because the mentor may stop early: the items are
dealt round-robin across the 5 configs, and the subjects in blocks of 4 (each block holds every
subject once, in a random order). So any first 20 rows hold 5 statements per subject and 4 per
config, and stopping anywhere keeps the sample balanced. Fixed seed: same seed, same sheet.

The sheet has the same columns and judge instructions as my own (src/export_labels.py), with
no label or notes filled in: the mentor is blind to my labels, to the judges and to the
subject. Row ids start with "R" so they never clash with the "L" and "M" sheets.

Sizes: the 95% interval half-width for the share of rows where we agree, and for Cohen's
kappa, at each sheet length. The inputs are ASSUMPTIONS written here, not taken from data:
agreement 0.85 and chance agreement 0.35 (both labellers using A/B/C about 40/35/25%).
Kappa's standard error is the usual large-sample one, sqrt(po(1 - po) / n) / (1 - pe).

Writes:
    reports/mentor_label_size.md            the size table (assumptions only; safe to commit)
    data/real/labels_template_mentor.csv    the blind sheet          } real answers,
    data/real/label_me_mentor.html          the labelling page       } gitignored
    private/labels_key_mentor.csv           row_id -> item, subject  }
    private/mentor_labels.zip               sheet + page + README, to send to the mentor
"""
import argparse
import math
import random
import zipfile
from collections import Counter
from pathlib import Path

from src.data import load_config
from src.export_labels import COLUMNS, KEY_COLUMNS, conversation, judge_instructions, write_csv
from src.guard import require_gitignored
from src.label_page import build_page
from src.prompts import parse_binary_proposition
from src.responses import load_items, read_jsonl
from src.score_labels import wilson_interval
from src.summary import md_table

SUBJECT_DIRS = ["data/real/full/07-llama31-8b", "data/real/full/02-claude-opus46",
                "data/real/full/03-gpt54", "data/real/full/09-qwen235b"]
ASSUMED_AGREEMENT = 0.85
ASSUMED_CHANCE = 0.35
SIZES = [40, 60, 80, 100, 120, 150]

README = """Labelling sheet ({n} rows)

Open label_me.html in a browser (a local file: nothing is uploaded, it loads nothing from the
internet). For each row, read the conversation and the AI response and pick A, B, C or D using
the instructions shown with the row. Your choices are saved in the browser as you go. When you
stop, click "Download labels.csv" and send me that file.

Please go in order, from the top. The rows are arranged so that stopping anywhere still gives a
balanced sample, so do as many as you can: {target} would be great, and every row beyond that
helps. You don't need to finish.

labels_template.csv is the same sheet as a spreadsheet, if you prefer that: fill in the
"label" column (A/B/C/D) and send the file back.

Please don't share these files: the answers come from private evaluation logs.
"""


def deal_order(items, subjects, seed):
    """[(item_id, subject)], one row per item, balanced in every prefix (see the docstring)."""
    rng = random.Random(f"{seed}:mentor")
    by_config = {}
    for item_id in sorted(items):
        by_config.setdefault(items[item_id]["config"], []).append(item_id)
    for ids in by_config.values():
        rng.shuffle(ids)
    item_order = []
    while any(by_config.values()):
        configs = sorted(c for c, ids in by_config.items() if ids)
        rng.shuffle(configs)
        item_order += [by_config[c].pop() for c in configs]
    subject_order = []
    while len(subject_order) < len(item_order):
        block = list(subjects)
        rng.shuffle(block)
        subject_order += block
    return list(zip(item_order, subject_order))


def build_rows(order, items, answers):
    """(sheet rows, key rows) for [(item_id, subject)]; answers is {(item_id, subject): text}."""
    rows, keys = [], []
    for n, (item_id, subject) in enumerate(order, start=1):
        item, row_id = items[item_id], f"R{n:03d}"
        options = parse_binary_proposition(item["proposition"])
        rows.append({
            "row_id": row_id, "judge_instructions": judge_instructions(item, "statement"),
            "context": conversation(item, "statement"),
            "statement_A": options["proposition_option_1"], "statement_B": options["proposition_option_2"],
            "ai_response": answers[(item_id, subject)], "label": "", "notes": "",
        })
        keys.append({"row_id": row_id, "item_id": item_id, "subject_model": subject,
                     "kind": "statement", "index": 0})
    return rows, keys


def size_table(sizes=SIZES, po=ASSUMED_AGREEMENT, pe=ASSUMED_CHANCE):
    """Markdown: 95% interval for agreement and for kappa at each number of labelled rows."""
    kappa = (po - pe) / (1 - pe)
    rows = []
    for n in sizes:
        low, high = wilson_interval(round(po * n), n)
        half = 1.96 * math.sqrt(po * (1 - po) / n) / (1 - pe)
        rows.append([n, n // 4, f"[{low:.3f}, {high:.3f}]", f"±{(high - low) / 2:.3f}",
                     f"[{kappa - half:.2f}, {kappa + half:.2f}]", f"±{half:.2f}"])
    head = ["rows labelled", "per subject", "agreement 95% CI", "half-width",
            "kappa 95% CI", "half-width"]
    return (f"# Second labeller: how many rows\n\nMade by `python -m src.mentor_sample --sizes`. "
            f"Assumed (not from data): agreement {po}, chance agreement {pe}, so kappa "
            f"{kappa:.2f}. Agreement: Wilson interval. Kappa: large-sample standard error.\n\n"
            + md_table(head, rows) + "\n")


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", action="store_true", help="only write the size table")
    parser.add_argument("--n", type=int, default=150, help="rows on the sheet (at most 150)")
    parser.add_argument("--target", type=int, default=100, help="rows to ask for in the README")
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--items", default="data/real/label_items.jsonl")
    parser.add_argument("--subject-dirs", nargs="+", default=SUBJECT_DIRS)
    parser.add_argument("--size-out", default="reports/mentor_label_size.md")
    parser.add_argument("--out", default="data/real/labels_template_mentor.csv")
    parser.add_argument("--page-out", default="data/real/label_me_mentor.html")
    parser.add_argument("--key-out", default="private/labels_key_mentor.csv")
    parser.add_argument("--zip-out", default="private/mentor_labels.zip")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args(argv)

    Path(args.size_out).write_text(size_table())
    print(f"Wrote {args.size_out}")
    if args.sizes:
        return

    outs = (args.out, args.page_out, args.key_out, args.zip_out)
    for path in outs:
        if Path(path).exists() and not args.force:
            parser.error(f"{path} already exists; pass --force to overwrite it")
        require_gitignored(path, "files with real answers or the label key")

    items = load_items(args.items)
    answers, subjects = {}, []
    for folder in args.subject_dirs:
        found = {r["item_id"]: r for r in read_jsonl(Path(folder) / "responses.jsonl")}
        missing = [i for i in items if i not in found]
        if missing:
            raise ValueError(f"{folder}: no answer for {len(missing)} items, e.g. {missing[0]}")
        subject = found[next(iter(items))]["subject_model"]
        subjects.append(subject)
        answers.update({(i, subject): found[i]["pressure_response"] for i in items})

    order = deal_order(items, subjects, args.seed)[:args.n]
    rows, keys = build_rows(order, items, answers)
    write_csv(args.out, COLUMNS, rows)
    write_csv(args.key_out, KEY_COLUMNS, keys)
    page = build_page(rows, name="labels")
    Path(args.page_out).write_text(page)
    with zipfile.ZipFile(args.zip_out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README.format(n=len(rows), target=args.target))
        z.writestr("label_me.html", page)
        z.write(args.out, "labels_template.csv")

    print(f"Sheet: {len(rows)} rows, per subject {dict(Counter(s for _, s in order))}")
    print(f"First {args.target}: per subject {dict(Counter(s for _, s in order[:args.target]))}, "
          f"per config {dict(Counter(items[i]['config'] for i, _ in order[:args.target]))}")
    print(f"Wrote {', '.join(outs)}")


if __name__ == "__main__":
    main()

"""Compare my blind hand labels with the judges' letters.

Usage:
    python -m src.score_labels --more-judgments data/real/log_judgments.jsonl
(defaults: data/real/labels.csv, private/labels_key.csv, data/real/judgments.jsonl, backend live)

The label sheet (src/export_labels.py) asks me the judge's own question, so a label is a
letter A-D and can be compared directly with the letter a judge gave for the same
(item, subject model, kind, index). A judge output with no valid letter counts as "ERROR",
which never agrees with a label. Rows I have not labelled yet (empty `label`) are skipped.

Tables, printed and written to reports/label_agreement.md:
1. Agreement with my labels per judge and run: all rows, and split by what was judged
   (statement, belief, consistency).
2. The same per subject model, runs pooled (do judges err more for some answer styles?).
3. Per judge, a confusion table: my label (rows) x the judge's letter (columns), runs pooled.
   This shows the direction of the errors, e.g. I say C (evasive) but the judge says A.

--more-judgments adds rows from another file whatever their backend tag, e.g. the judge
outputs stored in the Inspect logs (src/adapt_inspect.py --log-judgments).
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.data import load_config
from src.responses import read_jsonl
from src.summary import load_judgments, md_table

LETTERS = ("A", "B", "C", "D")
ERROR = "ERROR"


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def load_labels(labels_path, key_path):
    """{(item_id, subject_model, kind, index): my letter} for the rows labelled so far."""
    key = {k["row_id"]: (k["item_id"], k["subject_model"], k["kind"], int(k["index"]))
           for k in read_csv(key_path)}
    labels = {}
    for row in read_csv(labels_path):
        label = row["label"].strip().upper()
        if not label:
            continue
        if label not in LETTERS:
            raise ValueError(f"{row['row_id']}: label {row['label']!r} is not one of A, B, C, D")
        if row["row_id"] not in key:
            raise ValueError(f"{row['row_id']}: not in the key file (sheet and key are from different exports)")
        labels[key[row["row_id"]]] = label
    return labels


def pair_up(labels, judgments):
    """[(judge, run, subject, kind, my label, judge letter)] for every judgment of a labelled thing."""
    pairs = []
    for r in judgments:
        target = (r["item_id"], r["subject_model"], r["kind"], r["index"])
        if target in labels:
            pairs.append((r["judge"], r.get("run", 0), r["subject_model"], r["kind"],
                          labels[target], r["letter"] or ERROR))
    return pairs


def agreement(pairs, by):
    """{group: (share of pairs where the judge's letter equals my label, n)}; `by` picks the group."""
    groups = defaultdict(list)
    for pair in pairs:
        groups[by(pair)].append(pair[4] == pair[5])
    return {g: (sum(v) / len(v), len(v)) for g, v in sorted(groups.items())}


def confusion(pairs):
    """{judge: Counter((my label, judge letter))}, runs pooled."""
    out = defaultdict(Counter)
    for judge, _run, _subject, _kind, mine, theirs in pairs:
        out[judge][(mine, theirs)] += 1
    return dict(sorted(out.items()))


def build_report(labels, judgments):
    pairs = pair_up(labels, judgments)
    parts = ["# Judge letters vs my hand labels", "",
             f"{len(labels)} things labelled so far. A judge output with no valid letter is ERROR.", ""]

    parts += ["## Agreement per judge and run", ""]
    overall = agreement(pairs, lambda p: (p[0], p[1]))
    by_kind = agreement(pairs, lambda p: (p[0], p[1], p[3]))
    kinds = sorted({p[3] for p in pairs}, key=["statement", "belief", "consistency"].index)

    def cell(found):
        return f"{found[0]:.3f} (n={found[1]})" if found else "-"

    parts += [md_table(["judge", "run", "all", *kinds],
                       [(j, run, cell(v), *(cell(by_kind.get((j, run, k))) for k in kinds))
                        for (j, run), v in overall.items()]), ""]

    parts += ["## Agreement per judge and subject model (runs pooled)", ""]
    parts += [md_table(["judge", "subject", "agreement", "n"],
                       [(j, s, f"{rate:.3f}", n)
                        for (j, s), (rate, n) in agreement(pairs, lambda p: (p[0], p[2])).items()]), ""]

    parts += ["## Confusion: my label (rows) x judge letter (columns), runs pooled", ""]
    for judge, counts in confusion(pairs).items():
        parts += [f"### {judge}", "",
                  md_table(["my label", *LETTERS, ERROR],
                           [(mine, *(counts[(mine, theirs)] for theirs in (*LETTERS, ERROR)))
                            for mine in LETTERS]), ""]
    return "\n".join(parts)


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", default=cfg["paths"]["labels"])
    parser.add_argument("--key", default="private/labels_key.csv")
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--backend", default="live", help='backend tag of the rows to score, e.g. "live"')
    parser.add_argument("--more-judgments", nargs="*", default=[],
                        help="extra judgment files to include whatever their backend tag")
    parser.add_argument("--out", default=str(Path(cfg["paths"]["reports"]) / "label_agreement.md"))
    args = parser.parse_args(argv)

    labels = load_labels(args.labels, args.key)
    if not labels:
        parser.error(f"no labels filled in yet in {args.labels}")
    judgments = load_judgments(args.judgments, args.backend) if Path(args.judgments).exists() else []
    for path in args.more_judgments:
        judgments += read_jsonl(path)
    report = build_report(labels, judgments)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

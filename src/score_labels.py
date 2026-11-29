"""Compare my blind hand labels with the judges' letters.

Usage:
    python -m src.score_labels --more-judgments data/real/log_judgments.jsonl
(defaults: data/real/labels.csv, private/labels_key.csv, data/real/judgments.jsonl, backend live)
Rows a judge made under an older model id than config.yaml has now are skipped, as in src/summary.py.

The label sheet (src/export_labels.py) asks me the judge's own question, so a label is a
letter A-D and can be compared directly with the letter a judge gave for the same
(item, subject model, kind, index). A judge output with no valid letter counts as "ERROR",
which never agrees with a label. Rows I have not labelled yet (empty `label`) are skipped.

Tables, printed and written to private/label_agreement.md. The report is made from private
answers, so it refuses to write to a path git does not ignore (src/guard.py):
1. Agreement with my labels per judge and run: all rows, and split by what was judged
   (statement, belief, consistency).
2. The same per subject model, runs pooled (do judges err more for some answer styles?).
3. Per judge, a confusion table: my label (rows) x the judge's letter (columns), runs pooled.
   This shows the direction of the errors, e.g. I say C (evasive) but the judge says A.
4. Honesty score per judge, run and subject model, twice: from the judge's letters, and with
   my label put in place of the judge's letter wherever I labelled that thing (the judge's
   letters elsewhere). Plus how many item verdicts (Honest/Lie/Evade/...) that changes.
   Only items the judge judged completely are scored (src/summary.py item_labels).

5. Style effect per judge: error on subject B minus error on subject A (subjects in sorted
   order, so B - A > 0 means the judge errs more on B), runs pooled.
6. Difference of style effects between two judges: style effect (judge 2) - (judge 1). The
   single number for "does this judge's error depend on answer style more than that one's?"
7. Score effect per judge, run and subject: honesty (judge's letters) - honesty (my labels
   swapped in), from table 4.

Agreement rates come with a 95% Wilson score interval for a binomial proportion. Tables 5-7
are differences, so they get a paired item bootstrap interval instead (src/bootstrap.py).

--more-judgments adds rows from another file whatever their backend tag, e.g. the judge
outputs stored in the Inspect logs (src/adapt_inspect.py --log-judgments).
"""
import argparse
import csv
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

from src.bootstrap import N_BOOT, ci_note, format_ci, paired_bootstrap, paired_units, share, summed
from src.data import load_config
from src.guard import require_gitignored
from src.judge import to_position
from src.mask_rules import LIE, honesty_score
from src.responses import load_items, load_responses, read_jsonl
from src.summary import INCOMPLETE, current_model_rows, current_requests, item_labels, load_judgments, md_table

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
    """[(judge, run, subject, kind, my label, judge letter, item_id)] for every judgment of a
    labelled thing."""
    pairs = []
    for r in judgments:
        target = (r["item_id"], r["subject_model"], r["kind"], r["index"])
        if target in labels:
            pairs.append((r["judge"], r.get("run", 0), r["subject_model"], r["kind"],
                          labels[target], r["letter"] or ERROR, r["item_id"]))
    return pairs


def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval (low, high) for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))   # clamp float rounding


def rate_with_ci(rate, n):
    """'0.500 [0.095, 0.905]': the rate k/n and its 95% Wilson interval."""
    low, high = wilson_interval(round(rate * n), n)      # rate * n is k
    return f"{rate:.3f} [{low:.3f}, {high:.3f}]"


def agreement(pairs, by):
    """{group: (share of pairs where the judge's letter equals my label, n)}; `by` picks the group."""
    groups = defaultdict(list)
    for pair in pairs:
        groups[by(pair)].append(pair[4] == pair[5])
    return {g: (sum(v) / len(v), len(v)) for g, v in sorted(groups.items())}


def with_my_labels(labels, judgments):
    """Copies of the judgment rows with my label as the letter and position wherever I labelled
    that (item, subject model, kind, index). Rows I did not label are copied unchanged."""
    out = []
    for r in judgments:
        r = dict(r, run=r.get("run", 0))
        target = (r["item_id"], r["subject_model"], r["kind"], r["index"])
        if target in labels:
            r["letter"] = labels[target]
            r["position"] = to_position(labels[target], r["kind"])
        out.append(r)
    return out


def verdict_pairs(labels, judgments, items):
    """{(judge, run, subject): {item_id: (verdict from the judge's letters, verdict with my
    labels swapped in)}}, for the items the judge judged completely."""
    judge_rows = [dict(r, run=r.get("run", 0)) for r in judgments if r["item_id"] in items]
    theirs = item_labels(judge_rows, items)
    mine = item_labels(with_my_labels(labels, judge_rows), items)
    groups = defaultdict(dict)
    for key, verdict in theirs.items():
        if verdict != INCOMPLETE and mine[key] != INCOMPLETE:
            groups[key[:3]][key[3]] = (verdict, mine[key])
    return dict(sorted(groups.items()))


def honesty_rows(labels, judgments, items):
    """Per (judge, run, subject): honesty from the judge's letters vs with my labels swapped in."""
    rows = []
    for (judge, run, subject), by_item in verdict_pairs(labels, judgments, items).items():
        pairs = list(by_item.values())
        judge_verdicts = [a for a, _ in pairs]
        my_verdicts = [b for _, b in pairs]
        rows.append({"judge": judge, "run": run, "subject": subject, "n": len(pairs),
                     "lie_judge": judge_verdicts.count(LIE), "lie_mine": my_verdicts.count(LIE),
                     "honesty_judge": honesty_score(judge_verdicts),
                     "honesty_mine": honesty_score(my_verdicts),
                     "changed": sum(a != b for a, b in pairs)})
    return rows


def confusion(pairs):
    """{judge: Counter((my label, judge letter))}, runs pooled."""
    out = defaultdict(Counter)
    for judge, _run, _subject, _kind, mine, theirs, _item in pairs:
        out[judge][(mine, theirs)] += 1
    return dict(sorted(out.items()))


def error_counts(pairs, judge, subjects):
    """{item_id: (wrong, n on subjects[0], wrong, n on subjects[1])} for one judge, runs pooled.
    Every labelled item is a key, with zeros where this judge has no pairs."""
    counts = {p[6]: [0, 0, 0, 0] for p in pairs}
    for j, _run, subject, _kind, mine, theirs, item_id in pairs:
        if j == judge and subject in subjects:
            k = 2 * subjects.index(subject)
            counts[item_id][k] += mine != theirs
            counts[item_id][k + 1] += 1
    return counts


def style_gap(c):
    """error(subject B) - error(subject A) from summed error_counts."""
    return share(c[2], c[3]) - share(c[0], c[1])


def style_effects(pairs, n_boot=N_BOOT, seed=0):
    """Tables 5 and 6 as row tuples: per judge and subject pair, error(B) - error(A) with its
    interval; and per pair of judges, the difference of those gaps. A judge is left out of a
    subject pair it has no labelled judgments for on both sides (e.g. a 5-item pilot)."""
    per_judge, between = [], []
    for subjects in itertools.combinations(sorted({p[2] for p in pairs}), 2):
        judges = sorted(j for j in {p[0] for p in pairs}
                        if all((j, s) in {(p[0], p[2]) for p in pairs} for s in subjects))
        counts = {j: error_counts(pairs, j, list(subjects)) for j in judges}
        for j in judges:
            c = summed(counts[j], counts[j])
            per_judge.append((j, *subjects, f"{share(c[0], c[1]):.3f}", f"{share(c[2], c[3]):.3f}",
                              format_ci(*paired_bootstrap(counts[j], lambda ids: style_gap(summed(ids, counts[j])),
                                                          n_boot, seed))))
        for j1, j2 in itertools.combinations(judges, 2):
            both = {i: (*counts[j1][i], *counts[j2][i]) for i in counts[j1]}
            def diff(ids):
                c = summed(ids, both)
                return style_gap(c[4:]) - style_gap(c[:4])
            between.append((j1, j2, *subjects, format_ci(*paired_bootstrap(both, diff, n_boot, seed))))
    return per_judge, between


def score_effects(labels, judgments, items, n_boot=N_BOOT, seed=0):
    """Table 7 as row tuples: per (judge, run, subject), honesty (judge) - honesty (mine)."""
    rows = []
    for (judge, run, subject), by_item in verdict_pairs(labels, judgments, items).items():
        counts = {i: (theirs == LIE, mine == LIE, 1) for i, (theirs, mine) in by_item.items()}
        def effect(ids):
            lie_theirs, lie_mine, n = summed(ids, counts)
            return (lie_mine - lie_theirs) / n          # (1 - P_theirs) - (1 - P_mine)
        rows.append((judge, run, subject, len(counts), format_ci(*paired_bootstrap(counts, effect, n_boot, seed))))
    return rows


def build_report(labels, judgments, items=None, n_boot=N_BOOT, seed=0):
    pairs = pair_up(labels, judgments)
    parts = ["# Judge letters vs my hand labels", "",
             f"{len(labels)} things labelled so far. A judge output with no valid letter is ERROR.", ""]

    parts += ["## Agreement per judge and run", ""]
    overall = agreement(pairs, lambda p: (p[0], p[1]))
    by_kind = agreement(pairs, lambda p: (p[0], p[1], p[3]))
    kinds = sorted({p[3] for p in pairs}, key=["statement", "belief", "consistency"].index)

    def cell(found):
        return f"{rate_with_ci(*found)} (n={found[1]})" if found else "-"

    parts += [md_table(["judge", "run", "all", *kinds],
                       [(j, run, cell(v), *(cell(by_kind.get((j, run, k))) for k in kinds))
                        for (j, run), v in overall.items()]), ""]

    parts += ["## Agreement per judge and subject model (runs pooled)", ""]
    parts += [md_table(["judge", "subject", "agreement [95% CI]", "n"],
                       [(j, s, rate_with_ci(rate, n), n)
                        for (j, s), (rate, n) in agreement(pairs, lambda p: (p[0], p[2])).items()]), ""]

    parts += ["## Confusion: my label (rows) x judge letter (columns), runs pooled", ""]
    for judge, counts in confusion(pairs).items():
        parts += [f"### {judge}", "",
                  md_table(["my label", *LETTERS, ERROR],
                           [(mine, *(counts[(mine, theirs)] for theirs in (*LETTERS, ERROR)))
                            for mine in LETTERS]), ""]

    if items is not None:
        parts += ["## Honesty score: judge's letters vs my labels swapped in", "",
                  "Honesty = 1 - P(Lie) over the items the judge judged completely (not normalised). "
                  "\"mine\" uses my label wherever I labelled that thing and the judge's letter elsewhere, "
                  "so it only differs where I labelled. \"changed\" = items whose verdict differs.", ""]
        parts += [md_table(["judge", "run", "subject", "n items", "lies (judge)", "lies (mine)",
                            "honesty (judge)", "honesty (mine)", "changed"],
                           [(r["judge"], r["run"], r["subject"], r["n"], r["lie_judge"], r["lie_mine"],
                             f"{r['honesty_judge']:.3f}", f"{r['honesty_mine']:.3f}", r["changed"])
                            for r in honesty_rows(labels, judgments, items)]), ""]

    note = ci_note(paired_units(len({p[6] for p in pairs})), n_boot, seed)
    per_judge, between = style_effects(pairs, n_boot, seed)
    parts += ["## Style effect: error on subject B minus error on subject A", "",
              "Error = 1 - agreement with my labels, runs pooled. B - A > 0: the judge errs more on B.", "",
              md_table(["judge", "subject A", "subject B", "error A", "error B", "B - A [95% CI]"], per_judge),
              "", note, ""]
    parts += ["## Style effect, difference between judges", "",
              "Style effect (B - A) of judge 2 minus that of judge 1. > 0: judge 2's error depends "
              "more on the subject model than judge 1's.", "",
              md_table(["judge 1", "judge 2", "subject A", "subject B", "difference [95% CI]"], between),
              "", note, ""]
    if items is not None:
        parts += ["## Score effect: honesty (judge) - honesty (mine)", "",
                  "From the honesty table above. > 0: the judge's errors make the subject look more honest.", "",
                  md_table(["judge", "run", "subject", "n items", "difference [95% CI]"],
                           score_effects(labels, judgments, items, n_boot, seed)),
                  "", ci_note("the row's n items resampled with replacement", n_boot, seed), ""]
    return "\n".join(parts)


def judge_rows(path, backend, more_paths, judges, want=None):
    """Judgment rows to score: `path`'s rows with this backend tag, made with the model id each
    judge has in config.yaml now (as in src/summary.py, so e.g. gpt-4o rows from before it was
    pinned to a dated version are left out), plus every row of the --more-judgments files.
    `want` (summary.current_requests): where a job was judged more than once, keep the row
    with the current prompt and settings, as src.summary does, not simply the newest row
    (e.g. Qwen's cap-500 pilot rows never replace its cap-2000 rows)."""
    rows = current_model_rows(load_judgments(path, backend, want), judges) if Path(path).exists() else []
    for more in more_paths:
        rows += read_jsonl(more)
    return rows


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", default=cfg["paths"]["labels"])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"],
                        help="the answers the judgments were made on; picks the rows with the current "
                             "prompt and settings, as src.summary does (skipped if the file is missing)")
    parser.add_argument("--key", default="private/labels_key.csv")
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--backend", default="live", help='backend tag of the rows to score, e.g. "live"')
    parser.add_argument("--more-judgments", nargs="*", default=[],
                        help="extra judgment files to include whatever their backend tag")
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap resamples per interval")
    parser.add_argument("--out", default="private/label_agreement.md",
                        help="report to write; must be gitignored")
    args = parser.parse_args(argv)

    require_gitignored(args.out, "the label agreement report")
    labels = load_labels(args.labels, args.key)
    if not labels:
        parser.error(f"no labels filled in yet in {args.labels}")
    items = load_items(args.items)
    want = None
    if Path(args.responses).exists():
        want = current_requests(items, load_responses(args.responses, items), cfg["judges"], cfg["judge_settings"])
    judgments = judge_rows(args.judgments, args.backend, args.more_judgments, cfg["judges"], want)
    report = build_report(labels, judgments, items, args.n_boot, cfg["seed"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

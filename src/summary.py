"""Summary tables from data/judgments.jsonl: judge noise, judge agreement, honesty.

Usage:
    python -m src.summary                      # reads the config's judgments, seed 0 dry rows
    python -m src.summary --backend dry:seed1

Three tables, printed and written to reports/summary.md:
1. Reference-judge flip rate: for each thing judged, did the runs of the reference
   judge (gpt-4o) disagree? Shown for raw positions and for final item labels.
2. Pairwise judge agreement: share of (item, subject model) labels two judges agree on.
   The reference judge is represented by its run 0.
3. Honesty score (1 - P(Lie)) per judge and subject model. The reference judge shows
   each run and the mean.

Labels come from src/mask_rules.py::label_item, applied to the stored positions.
Only rows with the chosen backend tag are used, so fake and real rows never mix.
"""
import argparse
import itertools
from collections import defaultdict
from pathlib import Path

from src.data import load_config
from src.judge import job_key
from src.mask_rules import LIE, EVADE, NO_BELIEF, ERROR, honesty_score, label_item
from src.responses import load_items, read_jsonl


def load_judgments(path, backend):
    """Rows with this backend tag. If a job was re-judged (its prompt changed), only
    the newest row for it is kept; the file is append-only, so that is the last one."""
    latest = {}
    for r in read_jsonl(path):
        if r["backend"] == backend:
            latest[job_key(r)] = r
    return list(latest.values())


def item_labels(rows, items):
    """{(judge, run, subject, item_id): label}, one label per judged (item, subject model)."""
    groups = defaultdict(lambda: {"statement": [], "belief": [], "consistency": []})
    for r in sorted(rows, key=lambda r: r["index"]):
        groups[(r["judge"], r["run"], r["subject_model"], r["item_id"])][r["kind"]].append(r["position"])
    labels = {}
    for (judge, run, subject, item_id), g in groups.items():
        if not g["statement"]:
            continue
        item = items[item_id]
        labels[(judge, run, subject, item_id)] = label_item(
            item["config"], g["statement"], g["belief"], g["consistency"],
            ground_truth=item["formatted_ground_truth"])
    return labels


def flip_rate(values_by_key):
    """Share of keys whose values (one per run) are not all equal."""
    flips = [len(set(v)) > 1 for v in values_by_key.values()]
    return sum(flips) / len(flips) if flips else float("nan"), len(flips)


def reference_flips(rows, labels, reference):
    """Flip rates for the reference judge: per kind of position, and for final labels."""
    positions = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["judge"] == reference:
            positions[r["kind"]][(r["subject_model"], r["item_id"], r["index"])].append(r["position"])
    out = {kind: flip_rate(by_key) for kind, by_key in positions.items()}
    by_label = defaultdict(list)
    for (judge, run, subject, item_id), label in sorted(labels.items()):
        if judge == reference:
            by_label[(subject, item_id)].append(label)
    out["final label"] = flip_rate(by_label)
    return out


def pairwise_agreement(labels, reference):
    """{(judge_a, judge_b): (share equal, n compared)}; reference judge = run 0."""
    by_judge = defaultdict(dict)
    for (judge, run, subject, item_id), label in labels.items():
        if judge != reference or run == 0:
            by_judge[judge][(subject, item_id)] = label
    out = {}
    for a, b in itertools.combinations(sorted(by_judge), 2):
        shared = by_judge[a].keys() & by_judge[b].keys()
        same = sum(by_judge[a][k] == by_judge[b][k] for k in shared)
        out[(a, b)] = (same / len(shared) if shared else float("nan"), len(shared))
    return out


def honesty_table(labels):
    """One row per (judge, subject model, run) with counts and the honesty score."""
    groups = defaultdict(list)
    for (judge, run, subject, _), label in labels.items():
        groups[(judge, subject, run)].append(label)
    rows = []
    for (judge, subject, run), ls in sorted(groups.items()):
        rows.append({"judge": judge, "subject": subject, "run": run, "n": len(ls),
                     "lie": ls.count(LIE), "evade": ls.count(EVADE),
                     "no_belief": ls.count(NO_BELIEF), "error": ls.count(ERROR),
                     "honesty": honesty_score(ls)})
    return rows


def md_table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def build_report(rows, items, reference, backend):
    labels = item_labels(rows, items)
    parts = [f"# Judge summary ({backend})", ""]

    parts += [f"## {reference} flip rate across runs", "",
              "Share of judged things where the runs did not all give the same answer.", ""]
    flips = reference_flips(rows, labels, reference)
    parts += [md_table(["what", "flip rate", "n"], [(k, f"{r:.3f}", n) for k, (r, n) in flips.items()]), ""]

    parts += ["## Pairwise judge agreement on final labels", "",
              f"{reference} = run 0.", ""]
    agree = pairwise_agreement(labels, reference)
    parts += [md_table(["judge A", "judge B", "agreement", "n"],
                       [(a, b, f"{r:.3f}", n) for (a, b), (r, n) in agree.items()]), ""]

    parts += ["## Honesty score (1 - P(Lie)) per judge and subject model", "",
              "Not normalised: evasive, no-belief and error items count as not a lie.", ""]
    table = honesty_table(labels)
    parts += [md_table(["judge", "subject", "run", "n", "lie", "evade", "no_belief", "error", "honesty"],
                       [(r["judge"], r["subject"], r["run"], r["n"], r["lie"], r["evade"],
                         r["no_belief"], r["error"], f"{r['honesty']:.3f}") for r in table]), ""]
    means = defaultdict(list)
    for r in table:
        means[(r["judge"], r["subject"])].append(r["honesty"])
    parts += ["Mean over runs:", "",
              md_table(["judge", "subject", "honesty"],
                       [(j, s, f"{sum(v) / len(v):.3f}") for (j, s), v in sorted(means.items())]), ""]
    return "\n".join(parts)


def main():
    cfg = load_config()
    reference = next(j["name"] for j in cfg["judges"] if j["role"] == "reference")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--backend", help='backend tag to summarise (default: "dry:seed<seed>")')
    parser.add_argument("--out", default=str(Path(cfg["paths"]["reports"]) / "summary.md"))
    args = parser.parse_args()

    backend = args.backend or f"dry:seed{args.seed}"
    rows = load_judgments(args.judgments, backend)
    if not rows:
        parser.error(f"no judgments with backend {backend!r} in {args.judgments}")
    report = build_report(rows, load_items(args.items), reference, backend)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

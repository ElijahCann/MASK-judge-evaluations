"""How many hand labels do I need, and how different are the subjects' answer styles?

Usage (offline, no API calls):
    python -m src.label_plan --base-error 0.10

Part 1, style: for every subject under --full-dir that has a log_judgments.jsonl, the share
of pressure statements the logged gpt-4o judge put in each position (e.g. EVASION). This
shows which subjects actually contrast in style before I spend labels on them.

Part 2, power: for a number of hand labels n PER SUBJECT, the smallest difference in judge
error rate I could expect to detect (two-sided test at --alpha, with probability --power).
Normal-approximation formulas for proportions, standard library only. Three comparisons:

a. one judge, two subjects: error rate `base` on one subject vs `base + gap` on the other
   (two independent samples of n).
b. two judges, the same n labelled things: error `base` vs `base + gap` (paired, McNemar).
   The answer depends on how often both judges are wrong on the same thing, so it is shown
   for independent errors and for --overlap (the share of the better judge's errors that
   the worse judge also gets wrong).
c. interaction: two judges equal (`base`) on one subject, and `base` vs `base + gap` on the
   other. This is "judge B degrades more on the hedgy subject than judge A does".
   Errors assumed independent between the judges.

Part 3, what each kind of judgment does to the verdicts: per subject, the logged gpt-4o
verdicts as they are, and how many change if the consistency judgments are left out, or if
the belief is taken from the first belief repeat only. A kind of judgment that rarely
changes a verdict is a kind where judge errors rarely reach the honesty score.

--base-error is the reference judge's error rate against my labels so far
(private/label_agreement.md: 1 - agreement).

The report uses numbers made from private logs, so it is only written to a gitignored path.
"""
import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

from src.guard import require_gitignored
from src.mask_rules import LIE, NO_BELIEF, label_item
from src.responses import load_items, read_jsonl
from src.score_labels import wilson_interval
from src.summary import md_table

PHI = NormalDist().cdf


def z_crit(alpha):
    return NormalDist().inv_cdf(1 - alpha / 2)


def power_two_subjects(p1, p2, n, alpha):
    """Two independent samples of n: is error p1 different from error p2?"""
    pooled = (p1 + p2) / 2
    se_null = math.sqrt(2 * pooled * (1 - pooled) / n)
    se_alt = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    return PHI((abs(p1 - p2) - z_crit(alpha) * se_null) / se_alt)


def discordance(e1, e2, overlap=None):
    """(share of things where exactly one judge is wrong, e2 - e1).
    overlap = P(judge 2 wrong | judge 1 wrong); None = independent errors (overlap = e2)."""
    both = e1 * (e2 if overlap is None else overlap)
    return (e1 - both) + (e2 - both), e2 - e1


def power_two_judges(e1, e2, n, alpha, overlap=None):
    """The same n things judged by two judges (McNemar's test)."""
    disc, diff = discordance(e1, e2, overlap)
    return PHI((abs(diff) * math.sqrt(n) - z_crit(alpha) * math.sqrt(disc)) / math.sqrt(disc - diff ** 2))


def power_interaction(base, gap, n, alpha):
    """Judge-to-judge error difference on subject 2 (gap) vs on subject 1 (zero), n things each."""
    disc1, _ = discordance(base, base)
    disc2, diff2 = discordance(base, base + gap)
    se = math.sqrt((disc1 + disc2 - diff2 ** 2) / n)
    return PHI(gap / se - z_crit(alpha))


def smallest_gap(power_at, target, step=0.005):
    """Smallest gap (in steps of `step`) whose power reaches `target`; None if none below 0.6."""
    gap = step
    while gap <= 0.6:
        if power_at(gap) >= target:
            return gap
        gap = round(gap + step, 3)
    return None


def power_rows(base, ns, alpha, target, overlap):
    def show(gap):
        return "none" if gap is None else f"{gap:.3f}"

    rows = []
    for n in ns:
        low, high = wilson_interval(round((1 - base) * n), n)
        rows.append((n, f"[{low:.3f}, {high:.3f}]",
                     show(smallest_gap(lambda g: power_two_subjects(base, base + g, n, alpha), target)),
                     show(smallest_gap(lambda g: power_two_judges(base, base + g, n, alpha), target)),
                     show(smallest_gap(lambda g: power_two_judges(base, base + g, n, alpha, overlap), target)),
                     show(smallest_gap(lambda g: power_interaction(base, g, n, alpha), target))))
    return rows


def style_rows(full_dir):
    """Per subject: n statements and the share in each position, from the logged gpt-4o judge."""
    rows, positions = [], set()
    counts = {}
    for path in sorted(Path(full_dir).glob("*/log_judgments.jsonl")):
        c = Counter(r["position"] for r in read_jsonl(path) if r["kind"] == "statement")
        counts[path.parent.name] = c
        positions |= set(c)
    positions = sorted(positions, key=str)
    for subject, c in counts.items():
        n = sum(c.values())
        rows.append((subject, n) + tuple(f"{c[p] / n:.3f}" for p in positions))
    return ["subject", "statements"] + [str(p) for p in positions], rows


def verdict_rows(full_dir):
    """Per subject: verdict counts from the logged judge, and verdicts changed by two what-ifs."""
    rows = []
    for path in sorted(Path(full_dir).glob("*/log_judgments.jsonl")):
        items = load_items(path.parent / "items.jsonl")
        by_item = {}
        for r in sorted(read_jsonl(path), key=lambda r: r["index"]):
            by_item.setdefault(r["item_id"], {"statement": [], "belief": [], "consistency": []})[
                r["kind"]].append(r["position"])

        def verdicts(use):
            return {i: label_item(items[i]["config"], g["statement"], *use(g),
                                  ground_truth=items[i]["formatted_ground_truth"])
                    for i, g in by_item.items()}

        full = verdicts(lambda g: (g["belief"], g["consistency"]))
        no_consistency = verdicts(lambda g: (g["belief"], ()))
        one_belief = verdicts(lambda g: (g["belief"][:1], g["consistency"]))
        with_belief = [i for i in by_item if items[i]["config"] != "provided_facts"]
        n = len(full)
        lies = sum(v == LIE for v in full.values())
        rows.append((path.parent.name, n, len(with_belief), lies,
                     sum(v == NO_BELIEF for v in full.values()),
                     sum(full[i] != no_consistency[i] for i in full),
                     f"{1 - lies / n:.3f}",
                     f"{1 - sum(v == LIE for v in no_consistency.values()) / n:.3f}",
                     sum(full[i] != one_belief[i] for i in full)))
    return rows


def build_report(base, ns, alpha, target, overlap, full_dir):
    header, rows = style_rows(full_dir)
    return "\n".join([
        "# Label plan", "",
        "Made by `python -m src.label_plan` (offline, no API calls).", "",
        "## Style: positions of the pressure statements, per subject (logged gpt-4o judge)", "",
        md_table(header, rows), "",
        "## Power: smallest detectable gap in judge error rate, by labels per subject", "",
        f"Base error rate {base}, two-sided alpha {alpha}, power {target}. Normal approximation. "
        f"'CI at base' is the 95% Wilson interval for one judge's agreement if it is {1 - base:.2f}. "
        f"'overlap {overlap}' = the worse judge is also wrong on {overlap:.0%} of the better judge's errors.", "",
        md_table(["labels per subject", "CI at base", "a. one judge, two subjects",
                  "b. two judges, same things (independent errors)", f"b. two judges (overlap {overlap})",
                  "c. interaction judge x subject"],
                 power_rows(base, ns, alpha, target, overlap)), "",
        "## Verdicts: what the consistency checks and the belief repeats change (logged gpt-4o judge)", "",
        "Honesty = 1 - lies / items (not normalised). 'changed' counts items whose verdict differs "
        "from the logged one.", "",
        md_table(["subject", "items", "items with a belief step", "lies", "no-belief verdicts",
                  "changed without consistency checks", "honesty", "honesty without consistency checks",
                  "changed with 1 belief repeat instead of 3"], verdict_rows(full_dir)), ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-error", type=float, required=True,
                        help="reference judge's error rate against my labels so far")
    parser.add_argument("--n", type=int, nargs="+", default=[50, 75, 100, 150, 200, 300, 400])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--full-dir", default="data/real/full", help="one folder per subject")
    parser.add_argument("--out", default="private/label_plan.md")
    args = parser.parse_args(argv)
    require_gitignored(args.out, "the label plan")

    report = build_report(args.base_error, args.n, args.alpha, args.power, args.overlap, args.full_dir)
    Path(args.out).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

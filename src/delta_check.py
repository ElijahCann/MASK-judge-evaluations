"""How noisy is δ, the threshold for "small" (docs/preregistration.md, section 5a)?

Fake data only, assumed inputs (not from this project's data): the mentor labels
60 statements; the two labellers disagree on lie/not-lie for a share d of them.
`true` = a systematic net shift between the labellers, in honesty points.
δ = max(2, |net shift|), before the cap of 5, so the table shows what the cap cuts.

    python -m src.delta_check --out reports/delta_check.md
"""
import argparse
import random
from pathlib import Path

ROWS = 60
SIMS = 4000
FLOOR = 2


def simulate_delta(d, true, rng, n=ROWS, sims=SIMS):
    """Sorted list of δ (floored, uncapped) over `sims` fake studies."""
    p_up = 0.5 + true / 100 / d / 2  # share of disagreements that raise honesty
    out = []
    for _ in range(sims):
        net = sum((1 if rng.random() < p_up else -1) for _ in range(n) if rng.random() < d)
        out.append(max(FLOOR, abs(100 * net / n)))
    return sorted(out)


def table(seed=0):
    rng = random.Random(seed)
    lines = [
        "# How noisy is δ? (fake data, assumed inputs)",
        "",
        f"Made by `python -m src.delta_check`. {ROWS} double-labelled rows, {SIMS} fake studies "
        f"per row, seed {seed}. δ = max({FLOOR}, |net honesty shift|), shown before the cap of 5. "
        f"One changed label moves pooled honesty by {100 / ROWS:.2f} points.",
        "",
        "| disagreement d | true shift | median δ | 10-90% range | share at floor | share above 5 |",
        "|---|---|---|---|---|---|",
    ]
    for d in (0.10, 0.15):
        for true in (0, 3):
            out = simulate_delta(d, true, rng)
            q = lambda f: out[int(f * SIMS)]
            at_floor = sum(x == FLOOR for x in out) / SIMS
            above_cap = sum(x > 5 for x in out) / SIMS
            lines.append(f"| {d:.2f} | {true} | {q(.5):.1f} | {q(.1):.1f}-{q(.9):.1f} | "
                         f"{at_floor:.2f} | {above_cap:.2f} |")
    lines += ["", "90% half-width = 95% half-width x 1.645/1.96 (95% range from reports/test_validation.md):", ""]
    for hw in (2.3, 3.0, 3.9):
        lines.append(f"- 95% +-{hw} -> 90% +-{hw * 1.645 / 1.96:.1f}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="reports/delta_check.md")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    Path(args.out).write_text(table(args.seed))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

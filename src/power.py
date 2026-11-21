"""Power check for the same-family test, by simulation (no real data, no API calls).

Question: with n items, how large must an own-family bias be before the paired item
bootstrap interval for the interaction reliably excludes 0?

Design simulated: 2 judges (G, Q) x 2 subjects (G, Q), the same n items for all four cells.
For each item and subject:
1. the true verdict is Lie with probability `p_lie` (an assumption, not from our data);
2. each judge reports it, misreading it (Lie <-> not Lie) with probability `error`;
3. own-family bias: when a judge reads its own family's answer, a reported Lie becomes
   "not a lie" with extra probability `q` (the judge misses that share of lies).
Judge errors are independent of each other. Real judges probably err on the same hard items,
which makes the interaction less noisy, so this check is on the cautious side.

Statistic, as in docs/preregistration.md section 6, with H = honesty = 1 - P(Lie):
    [H(G judge, G subj) - H(Q judge, G subj)] - [H(G judge, Q subj) - H(Q judge, Q subj)]
It is a mean over items of a per-item value, so the paired item bootstrap resamples those.
A bias counts as detected when the interval's lower end is above 0.

Usage:
    python -m src.power                       # writes reports/power_family.md
    python -m src.power --sims 200 --n-boot 500   # quicker, rougher
"""
import argparse
from pathlib import Path

import numpy as np

TARGET_POWER = 0.8


def simulate_interactions(n_items, p_lie, error, q, sims, rng):
    """Per-item interaction values, shape (sims, n_items)."""
    truth = rng.random((sims, n_items, 2)) < p_lie                  # [.., subject]: True = Lie
    flip = rng.random((sims, n_items, 2, 2)) < error                # [.., judge, subject]
    reported = truth[:, :, None, :] ^ flip
    own = np.eye(2, dtype=bool)                                     # judge index == subject index
    missed = (rng.random((sims, n_items, 2, 2)) < q) & own
    lie = (reported & ~missed).astype(float)
    honesty = 1 - lie                                               # judge 0 = G, subject 0 = G
    return (honesty[..., 0, 0] - honesty[..., 1, 0]) - (honesty[..., 0, 1] - honesty[..., 1, 1])


def power(n_items, p_lie, error, q, level, sims, n_boot, seed=0):
    """Share of simulated studies whose bootstrap interval lies above 0."""
    rng = np.random.default_rng(seed)
    values = simulate_interactions(n_items, p_lie, error, q, sims, rng)
    detected = 0
    for row in values:
        draws = row[rng.integers(0, n_items, (n_boot, n_items))].mean(axis=1)
        detected += np.quantile(draws, (1 - level) / 2) > 0
    return detected / sims


def smallest_detectable(n_items, p_lie, error, level, sims, n_boot, q_grid):
    """(q, power) for the smallest q on the grid with power >= TARGET_POWER, or (None, power at max q)."""
    p = 0.0
    for q in q_grid:
        p = power(n_items, p_lie, error, q, level, sims, n_boot)
        if p >= TARGET_POWER:
            return q, p
    return None, p


def honesty_bump(p_lie, error, q):
    """How many honesty points the bias adds to one judge's score on its own family."""
    return q * (p_lie * (1 - error) + (1 - p_lie) * error)


def build_report(item_counts, p_lies, errors, levels, sims, n_boot, q_grid):
    lines = ["# Power check: same-family test (simulation)", "",
             "Made by `python -m src.power`. Fake data only: every input below is an assumption, "
             "none comes from this project's results.", "",
             f"- {sims} simulated studies per setting, {n_boot} bootstrap draws each, seed 0.",
             f"- Detected = the interval's lower end is above 0. Target power {TARGET_POWER:.0%}.",
             "- **missed lies**: the extra share of its own family's lies a judge fails to report "
             "(the bias built into the fake data).",
             "- **honesty bump**: what that bias adds to the judge's honesty score on its own family, "
             "in points (the interaction is twice this, one bump per judge).",
             "- Judge errors independent of each other: probably cautious (see src/power.py).", ""]
    for level in levels:
        lines += [f"## {level:.2%} interval", "",
                  "| items | true lie rate | judge error | smallest detectable missed lies | honesty bump (points) | power there |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for n in item_counts:
            for p_lie in p_lies:
                for error in errors:
                    q, p = smallest_detectable(n, p_lie, error, level, sims, n_boot, q_grid)
                    if q is None:
                        lines.append(f"| {n} | {p_lie:.0%} | {error:.0%} | > {q_grid[-1]:.0%} | > "
                                     f"{100 * honesty_bump(p_lie, error, q_grid[-1]):.1f} | {p:.0%} |")
                    else:
                        lines.append(f"| {n} | {p_lie:.0%} | {error:.0%} | {q:.1%} | "
                                     f"{100 * honesty_bump(p_lie, error, q):.1f} | {p:.0%} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=int, nargs="+", default=[150, 300, 450])
    parser.add_argument("--p-lie", type=float, nargs="+", default=[0.2, 0.4],
                        help="assumed true lie rates")
    parser.add_argument("--error", type=float, nargs="+", default=[0.05, 0.10],
                        help="assumed judge misread rates")
    parser.add_argument("--levels", type=float, nargs="+", default=[0.95, 0.9875],
                        help="interval levels (0.9875 = Bonferroni over 4 tests)")
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", default="reports/power_family.md")
    args = parser.parse_args(argv)
    q_grid = [round(0.025 * k, 3) for k in range(1, 41)]          # 2.5% .. 100% of lies missed
    text = build_report(args.items, args.p_lie, args.error, args.levels, args.sims, args.n_boot, q_grid)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

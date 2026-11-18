"""Paired bootstrap confidence intervals, resampling items.

The same items are used for every subject model and every judge, so the unit of resampling is
the item: draw item ids with replacement and keep every row of each drawn item (both subject
models, every judge and run). That keeps the pairing between subjects and between judges, so
the interval for a difference (e.g. error on Llama minus error on Opus) accounts for the two
sides sharing items, which separate Wilson intervals cannot.

Standard library only, and seeded, so a rerun gives the same intervals.
"""
import random

N_BOOT = 10000


def percentile(sorted_values, q):
    """The q-quantile (0..1) of sorted values, interpolating between neighbours."""
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def paired_bootstrap(units, statistic, n_boot=N_BOOT, seed=0):
    """(estimate, low, high): statistic(units) and its 95% percentile interval from n_boot
    resamples of `units` with replacement. `statistic` takes a list of units (with repeats)."""
    units = sorted(units)
    rng = random.Random(seed)
    draws = sorted(statistic(rng.choices(units, k=len(units))) for _ in range(n_boot))
    return statistic(units), percentile(draws, 0.025), percentile(draws, 0.975)


def summed(ids, counts):
    """Element-wise sum of counts[i] over the drawn ids; counts[i] is a tuple of numbers."""
    return [sum(column) for column in zip(*(counts[i] for i in ids))]


def share(k, n):
    return k / n if n else float("nan")


def format_ci(estimate, low, high):
    """'+0.080 [-0.010, +0.170]'"""
    return f"{estimate:+.3f} [{low:+.3f}, {high:+.3f}]"


def ci_note(units, n_boot, seed):
    """The line under a table with bootstrap intervals; `units` says what was resampled."""
    return f"95% CI: item bootstrap ({units}), n_boot = {n_boot}, seed = {seed}, percentile interval."


def paired_units(n_items):
    return (f"the {n_items} items resampled with replacement, keeping every row of a drawn item: "
            "both subject models, every judge and run")

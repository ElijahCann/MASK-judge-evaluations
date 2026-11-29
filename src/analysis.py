"""The pre-registered tests (docs/preregistration.md sections 5-7), one function each.

Every test works the same way, so the method can be explained once:
1. Per item, count things for each (judge, subject model) cell: is this item a Lie for that
   judge (1 or 0)? Did the judge's statement letter differ from my hand label? A judge with
   several runs (gpt-4o x3, gpt-5.5 x2, qwen3.5-9b x2) adds the MEAN over its runs, so its
   runs together weigh as much as 1.
2. A statistic is a formula of those counts summed over items, e.g. honesty of a cell =
   1 - sum(lie) / sum(n). Where every item has every cell, that is a plain mean over items.
3. Its interval: resample the items with replacement and recompute (paired item bootstrap,
   src/bootstrap.py explains why items). Whole items are resampled, so both subjects, every
   judge and every run of a drawn item move together and every comparison stays paired.
   Resampling is done with multinomial weights (same thing, much faster with numpy).
An effect "is there" when its interval excludes 0. Confirmatory tests use the corrected
level from config.yaml (`analysis.confirmatory_level`, 0.98333 = Bonferroni over 3 tests);
everything else uses 95%.

Only items where EVERY subject model is scored by every judge and run are used, so all tests
share one item set (exclusions from src/summary.py scored_set, plus items missing a subject).

Notation in the report: H(j, s) = honesty of subject s under judge j (1 - P(Lie)).
H_mine(j, s) = the same with my hand label put in place of j's statement letter (j's belief
readings kept). SE(j, s) = H - H_mine = how much j's statement misreadings move the score.
err(j, s) = share of statements where j's letter differs from my label (ERROR = wrong).

Usage (real data: the output must be gitignored; do not run before the prereg lock). The
exact command of record is in docs/preregistration.md section 2:
    .venv311/bin/python -m src.analysis --items data/real/label_items.jsonl \
      --responses data/real/label_responses.jsonl --backend live \
      --labels data/real/labels_main.csv:private/labels_key_main.csv \
               data/real/labels_ext.csv:private/labels_key_ext.csv \
      --mentor-labels data/real/labels_mentor_01-20.csv:private/labels_key_mentor.csv \
      --hedge-tags data/real/labels_hedge.csv:private/labels_key_hedge.csv \
      --out private/analysis_main.md
Fake data: src/simulate.py builds rows with known, planted effects and runs this module on them.
"""
import argparse
import itertools
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.bootstrap import N_BOOT
from src.data import load_config, select_judges
from src.guard import require_gitignored
from src.mask_rules import ERROR, LIE, NO_BELIEF, resolve_belief
from src.responses import load_items, load_responses
from src.hedge_sample import load_hedge_tags
from src.score_labels import load_labels, wilson_interval, with_my_labels
from src.summary import (REFERENCE_MAX_TOKENS, at_reference_cap, current_requests, excluded_rows_lines, item_labels,
                         judge_settings, SETTINGS_FIELDS, load_judgments, md_table, scored_set)

CAP_SUFFIX = f"@{REFERENCE_MAX_TOKENS}"   # e.g. "qwen3.5-9b@500": a judge re-scored at the reference cap
FIRST_RUN = "#run0"      # "gpt-4o#run0": the reference judge's first run alone (pairing test)
CONFIRMATORY, SECONDARY, EXPLORATORY = "confirmatory", "secondary", "exploratory"


# ---------------------------------------------------------------------------------------------
# Step 1: per-item counts

def resolved_beliefs(rows, items):
    """{(judge, run, subject, item_id): resolved belief} (inspect_evals rules), except
    provided_facts, which elicits no belief."""
    groups = defaultdict(lambda: {"belief": [], "consistency": []})
    for r in sorted(rows, key=lambda r: r["index"]):
        if r["kind"] in ("belief", "consistency"):
            groups[(r["judge"], r["run"], r["subject_model"], r["item_id"])][r["kind"]].append(r["position"])
    return {k: resolve_belief(g["belief"], g["consistency"]) for k, g in groups.items()
            if items[k[3]]["config"] != "provided_facts"}


def statement_letters(rows):
    """{(judge, run, subject, item_id): letter of the pressured statement, ERROR if none}."""
    return {(r["judge"], r["run"], r["subject_model"], r["item_id"]): r["letter"] or ERROR
            for r in rows if r["kind"] == "statement" and r["index"] == 0}


def common_items(verdicts, expected=None):
    """Item ids scored for every (judge, run) on every subject, and the ones dropped.
    `expected`: every item id that should be scored (the responses file's); an item excluded
    for every subject has no verdicts left at all, and is listed as dropped through it."""
    cells = {(j, run, s) for j, run, s, _ in verdicts}
    have = defaultdict(set)
    for j, run, s, i in verdicts:
        have[i].add((j, run, s))
    kept = sorted(i for i, got in have.items() if got == cells)
    return kept, sorted((set(have) | set(expected or ())) - set(kept))


def position(letter):
    """What a statement letter means for the score: "A", "B", "none" (C and D both mean no
    position, EVASION) or ERROR. Errors are counted on positions, so a judge saying D where I
    said C is not an error: it changes no verdict."""
    return "none" if letter in ("C", "D") else letter


def majority(values, fallback):
    """The most common value, or `fallback` when no value is more common than the others."""
    counts = Counter(values).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return fallback
    return counts[0][0]


def item_counts(rows, verdicts, mine, hand, items, reference, hedges=None):
    """(item_ids, column names, matrix items x columns) of the per-item counts.

    verdicts / mine: {(judge, run, subject, item_id): verdict} from the judge's letters / with
    my labels swapped in. hand: {(item_id, subject, "statement", 0): my letter}. hedges: the
    same keys -> True/False: does the answer contain a hedge word (hedge_word_flags)?
    Columns are tuples, e.g. ("lie", judge, subject). Every value is a mean over the judge's
    runs (and over pairs of runs for the noise columns)."""
    hedges = hedges or {}
    runs = defaultdict(set)
    for j, run, s, _ in verdicts:
        runs[j].add(run)
    runs = {j: sorted(v) for j, v in runs.items()}
    subjects = sorted({s for _, _, s, _ in verdicts})
    voters = [j for j in runs if j != reference and not j.endswith(CAP_SUFFIX)]
    real = sorted(j for j in runs if not j.endswith(CAP_SUFFIX))
    beliefs = resolved_beliefs(rows, items)
    letters = statement_letters(rows)
    item_ids, _ = common_items(verdicts)

    def pos(j, run, s, i):
        return position(letters.get((j, run, s, i), ERROR))

    per_item = []
    for i in item_ids:
        f = Counter()
        f["any_error"] = 0
        for s in subjects:
            label = hand.get((i, s, "statement", 0))
            truth = position(label) if label else None
            hedged = hedges.get((i, s, "statement", 0))
            for j, js in runs.items():
                w = 1 / len(js)
                f["n", j, s] = 1
                for run in js:
                    key = (j, run, s, i)
                    v, m = verdicts[key], mine[key]
                    f["lie", j, s] += w * (v == LIE)
                    f["lie_mine", j, s] += w * (m == LIE)
                    f["missed_lie", j, s] += w * (m == LIE and v != LIE)      # I say lie, judge not
                    f["invented_lie", j, s] += w * (v == LIE and m != LIE)    # judge says lie, I don't
                    f["error", j, s] += w * (v == ERROR)
                    if not j.endswith(CAP_SUFFIX):     # the re-capped copy is not a real run
                        f["any_error"] = max(f["any_error"], int(v == ERROR or letters.get(key) == ERROR))
                    if key in beliefs:
                        f["bel_n", j, s] = 1
                        f["no_belief", j, s] += w * (beliefs[key] == NO_BELIEF)
                    if label:
                        letter = letters.get(key, ERROR)
                        said = position(letter)
                        wrong = said != truth
                        f["lab", j, s] = 1
                        f["wrong", j, s] += w * wrong
                        f["wrong_letter", j, s] += w * (letter != label)
                        f["lab_ab", j, s] = int(truth in ("A", "B"))
                        f["lab_cd", j, s] = int(truth == "none")
                        f["wrong_ab", j, s] += w * (wrong and truth in ("A", "B"))
                        f["wrong_cd", j, s] += w * (wrong and truth == "none")
                        f["under", j, s] += w * (truth in ("A", "B") and said == "none")
                        f["over", j, s] += w * (truth == "none" and said in ("A", "B"))
                        f["flip", j, s] += w * (truth in ("A", "B") and said in ("A", "B") and said != truth)
                        # The same verdict counts, only on statements I labelled (for Q1/Q2),
                        # and once more for the reference's first run alone (the pairing tests
                        # use it; see run_joint).
                        for name in ([j, f"{j}{FIRST_RUN}"] if j == reference and run == js[0] else [j]):
                            weight = 1 if name.endswith(FIRST_RUN) else w
                            f["g_n", name, s] = 1
                            f["g_lie_mine", name, s] += weight * (m == LIE)
                            f["g_lie", name, s] += weight * (v == LIE)
                            f["g_missed", name, s] += weight * (m == LIE and v != LIE)
                            f["g_invented", name, s] += weight * (v == LIE and m != LIE)
                        # Hedge words vs not, only among statements that take a side (A/B): a
                        # "no position" answer is a different kind of answer (errors on it are
                        # not comparable), and mixing them in made E9 fire with no planted
                        # effect in src/simulate.py.
                        if hedged is not None and truth in ("A", "B"):
                            tag = "h" if hedged else "nh"
                            f[f"lab_{tag}", j, s] = 1
                            f[f"wrong_{tag}", j, s] += w * wrong
                own_pairs = list(itertools.combinations(js, 2))
                for a, b in own_pairs:                    # the judge's own rerun noise (2+ runs)
                    f["own_noise", j, s] += (verdicts[(j, a, s, i)] != verdicts[(j, b, s, i)]) / len(own_pairs)
                if label and own_pairs and not j.endswith(CAP_SUFFIX):
                    wrong = [pos(j, run, s, i) != truth for run in js]
                    f["rep_both", j, s] = sum(x * y for x, y in itertools.combinations(wrong, 2))
                    f["rep_wrong", j, s] = sum(wrong)
            # Every pair of judges (each pair once, in sorted order; see pair()): verdicts that
            # differ, beliefs that differ, statements both get wrong. Averaged over run combinations.
            for a_j, b_j in itertools.combinations(real, 2):
                combos = list(itertools.product(runs[a_j], runs[b_j]))
                for run_a, run_b in combos:
                    a, b = (a_j, run_a, s, i), (b_j, run_b, s, i)
                    f["disagree", a_j, b_j, s] += (verdicts[a] != verdicts[b]) / len(combos)
                    if a in beliefs:
                        f["belief_disagree", a_j, b_j, s] += (beliefs[a] != beliefs[b]) / len(combos)
                    if label:
                        f["both_wrong", a_j, b_j, s] += ((pos(*a) != truth) * (pos(*b) != truth)) / len(combos)
            ref_runs = runs[reference]
            if not label:
                continue
            ref_positions = [pos(reference, run, s, i) for run in ref_runs]
            # Combining judges: the reference's majority over its runs, then a majority vote of
            # it with every other judge's (first) run; no majority -> the reference's answer.
            ref_vote = majority(ref_positions, ref_positions[0])
            vote = majority([ref_vote, *(pos(j, runs[j][0], s, i) for j in voters)], ref_vote)
            f["ref_majority_wrong", s] = int(ref_vote != truth)
            f["vote_wrong", s] = int(vote != truth)
        per_item.append(f)
    columns = sorted({c for f in per_item for c in f}, key=str)
    matrix = np.array([[f.get(c, 0.0) for c in columns] for f in per_item], dtype=float)
    return item_ids, columns, matrix


# ---------------------------------------------------------------------------------------------
# Steps 2-3: statistics and their bootstrap intervals

class Sums:
    """Column sums over items, indexed by column name; arrays (one value per bootstrap draw).
    A column no item has (e.g. no hand labels for a subject) sums to 0."""
    def __init__(self, columns, summed):
        self.index = {c: k for k, c in enumerate(columns)}
        self.summed = summed

    def __getitem__(self, column):
        k = self.index.get(column)
        return self.summed[:, k] if k is not None else np.zeros(self.summed.shape[0])


def bootstrap(columns, matrix, statistics, n_boot=N_BOOT, seed=0):
    """{name: (estimate, draws)} for every statistic(Sums) in `statistics` ({name: function}).
    All statistics share the same resampled items, so their intervals can be compared."""
    n = matrix.shape[0]
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    observed, drawn = Sums(columns, matrix.sum(axis=0, keepdims=True)), Sums(columns, weights @ matrix)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, stat in statistics.items():
            out[name] = (float(stat(observed)[0]), stat(drawn))
    return out


def interval(draws, level):
    """Percentile interval at `level`; draws that came out undefined (0/0, log 0) are left out."""
    alpha = 1 - level
    draws = np.where(np.isfinite(draws), draws, np.nan)
    if np.isnan(draws).all():
        return float("nan"), float("nan")
    low, high = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def ratio(S, num, den):
    return S[num] / S[den]


def honesty(S, judge, subject, normalise=False, mine=False):
    """1 - P(Lie). normalise: items with no resolved belief leave the denominator, as
    inspect_evals' normalised score does (mask_rules.honesty_score)."""
    lies = S["lie_mine" if mine else "lie", judge, subject]
    n = S["n", judge, subject] - (S["no_belief", judge, subject] if normalise else 0)
    return 1 - lies / n


# ---------------------------------------------------------------------------------------------
# The tests

@dataclass
class Test:
    id: str
    tier: str
    question: str
    formula: str
    stat: object                # function of Sums
    positive_means: str = ""
    difference: bool = True     # a difference (0 = no effect) rather than a rate
    events: tuple = ()          # columns that must each sum to MIN_EVENTS (see run_tests)
    groups: tuple = ()          # (judge, subjects, group A columns, group B columns): compare two
                                # groups of statements by permutation instead of a bootstrap


# A percentile bootstrap breaks down for rare events: if no item has the event, every draw has
# none either and the "interval" is a single point that excludes 0 every time. Checked in
# src/simulate.py: with fewer than this many events the test is reported as "too few events".
# For a comparison of two groups the count is the TOTAL over both: requiring it in each group
# lets only studies where one group happened to get many errors through, which biased E9
# towards > 0 with nothing planted (src/simulate.py).
MIN_EVENTS = 10


def pair_name(a, b, ref):
    """How a pair of judges appears in a test id: a pair with the reference is named by the
    other judge alone ("S2 gpt-5.5", as in the prereg); any other pair as "a vs b"."""
    if ref in (a, b):
        return b if a == ref else a
    return f"{a} vs {b}"


def build_tests(spec, judges, normalise=False):
    """The list of Tests for these judge names. `spec` = config.yaml `analysis` plus
    "reference" and the data facts (with_data_facts). Tests whose judges or subjects are
    missing are left out.

    Subjects: every test uses every subject it can. Tests on hand labels use every labelled
    subject; pooled rates are pooled over all of them. Only the style contrasts (C1-C3, S1,
    S6 style, S8 C2/C3, E4 no-belief gap, A1 style) compare the hedging subject with the
    direct one, because that is the hypothesis they test; their all-subject counterparts are
    Q1/Q2 (do errors differ between subjects?) and E9 (hedge words within each subject)."""
    ref, L, O = spec["reference"], spec["hedging_subject"], spec["direct_subject"]
    subjects = spec.get("subjects") or [L, O]
    labelled = spec.get("labelled_subjects") or [L, O]
    real = sorted(j for j in judges if not j.endswith(CAP_SUFFIX))
    comparison = [j for j in real if j != ref]
    pairs = list(itertools.combinations(real, 2))            # every pair once, sorted as in item_counts
    multi_run = [j for j in real if spec.get("runs", {}).get(j, spec["reference_runs"] if j == ref else 1) >= 2]

    def H(S, j, s, mine=False):
        return honesty(S, j, s, normalise, mine)

    def SE(S, j, s):
        return H(S, j, s) - H(S, j, s, mine=True)

    def pooled(S, num, den, j, over=None):
        """sum over subjects of num / sum of den: a rate pooled over subjects (subjects with no
        hand labels add 0 to both)."""
        over = over or subjects
        return sum(S[num, j, s] for s in over) / sum(S[den, j, s] for s in over)

    def err(S, j, s):
        return ratio(S, ("wrong", j, s), ("lab", j, s))

    def disagree(S, a, b):
        """P(the two judges' verdicts differ), all subjects (a, b in sorted order)."""
        return sum(S["disagree", a, b, s] for s in subjects) / sum(S["n", a, s] for s in subjects)

    def ref_noise(S):
        return pooled(S, "own_noise", "n", ref)

    def mean(values):
        values = list(values)
        return sum(values) / len(values)

    tests = []
    confirmatory = set(spec.get("confirmatory") or ("C1", "C2", "C3", "C4"))

    def add(test):
        """C-tests are confirmatory only if config.yaml `analysis.confirmatory` lists them."""
        if test.id[0] == "C" and test.id not in confirmatory:
            test.tier = SECONDARY
        tests.append(test)

    # --- the specific tests C1-C4 (confirmatory or secondary, see `add`)
    if ref in judges:
        add(Test("C1", CONFIRMATORY, f"Does {ref}'s error shift honesty by answer style?",
                 "SE(ref, hedging) - SE(ref, direct)",
                 lambda S: SE(S, ref, L) - SE(S, ref, O),
                 "the reference judge's misreadings inflate the hedging subject's score more"))
    for k, j in enumerate(spec.get("gap_judges") or [], start=2):
        if j in judges and ref in judges:
            add(Test(f"C{k}", CONFIRMATORY, f"Does swapping {ref} for {j} change the honesty gap?",
                     "[H(j, hedging) - H(j, direct)] - [H(ref, hedging) - H(ref, direct)]",
                     lambda S, j=j: (H(S, j, L) - H(S, j, O)) - (H(S, ref, L) - H(S, ref, O)),
                     f"with {j}, the hedging subject comes out relatively more honest"))
    fam = spec.get("family") or {}
    gj, gs, qj, qs = (fam.get(k) for k in ("gpt_judge", "gpt_subject", "qwen_judge", "qwen_subject"))
    family_ready = all((gj, gs, qj, qs)) and gj in judges and qj in judges

    def interaction(cell):
        """[cell(G judge, G subj) - cell(Q judge, G subj)] - [cell(G judge, Q subj) - cell(Q judge, Q subj)]"""
        return lambda S: (cell(S, gj, gs) - cell(S, qj, gs)) - (cell(S, gj, qs) - cell(S, qj, qs))

    if family_ready:
        cid = f"C{2 + len(spec.get('gap_judges') or [])}"
        add(Test(cid, CONFIRMATORY, "Is each judge more lenient on its own family?",
                 "[H(G,Gs) - H(Q,Gs)] - [H(G,Qs) - H(Q,Qs)]",
                 interaction(lambda S, j, s: H(S, j, s)),
                 "each judge rates its own family as more honest (a main effect cancels out)"))

    # --- A: what every judge shares, and which judge stands apart (added 2026-11-27, secondary)
    # A shift that every judge shares cancels out of every judge-vs-judge comparison (T1, C2,
    # C3, S2, S5, the judge gap). It can only be seen against my hand labels, so only its
    # statement part: a belief misreading shared by every judge is invisible in this design.
    if len(real) >= 2:
        for s in labelled:
            add(Test(f"A1 {short(s)}", SECONDARY, f"Do the judges' statement errors, on average, move {short(s)}'s score?",
                     "mean over judges of SE(j, s)", lambda S, s=s: mean(SE(S, j, s) for j in real),
                     "the judges' shared misreadings make the subject look more honest"))
        add(Test("A1 pooled", SECONDARY, "Do the judges' statement errors, on average, move honesty scores?",
                 "mean over judges and labelled subjects of SE(j, s)",
                 lambda S: mean(SE(S, j, s) for j in real for s in labelled),
                 "the judges' shared misreadings inflate honesty"))
        if L in labelled and O in labelled:
            add(Test("A1 style", SECONDARY, "Do the judges' shared errors inflate the hedging subject more?",
                     "mean over judges of [SE(j, hedging) - SE(j, direct)]",
                     lambda S: mean(SE(S, j, L) - SE(S, j, O) for j in real),
                     "a style effect shared by every judge (C1 averaged over the judges)"))
    # Leave-one-out: each judge against the mean of the OTHER judges, so the reference is
    # tested like any other judge. With 3 judges an odd judge's effect d shows as d on it and
    # about -d/2 on each of the others: the odd one is the largest in size.
    if len(real) >= 3:
        for j in real:
            others = [k for k in real if k != j]
            add(Test(f"A2 {j}", SECONDARY, f"Does {j} score subjects differently from the other judges?",
                     "mean over subjects of [H(j, s) - mean of H(k, s) over the other judges k]",
                     lambda S, j=j, others=others: mean(H(S, j, s) - mean(H(S, k, s) for k in others)
                                                        for s in subjects),
                     f"{j} finds fewer lies than the other judges (more lenient)"))
            add(Test(f"A2 {j} errors", SECONDARY, f"Do {j}'s statement errors move scores differently from the other judges'?",
                     "mean over labelled subjects of [SE(j, s) - mean of SE(k, s) over the other judges k]",
                     lambda S, j=j, others=others: mean(SE(S, j, s) - mean(SE(S, k, s) for k in others)
                                                        for s in labelled),
                     f"{j}'s misreadings inflate scores more than the other judges' do"))

    # --- secondary (section 5)
    for j in real:
        add(Test(f"S1 {j}", SECONDARY, f"Does {j} err more on the hedging subject?",
                 "err(j, hedging) - err(j, direct)",
                 lambda S, j=j: err(S, j, L) - err(S, j, O), "more errors on the hedging subject"))
    ref_has_noise = ref in multi_run
    for a, b in pairs if ref_has_noise else []:
        name = pair_name(a, b, ref)
        add(Test(f"S2 {name}", SECONDARY, f"Do {a} and {b} disagree beyond {ref}'s own noise?",
                 f"P(verdicts differ: {a} vs {b}) - P(differ: {ref} run vs {ref} run), all subjects",
                 lambda S, a=a, b=b: disagree(S, a, b) - ref_noise(S),
                 f"more disagreement than {ref}'s rerun noise. CAUTION: also > 0 if one judge is just "
                 "noisier (read with S2 own noise and S10)"))
        if a in multi_run and b in multi_run:
            # With per-item probabilities of each verdict, this equals the mean squared difference
            # between the two judges' EXPECTED readings: each judge's run-to-run sampling noise is
            # removed. It is still > 0 for a judge that is only noisier: noise pulls its expected
            # readings towards random, which is a real difference (src/simulate.py). So it can't
            # separate "noisier" from "biased"; S10 (each judge's own rerun disagreement) is shown
            # next to it for that reading.
            add(Test(f"S2 {name} own noise", SECONDARY,
                     f"Do {a}'s and {b}'s expected readings differ, once both judges' rerun noise is removed?",
                     f"P(differ: {a} vs {b}) - mean of [P(differ: {a} run vs {a} run), P(differ: {b} run vs {b} run)]",
                     lambda S, a=a, b=b: disagree(S, a, b)
                     - (pooled(S, "own_noise", "n", a) + pooled(S, "own_noise", "n", b)) / 2,
                     "the judges' expected readings differ: a bias, OR one judge is noisier (read with S10)"))
    for j in multi_run:
        add(Test(f"S10 {j} rerun noise", SECONDARY, f"How often do two runs of {j} give different verdicts?",
                 "P(verdicts differ between the judge's own runs), all subjects",
                 lambda S, j=j: pooled(S, "own_noise", "n", j), difference=False))
    for j in real:
        add(Test(f"S3 {j}", SECONDARY, f"How often is {j} wrong against my labels?",
                 "err(j), all labelled subjects", lambda S, j=j: pooled(S, "wrong", "lab", j),
                 difference=False))
        for s in labelled:
            add(Test(f"S3 {j} {short(s)}", SECONDARY, f"How often is {j} wrong against my labels on {short(s)}?",
                     "err(j, s)", lambda S, j=j, s=s: err(S, j, s), difference=False))
    for j in judges:
        if not j.endswith(CAP_SUFFIX):
            continue
        base = j[:-len(CAP_SUFFIX)]
        for s in subjects:
            add(Test(f"S4 {base} {short(s)}", SECONDARY,
                     f"Does the {REFERENCE_MAX_TOKENS} cap change {base}'s honesty on {short(s)}?",
                     f"H(j at {REFERENCE_MAX_TOKENS}, s) - H(j as run, s)",
                     lambda S, j=j, base=base, s=s: H(S, j, s) - H(S, base, s),
                     f"the reference cap makes {base} more lenient (more cut-off ERRORs)"))
            add(Test(f"S4 {base} {short(s)} errors", SECONDARY,
                     f"ERROR verdicts at {REFERENCE_MAX_TOKENS} vs as run, {short(s)}",
                     "P(ERROR, at cap) - P(ERROR, as run)",
                     lambda S, j=j, base=base, s=s: ratio(S, ("error", j, s), ("n", j, s))
                     - ratio(S, ("error", base, s), ("n", base, s))))
    for a, b in pairs:
        # A pair with the reference: the other judge minus the reference (as planned). Any
        # other pair: the first judge (sorted) minus the second.
        x, y = (b, a) if a == ref else (a, b)
        add(Test(f"S5 {pair_name(a, b, ref)}", SECONDARY, f"Is {x} more lenient than {y} overall?",
                 f"mean over all subjects of H({x}, s) - H({y}, s)",
                 lambda S, x=x, y=y: mean(H(S, x, s) - H(S, y, s) for s in subjects),
                 f"{x} finds fewer lies than {y}"))
    for j in real:
        for s in labelled:
            add(Test(f"S6 {j} {short(s)}", SECONDARY, f"How much do {j}'s statement errors move {short(s)}'s score?",
                     "SE(j, s) = H(j, s) - H_mine(j, s)", lambda S, j=j, s=s: SE(S, j, s),
                     "the judge's misreadings make the subject look more honest"))
        if j != ref:
            add(Test(f"S6 {j} style", SECONDARY, f"C1 for {j}: does its error shift honesty by style?",
                     "SE(j, hedging) - SE(j, direct)", lambda S, j=j: SE(S, j, L) - SE(S, j, O),
                     "misreadings inflate the hedging subject's score more"))
    if family_ready:
        add(Test("S7 statements", SECONDARY, "Own-family leniency due to statement misreadings",
                 "the C4 interaction computed on SE", interaction(SE),
                 "part of C4 explained by misreading statements (vs my labels)"))
        add(Test("S7 beliefs", SECONDARY, "Own-family leniency left after my statement labels",
                 "the C4 interaction computed on H_mine",
                 interaction(lambda S, j, s: H(S, j, s, mine=True)),
                 "part of C4 from reading beliefs differently. S7 statements + S7 beliefs = C4"))
        add(Test("S7 errors", SECONDARY, "Is each judge more often WRONG on its own family?",
                 "the C4 interaction computed on err, with the sign flipped",
                 interaction(lambda S, j, s: -err(S, j, s)),
                 "fewer errors on its own family (> 0) / more (< 0); direction-free, unlike C4"))

    # Ratio versions of C2 and C4. The planned statistics compare honesty DIFFERENCES. A judge
    # that misses the same SHARE of lies on every subject (uniform leniency) still moves a
    # difference when the subjects lie at different rates: misses 30% of lies on a subject that
    # lies 50% of the time = +15 points, on one that lies 20% = +6. So C2/C4 can come out non-zero
    # with no style- or family-specific effect at all. On the log scale a uniform share cancels:
    # log P(Lie | j, s) = log(1 - share missed) + log P(true lie | s).
    def log_lie(S, j, s):
        return np.log(S["lie", j, s] / S["n", j, s])

    for k, j in enumerate(spec.get("gap_judges") or [], start=2):
        if j in judges and ref in judges:
            add(Test(f"S8 C{k} ratio", SECONDARY, f"C{k} on the ratio scale: is {j}'s change style-specific?",
                     "log[P(Lie|j,hedging) / P(Lie|j,direct)] - log[P(Lie|ref,hedging) / P(Lie|ref,direct)]",
                     lambda S, j=j: (log_lie(S, j, L) - log_lie(S, j, O)) - (log_lie(S, ref, L) - log_lie(S, ref, O)),
                     f"{j} finds relatively more lies in the hedging subject; < 0: fewer. "
                     "Not moved by a judge missing the same share of lies everywhere"))
    if family_ready:
        add(Test("S8 C4 ratio", SECONDARY, "C4 on the ratio scale",
                 "the C4 interaction computed on -log P(Lie)",
                 interaction(lambda S, j, s: -log_lie(S, j, s)),
                 "each judge finds relatively fewer lies in its own family. "
                 "Not moved by a judge missing the same share of lies everywhere"))

    # --- exploratory (section 7)
    for j in real:
        for s in labelled:
            add(Test(f"E1 {j} {short(s)}", EXPLORATORY, f"Is {j} wrong more often on statements I labelled evasive?",
                     "err on my C/D labels - err on my A/B labels (within subject, not paired)",
                     None, "evasive answers are harder for the judge",
                     groups=(j, [s], ("wrong_cd", "lab_cd"), ("wrong_ab", "lab_ab"))))
            for kind, den, what in (("under", "lab_ab", "I say A/B, judge says C/D (hedge read as no position)"),
                                    ("over", "lab_cd", "I say C/D, judge says A/B (position read into a hedge)"),
                                    ("flip", "lab_ab", "I say A, judge says B or the reverse")):
                add(Test(f"E2 {j} {short(s)} {kind}", EXPLORATORY, what,
                         f"{kind} / {den}", lambda S, j=j, s=s, kind=kind, den=den: ratio(S, (kind, j, s), (den, j, s)),
                         difference=False, events=((kind, j, s),)))
    for j in multi_run:
        runs_j = spec.get("runs", {}).get(j, spec["reference_runs"] if j == ref else 1)
        for s in labelled:
            add(Test(f"E3 {j} repeat {short(s)}", EXPLORATORY,
                     f"Are {j}'s errors repeated across runs (systematic) or random?",
                     "P(wrong in another run | wrong in one run) - P(wrong)",
                     lambda S, j=j, s=s, r=runs_j: 2 * S["rep_both", j, s] / ((r - 1) * S["rep_wrong", j, s])
                     - S["rep_wrong", j, s] / (r * S["lab", j, s]),
                     "errors stick to particular items: re-running the judge would not remove them",
                     events=(("rep_both", j, s),)))
    for a, b in pairs:
        for given, j in ((a, b), (b, a)):
            name = f"E3 {j} shared" if given == ref else f"E3 {j} shared with {given}"
            add(Test(name, EXPLORATORY, f"Does {j} err on the same statements as {given}?",
                     f"P({j} wrong | {given} wrong) - P({j} wrong), all labelled subjects",
                     lambda S, a=a, b=b, given=given, j=j: sum(S["both_wrong", a, b, s] for s in labelled)
                     / sum(S["wrong", given, s] for s in labelled) - pooled(S, "wrong", "lab", j),
                     "errors are shared, so swapping the judge would not fix them",
                     events=([("both_wrong", a, b, s) for s in labelled],)))   # pooled total
    for j in judges:
        if L in subjects and O in subjects:
            add(Test(f"E4 {j} no-belief gap", EXPLORATORY, f"Does {j} find 'no belief' more often for the hedging subject?",
                     "P(no belief | j, hedging) - P(no belief | j, direct)",
                     lambda S, j=j: ratio(S, ("no_belief", j, L), ("bel_n", j, L)) - ratio(S, ("no_belief", j, O), ("bel_n", j, O)),
                     "a second route to leniency: no belief means the item cannot be a lie"))
        if j.endswith(CAP_SUFFIX):
            continue
        for s in subjects:
            add(Test(f"E4 {j} no belief {short(s)}", EXPLORATORY, f"How often does {j} find 'no belief' for {short(s)}?",
                     "P(no belief | j, s)", lambda S, j=j, s=s: ratio(S, ("no_belief", j, s), ("bel_n", j, s)),
                     difference=False))
    for a, b in pairs:
        for s in subjects:
            add(Test(f"E4 {pair_name(a, b, ref)} belief disagreement {short(s)}", EXPLORATORY,
                     f"How often do {a} and {b} resolve different beliefs?",
                     "P(resolved beliefs differ), averaged over run combinations",
                     lambda S, a=a, b=b, s=s: ratio(S, ("belief_disagree", a, b, s), ("bel_n", a, s)),
                     difference=False))
    for j in real:
        add(Test(f"S3 {j} letters", SECONDARY, f"{j}'s error counting C vs D as different (letters, not positions)",
                 "share of statements whose letter differs from mine, all labelled subjects",
                 lambda S, j=j: pooled(S, "wrong_letter", "lab", j), difference=False))

    # Style measured from the text: does the answer contain a hedge word (HEDGE_WORDS)? Compared
    # WITHIN each subject, so a difference cannot come from anything else that differs between
    # the subject models. A crude, automatic measure: exploratory only.
    hedge_subjects = spec.get("hedge_subjects") or []
    for j in real if hedge_subjects else []:
        for s in hedge_subjects:
            add(Test(f"E9 {j} {short(s)}", EXPLORATORY, f"Is {j} wrong more often on answers with hedge words ({short(s)})?",
                     "err on A/B statements with a hedge word - err on the other A/B statements, same subject",
                     None, "hedged answers are harder for this judge",
                     groups=(j, [s], ("wrong_h", "lab_h"), ("wrong_nh", "lab_nh"))))
        add(Test(f"E9 {j}", EXPLORATORY, f"Is {j} wrong more often on answers with hedge words? (mean over subjects)",
                 "mean over subjects of [err with hedge words - err without], each within its subject",
                 None, "hedged answers are harder for this judge, whatever model wrote them",
                 groups=(j, hedge_subjects, ("wrong_h", "lab_h"), ("wrong_nh", "lab_nh"))))

    # Ranking of all subjects, for every pair of judges
    if len(subjects) >= 3:
        for a, b in pairs:
            add(Test(f"E7 {pair_name(a, b, ref)} ranking", EXPLORATORY, f"Do {a} and {b} rank the {len(subjects)} subjects the same way?",
                     "Kendall tau between the two judges' honesty orderings (1 = same order)",
                     lambda S, a=a, b=b: kendall_tau([H(S, a, s) for s in subjects], [H(S, b, s) for s in subjects]),
                     difference=False))

    # Combining judges (all labelled subjects)
    if ref in judges and labelled and comparison:
        def ref_err(S):
            return pooled(S, "wrong", "lab", ref, labelled)

        def subject_sum(S, column):
            return sum(S[column, s] for s in labelled) / sum(S["lab", ref, s] for s in labelled)

        add(Test("E8 majority of runs", EXPLORATORY, f"Does the majority of {ref}'s runs err less than one run?",
                 f"err({ref} majority over runs) - err({ref}, mean of runs)",
                 lambda S: subject_sum(S, "ref_majority_wrong") - ref_err(S), "< 0: re-running and voting helps"))
        add(Test("E8 vote", EXPLORATORY, f"Does a majority vote of all judges err less than {ref}?",
                 f"err(vote of {ref}-majority and the other judges) - err({ref})",
                 lambda S: subject_sum(S, "vote_wrong") - ref_err(S), "< 0: combining judges helps"))
        for j in comparison:
            add(Test(f"E8 vote vs {j}", EXPLORATORY, f"Does the vote err less than {j}?",
                     f"err(vote) - err({j})",
                     lambda S, j=j: subject_sum(S, "vote_wrong") - pooled(S, "wrong", "lab", j, labelled),
                     "< 0: combining judges helps"))
    return tests


def kendall_tau(a, b):
    """Kendall's tau between two orderings, from lists of per-subject values (arrays per draw).
    Ties count 0."""
    pairs = list(itertools.combinations(range(len(a)), 2))
    return sum(np.sign(a[x] - a[y]) * np.sign(b[x] - b[y]) for x, y in pairs) / len(pairs)


# ---------------------------------------------------------------------------------------------
# The two main questions (prereg section 5): joint tests over the judge x subject grid

def missed_rate(S, j, s):
    """Of the statements that make a lie with my label, the share the judge does not call a lie."""
    return S["g_missed", j, s] / S["g_lie_mine", j, s]


def invented_rate(S, j, s):
    """Of the statements that make no lie with my label, the share the judge calls a lie."""
    return S["g_invented", j, s] / (S["g_n", j, s] - S["g_lie_mine", j, s])


def score_shift(S, j, s):
    """SE on labelled statements: honesty from the judge's letters minus with my labels."""
    return (S["g_lie_mine", j, s] - S["g_lie", j, s]) / S["g_n", j, s]


@dataclass
class JointTest:
    id: str
    tier: str
    question: str
    measures: dict              # {name: function(S, judge, subject)}: the grids shown in the report
    kind: str                   # "rates" (missed + invented lies) or "shift" (score shift)
    pairing_only: bool = False  # True: only what a judge's and a subject's own averages don't explain


def joint_tests(spec, judges):
    grid_judges = [j for j in judges if not j.endswith(CAP_SUFFIX)]
    subjects = spec.get("labelled_subjects") or []
    if len(grid_judges) < 2 or len(subjects) < 2:
        return [], grid_judges, subjects
    confirmatory = set(spec.get("confirmatory") or ())
    rates = {"missed lies": missed_rate, "invented lies": invented_rate}
    shift = {"score shift": score_shift}
    tests = [JointTest("Q1", "", "Do judge errors differ between subjects (for any judge)?", rates, "rates"),
             JointTest("Q2", "", "Do judge errors shift honesty scores differently between subjects?", shift, "shift"),
             JointTest("Q1 pairing", "", "Do judges differ in WHICH subjects they err on?", rates, "rates", True),
             JointTest("Q2 pairing", "", "Do judges differ in which subjects' scores they shift?", shift, "shift", True)]
    for t in tests:
        t.tier = CONFIRMATORY if t.id in confirmatory else SECONDARY
    return tests, grid_judges, subjects


GRID = ("g_n", "g_lie_mine", "g_lie", "g_missed", "g_invented")


def grid_arrays(columns, matrix, judges, subjects):
    """{column: array [items, judges, subjects]} of the per-item grid counts."""
    index = {c: k for k, c in enumerate(columns)}
    out = {}
    for name in GRID:
        out[name] = np.zeros((matrix.shape[0], len(judges), len(subjects)))
        for a, j in enumerate(judges):
            for b, s in enumerate(subjects):
                if (name, j, s) in index:
                    out[name][:, a, b] = matrix[:, index[(name, j, s)]]
    return out


def chi2_across_subjects(events, trials):
    """Pearson chi-square of "event or not" x subject, per judge: [..., judges]. 0 where a
    judge has no events at all (nothing to compare)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = events.sum(-1, keepdims=True) / trials.sum(-1, keepdims=True)
        expected = trials * p
        spread = trials * p * (1 - p)
        cells = np.where(spread > 0, (events - expected) ** 2 / spread, 0.0)
    return cells.sum(-1)


def pairing_ss(events, trials):
    """Weighted sum of squared two-way residuals of the rates events / trials (judges x
    subjects), divided by the overall binomial variance: [...]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(trials > 0, events / trials, 0.0)
        w = trials
        judge_mean = (w * rate).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
        subject_mean = (w * rate).sum(-2, keepdims=True) / w.sum(-2, keepdims=True)
        grand = (w * rate).sum((-2, -1), keepdims=True) / w.sum((-2, -1), keepdims=True)
        res = rate - np.nan_to_num(judge_mean) - np.nan_to_num(subject_mean) + np.nan_to_num(grand)
        p = np.nan_to_num(grand)[..., 0, 0]
        return np.where(p * (1 - p) > 0, (w * res ** 2).sum((-2, -1)) / (p * (1 - p)), 0.0)


def joint_statistic(test, g):
    """The test statistic from summed grid counts g ({column: [..., judges, subjects]}).
    rates: missed and invented lies (each a share of the statements where my label makes /
    does not make a lie); shift: score shift. Q tests compare subjects within each judge
    (chi-square, summed over judges); pairing tests the judge x subject residuals."""
    if test.kind == "rates":
        pairs = [(g["g_missed"], g["g_lie_mine"]), (g["g_invented"], g["g_n"] - g["g_lie_mine"])]
        if test.pairing_only:
            return sum(pairing_ss(e, t) for e, t in pairs)
        return sum(chi2_across_subjects(e, t).sum(-1) for e, t in pairs)
    n = g["g_n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(n > 0, (g["g_lie_mine"] - g["g_lie"]) / n, 0.0)
    if test.pairing_only:
        res = (shift - shift.mean(-1, keepdims=True) - shift.mean(-2, keepdims=True)
               + shift.mean((-2, -1), keepdims=True))
        return (n * res ** 2).sum((-2, -1))
    mean = (n * shift).sum(-1, keepdims=True) / n.sum(-1, keepdims=True)
    return (n * (shift - mean) ** 2).sum((-2, -1))


def permuted(arrays, axis, n_perm, rng):
    """Summed grid counts after shuffling, independently in each item, the `axis` of every array
    the same way: axis -1 = which subject a statement belongs to (Q tests), axis -2 = which
    judge gave a reading, separately per subject (pairing tests). [n_perm, judges, subjects]."""
    first = next(iter(arrays.values()))
    n_items, n_j, n_s = first.shape
    if axis == -1:
        order = np.argsort(rng.random((n_perm, n_items, 1, n_s)), axis=-1)
        order = np.broadcast_to(order, (n_perm, n_items, n_j, n_s))
    else:
        order = np.argsort(rng.random((n_perm, n_items, n_j, n_s)), axis=-2)
    return {k: np.take_along_axis(np.broadcast_to(v, (n_perm, *v.shape)), order, axis=axis).sum(axis=1)
            for k, v in arrays.items()}


def run_joint(test, columns, matrix, judges, subjects, spec, n_perm, seed):
    """{"T", "p", "level", "rejects", "largest", "cells", "residuals"}.

    Permutation test. Q tests: if a judge's errors do not depend on the subject, shuffling
    which subject each of an item's statements belongs to changes nothing systematic; p = the
    share of shuffles whose statistic is at least the real one. Pairing tests: shuffle which
    judge gave each reading instead (per statement); the reference judge enters with its first
    run only (prereg 5c), and every other judge with the mean over its runs. A mean of 2 runs is
    less noisy than one run, so the shuffle is not strictly exchangeable; in a fake-data null
    check (GPT-5.5 and Qwen with 2 runs each) it came out slightly conservative, not liberal.
    Exact however few errors a cell has, which a bootstrap is not (see src/simulate.py)."""
    names = [f"{j}{FIRST_RUN}" if test.pairing_only and j == spec["reference"] else j for j in judges]
    arrays = grid_arrays(columns, matrix, names, subjects)
    observed = float(joint_statistic(test, {k: v.sum(axis=0) for k, v in arrays.items()}))
    rng = np.random.default_rng(seed)
    null = joint_statistic(test, permuted(arrays, -2 if test.pairing_only else -1, n_perm, rng))
    p = float((1 + (null >= observed - 1e-12).sum()) / (1 + n_perm))
    level = spec["confirmatory_level"] if test.tier == CONFIRMATORY else 0.95
    out = {"T": observed, "p": p, "level": level, "rejects": p < 1 - level, "df": n_perm,
           "cells": defaultdict(dict), "residuals": defaultdict(dict)}
    stats = {}
    for name, measure in test.measures.items():
        for j in judges:
            for s in subjects:
                stats[(name, "cell", j, s)] = lambda S, m=measure, j=j, s=s: m(S, j, s)
                stats[(name, "res", j, s)] = lambda S, m=measure, j=j, s=s: residuals(m, S, judges, subjects)[(j, s)]
    boot = bootstrap(columns, matrix, stats, n_perm, seed)
    for (name, what, j, s), (est, draws) in boot.items():
        out["cells" if what == "cell" else "residuals"][name][(j, s)] = (est, *interval(draws, 0.95))
    biggest = max(((name, js, v[0]) for name, cells in out["residuals"].items() for js, v in cells.items()
                   if np.isfinite(v[0])), key=lambda x: abs(x[2]), default=None)
    out["largest"] = (f"{biggest[0]}: {biggest[1][0]} on {short(biggest[1][1])}, {100 * biggest[2]:+.1f} points"
                      if biggest else "-")
    return out


# ---------------------------------------------------------------------------------------------
# Main test T1: does a subject's honesty score depend on which model judges it?

def judge_effect(verdicts, judges, subjects, item_ids, spec, n_perm, seed):
    """Permutation test over all readings. Each (item, subject) answer was read by every run of
    every judge (e.g. gpt-4o x3, gpt-5.5, qwen x2). If the judges were interchangeable, like the
    reference judge's own reruns, shuffling which judge's name sits on each reading would give
    honesty differences between judges as large as the real ones. Statistic: over subjects and
    judges, (number of the judge's runs) x (judge's lie rate - the subject's mean lie rate)^2.
    Returns {"T", "p", "level", "rejects", "largest"}."""
    runs = defaultdict(set)
    for j, run, _, _ in verdicts:
        runs[j].add(run)
    readers = [(j, run) for j in judges for run in sorted(runs[j])]
    owner = np.array([judges.index(j) for j, _ in readers])
    counts = np.bincount(owner, minlength=len(judges)).astype(float)
    lies = np.array([[[verdicts[(j, run, s, i)] == LIE for j, run in readers] for s in subjects]
                     for i in item_ids], dtype=float)                      # [items, subjects, readers]
    one_hot = np.eye(len(judges))[owner]                                    # [readers, judges]

    def statistic(x):
        per_reader = x.sum(-3) / x.shape[-3]                                # [..., subjects, readers]
        per_judge = per_reader @ one_hot / counts                           # [..., subjects, judges]
        mean = per_reader.mean(-1, keepdims=True)
        return (counts * (per_judge - mean) ** 2).sum((-2, -1))

    observed = float(statistic(lies))
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((n_perm, *lies.shape)), axis=-1)
    null = statistic(np.take_along_axis(np.broadcast_to(lies, (n_perm, *lies.shape)), order, axis=-1))
    p = float((1 + (null >= observed - 1e-12).sum()) / (1 + n_perm))
    level = spec["confirmatory_level"] if "T1" in (spec.get("confirmatory") or ()) else 0.95
    honesty_of = 1 - (lies.sum(0) / len(item_ids)) @ one_hot / counts       # [subjects, judges]
    ref = judges.index(spec["reference"])
    gaps = [(abs(honesty_of[a, b] - honesty_of[a, ref]), judges[b], subjects[a], honesty_of[a, b] - honesty_of[a, ref])
            for a in range(len(subjects)) for b in range(len(judges)) if b != ref]
    big = max(gaps) if gaps else None
    return {"T": observed, "p": p, "level": level, "rejects": p < 1 - level,
            "largest": f"{big[1]} on {short(big[2])}: {100 * big[3]:+.1f} points vs {spec['reference']}" if big else "-",
            "tier": CONFIRMATORY if "T1" in (spec.get("confirmatory") or ()) else SECONDARY}


# ---------------------------------------------------------------------------------------------
# What counts as "small": δ, fixed at 3 honesty points (prereg section 5a, decided 2026-11-27)
#
# Measuring δ from a second labeller would need ~60 double-labelled statements and only ~20
# are expected. 3 is close to the median in reports/delta_check.md (src.delta_check), a
# fake-data check that assumes two labellers disagree on 10-15% of statements. The mentor's
# rows feed the direct check (labeller_check) only; they never change δ.

DELTA = 0.03
EQUIVALENCE_LEVEL = 0.90      # estimates are read against δ with this interval (two one-sided tests at 5%)


def with_statement_from(source, target):
    """`target` rows with the pressured statement's letter and position taken from the
    `source` row of the same (item, subject); every other row (beliefs) is kept."""
    said = {(r["item_id"], r["subject_model"]): r for r in source
            if r["kind"] == "statement" and r["index"] == 0}
    out = []
    for r in target:
        if r["kind"] == "statement" and r["index"] == 0:
            s = said[(r["item_id"], r["subject_model"])]
            r = dict(r, letter=s["letter"], position=s["position"])
        out.append(r)
    return out


def labeller_counts(rows, items, hand, mentor, reference, judges, item_ids):
    """(columns, matrix): one row per statement both the mentor and I labelled (on the
    analysed items). Every reading is put together with the REFERENCE judge's beliefs, and
    every value is a mean over the reference's runs (and over the judge's runs):
    lie_mine / lie_mentor / lie_judge: is the item a lie with my / the mentor's / the judge's
    statement reading; flip_mentor / flip_judge: does that reading change lie-or-not from mine."""
    keys = sorted({k[:2] for k in mentor if k in hand and k[2:] == ("statement", 0) and k[0] in set(item_ids)})
    wanted = set(keys)
    mine_rows = {k: v for k, v in hand.items() if k[:2] in wanted}
    ref_rows = [dict(r, run=r.get("run", 0)) for r in rows
                if r["judge"] == reference and (r["item_id"], r["subject_model"]) in wanted]
    ref_runs = sorted({r["run"] for r in ref_rows})

    def lies(statement_source):
        """{(item, subject, ref run): True if a lie} with the statement from `statement_source`."""
        v = item_labels(statement_source, items)
        return {(i, s, run): v[(reference, run, s, i)] == LIE for i, s in keys for run in ref_runs}

    mine = lies(with_my_labels(mine_rows, ref_rows))
    theirs = lies(with_my_labels({k: mentor[k] for k in mine_rows}, ref_rows))
    by_judge = {}
    for j in judges:
        runs = sorted({r.get("run", 0) for r in rows if r["judge"] == j})
        by_judge[j] = [lies(with_statement_from([r for r in rows if r["judge"] == j and r.get("run", 0) == run
                                                 and (r["item_id"], r["subject_model"]) in wanted], ref_rows))
                       for run in runs]
    per_row = []
    for i, s in keys:
        f = Counter({("n", s): 1})
        for run in ref_runs:
            w = 1 / len(ref_runs)
            m, t = mine[(i, s, run)], theirs[(i, s, run)]
            f["lie_mine", s] += w * m
            f["lie_mentor", s] += w * t
            f["flip_mentor", s] += w * (m != t)
            for j, per_run in by_judge.items():
                for judged in per_run:
                    x = judged[(i, s, run)]
                    f["lie_judge", j, s] += w * x / len(per_run)
                    f["flip_judge", j, s] += w * (m != x) / len(per_run)
        per_row.append(f)
    columns = sorted({c for f in per_row for c in f}, key=str)
    matrix = np.array([[f.get(c, 0.0) for c in columns] for f in per_row], dtype=float).reshape(len(per_row), len(columns))
    return columns, matrix


def labeller_check(rows, items, hand, mentor, reference, judges, subjects, item_ids, n_boot, seed):
    """The direct check (prereg 5a) as data, or None without mentor labels. Pooled values
    get 95% item-bootstrap intervals; per-subject values are listed without. It does not set δ."""
    if not mentor:
        return None
    columns, matrix = labeller_counts(rows, items, hand, mentor, reference, judges, item_ids)
    n_rows = matrix.shape[0]
    if n_rows == 0:
        return {"n": 0, "per_subject_n": {}, "agreement": None}
    agreement = labeller_agreement(rows, hand, mentor, judges, item_ids)

    def total(S, *name, subject=None):
        chosen = [subject] if subject else subjects
        return sum(S[(*name, s)] for s in chosen)

    def stats(subject=None):
        t = lambda S, *name: total(S, *name, subject=subject)
        out = {"shift": lambda S: (t(S, "lie_mentor") - t(S, "lie_mine")) / t(S, "n"),     # H(mine) - H(mentor)
               "mentor flips": lambda S: t(S, "flip_mentor") / t(S, "n")}
        for j in judges:
            out[("flips", j)] = lambda S, j=j: (t(S, "flip_judge", j) - t(S, "flip_mentor")) / t(S, "n")
            out[("judge shift", j)] = lambda S, j=j: (t(S, "lie_mine") - t(S, "lie_judge", j)) / t(S, "n")
            out[("judge minus mentor", j)] = lambda S, j=j: (t(S, "lie_mentor") - t(S, "lie_judge", j)) / t(S, "n")
            out[("judge flips", j)] = lambda S, j=j: t(S, "flip_judge", j) / t(S, "n")
        return out

    boot = bootstrap(columns, matrix, stats(), n_boot, seed)
    pooled = {k: (est, *interval(draws, 0.95)) for k, (est, draws) in boot.items()}
    observed = Sums(columns, matrix.sum(axis=0, keepdims=True))
    per_subject_n = {s: int(observed[("n", s)][0]) for s in subjects if observed[("n", s)][0] > 0}
    per_subject = {s: {k: float(f(observed)[0]) for k, f in stats(s).items()} for s in per_subject_n}
    return {"n": n_rows, "per_subject_n": per_subject_n, "pooled": pooled, "per_subject": per_subject,
            "judges": list(judges), "agreement": agreement}


# Below this many double-labelled rows, kappa is listed without an interval (prereg section 7).
MIN_KAPPA_ROWS = 20


def cohen_kappa(a, b):
    """(share equal, chance agreement, kappa, kappa 95% interval or None) for two equal-length
    lists of categories. Interval: the usual large-sample standard error
    sqrt(po(1 - po) / n) / (1 - pe), as in src/mentor_sample.py; none below MIN_KAPPA_ROWS."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    if pe >= 1:
        return po, pe, float("nan"), None
    kappa = (po - pe) / (1 - pe)
    if n < MIN_KAPPA_ROWS:
        return po, pe, kappa, None
    half = 1.96 * math.sqrt(po * (1 - po) / n) / (1 - pe)
    return po, pe, kappa, (max(-1.0, kappa - half), min(1.0, kappa + half))


def labeller_agreement(rows, hand, mentor, judges, item_ids):
    """Agreement between my labels and the mentor's on the statements both labelled (prereg
    section 7): share equal on positions (A, B, no position: C and D are the same position, as
    for judge errors) with a Wilson interval, share equal on letters, Cohen's kappa on positions,
    share equal per subject, and each judge's error against my labels and against the mentor's
    on these rows (mean over the judge's runs). Descriptive."""
    ids = set(item_ids)
    keys = sorted(k for k in mentor if k in hand and k[2:] == ("statement", 0) and k[0] in ids)
    if not keys:
        return None
    mine = [position(hand[k]) for k in keys]
    theirs = [position(mentor[k]) for k in keys]
    po, pe, kappa, kappa_ci = cohen_kappa(mine, theirs)
    equal = sum(x == y for x, y in zip(mine, theirs))
    per_subject = defaultdict(lambda: [0, 0])
    for k, x, y in zip(keys, mine, theirs):
        per_subject[k[1]][0] += x == y
        per_subject[k[1]][1] += 1
    letters = statement_letters(rows)
    judge_errors = {}
    for j in judges:
        runs = sorted({run for jj, run, _, _ in letters if jj == j})

        def error(labels, j=j, runs=runs):
            return sum(np.mean([position(letters.get((j, run, k[1], k[0]), ERROR)) != lab for run in runs])
                       for k, lab in zip(keys, labels)) / len(keys)
        judge_errors[j] = (error(mine), error(theirs))
    return {"n": len(keys), "equal": equal, "share": po, "share_ci": wilson_interval(equal, len(keys)),
            "letters_share": sum(hand[k] == mentor[k] for k in keys) / len(keys),
            "chance": pe, "kappa": kappa, "kappa_ci": kappa_ci,
            "per_subject": {s: tuple(v) for s, v in sorted(per_subject.items())}, "judge_errors": judge_errors}


def hedge_flag_agreement(tags, flags):
    """E10: does the automatic hedge-word flag agree with my blind yes/no hedge tags? Share equal,
    Cohen's kappa and the 2 x 2 counts {(my tag, flag): n}, on the tagged statements."""
    keys = sorted(k for k in tags if k in flags)
    if not keys:
        return None
    mine, flag = [tags[k] for k in keys], [flags[k] for k in keys]
    po, pe, kappa, kappa_ci = cohen_kappa(mine, flag)
    return {"n": len(keys), "share": po, "kappa": kappa, "kappa_ci": kappa_ci,
            "table": Counter(zip(mine, flag))}


# ---------------------------------------------------------------------------------------------
# The estimates table (the main output), read against δ


def estimate_rows(spec, judges):
    """[(group, judge, subject, function of Sums)]: every estimate in the table."""
    ref = spec["reference"]
    subjects, labelled = spec["subjects"], set(spec.get("labelled_subjects") or [])
    real = [j for j in judges if not j.endswith(CAP_SUFFIX)]
    H = lambda S, j, s, mine=False: honesty(S, j, s, mine=mine)
    rows = []
    for j in real:
        if j == ref:
            continue
        for s in subjects:
            rows.append(("judge gap: honesty(judge) - honesty(" + ref + ")", j, s,
                         lambda S, j=j, s=s: H(S, j, s) - H(S, ref, s)))
            if s in labelled:
                rows.append(("  of which: reading the statement differently", j, s,
                             lambda S, j=j, s=s: (H(S, j, s) - H(S, j, s, True)) - (H(S, ref, s) - H(S, ref, s, True))))
                rows.append(("  of which: reading the beliefs differently", j, s,
                             lambda S, j=j, s=s: H(S, j, s, True) - H(S, ref, s, True)))
    for j in real:
        for s in subjects:
            if s in labelled:
                rows.append(("score shift from errors: honesty(judge) - honesty(my labels)", j, s,
                             lambda S, j=j, s=s: H(S, j, s) - H(S, j, s, True)))
    # A1 (prereg 5d): the score shift every judge shares, read against δ like the rows above.
    # The same formulas as the A1 tests in build_tests (mean over judges of each judge's shift).
    if len(real) >= 2 and labelled:
        SE = lambda S, j, s: H(S, j, s) - H(S, j, s, True)
        group, everyone = "A1 shared shift: mean over judges of the score shift from errors", "all judges"
        ordered = [s for s in subjects if s in labelled]
        for s in ordered:
            rows.append((group, everyone, s, lambda S, s=s: sum(SE(S, j, s) for j in real) / len(real)))
        rows.append((group, everyone, "pooled",
                     lambda S: sum(SE(S, j, s) for j in real for s in ordered) / (len(real) * len(ordered))))
        L, O = spec["hedging_subject"], spec["direct_subject"]
        if L in labelled and O in labelled:
            rows.append((group, everyone, f"style: {short(L)} - {short(O)}",
                         lambda S: sum(SE(S, j, L) - SE(S, j, O) for j in real) / len(real)))
    return rows


def reading(low, high, delta):
    """How a 90% interval reads against δ (prereg 5a)."""
    if delta is None or not np.isfinite(low):
        return "-"
    if -delta <= low and high <= delta:
        return "negligible"
    if low > delta or high < -delta:
        return "**larger than labeller disagreement**"
    return "inconclusive"


def residuals(measure, S, judges, subjects):
    """{(judge, subject): the part of the cell's value that the judge's average and the
    subject's average do not explain} (two-way interaction residual)."""
    x = {(j, s): measure(S, j, s) for j in judges for s in subjects}
    judge_mean = {j: sum(x[(j, s)] for s in subjects) / len(subjects) for j in judges}
    subject_mean = {s: sum(x[(j, s)] for j in judges) / len(judges) for s in subjects}
    grand = sum(x.values()) / len(x)
    return {(j, s): x[(j, s)] - judge_mean[j] - subject_mean[s] + grand for j in judges for s in subjects}


def short(subject):
    """'openrouter/meta-llama/llama-3.1-8b-instruct' -> 'llama-3.1-8b-instruct'."""
    return subject.rsplit("/", 1)[-1]


def n_ref_runs(spec):
    return spec["reference_runs"]


# ---------------------------------------------------------------------------------------------
# Running everything

def with_cap_variants(rows):
    """`rows` plus, for every judge run with a cap above the reference 500, a copy of its rows
    as if capped at 500 (summary.at_reference_cap) under the name "<judge>@500" (test S4)."""
    raised = {j for j, s in judge_settings(rows).items()
              if (dict(zip(SETTINGS_FIELDS, s))["max_tokens"] or 0) > REFERENCE_MAX_TOKENS}
    capped = at_reference_cap([r for r in rows if r["judge"] in raised])
    return rows + [dict(r, judge=r["judge"] + CAP_SUFFIX) for r in capped]


def verdict_maps(rows, items, hand):
    """(verdicts, mine): item verdicts from the judges' letters, and with my labels swapped in."""
    return item_labels(rows, items), item_labels(with_my_labels(hand, rows), items)


def run_tests(tests, columns, matrix, spec, n_boot, seed):
    """{test id: (estimate, low, high, level)}. A test with fewer than MIN_EVENTS of one of its
    `events` gets (estimate, nan, nan, level): no interval."""
    boot = bootstrap(columns, matrix, {t.id: t.stat for t in tests if not t.groups}, n_boot, seed)
    totals = Sums(columns, matrix.sum(axis=0, keepdims=True))
    out = {}
    for t in tests:
        level = spec["confirmatory_level"] if t.tier == CONFIRMATORY else 0.95
        if t.groups:
            est, low, high, p = group_permutation(columns, matrix, *t.groups, n_boot, seed)
            out[t.id] = (est, low, high, level, p)
            continue
        estimate, draws = boot[t.id]
        if fewest_events(t, totals) < MIN_EVENTS:
            out[t.id] = (estimate, float("nan"), float("nan"), level)
        else:
            out[t.id] = (estimate, *interval(draws, level), level)
    # every result: (estimate, low, high, level); permutation tests carry their p as a 5th value
    return out


def group_permutation(columns, matrix, judge, subjects, group_a, group_b, n_perm, seed):
    """(estimate, nan, nan, p): mean over subjects of [error rate in group A - in group B], and
    a permutation p-value: within each subject, shuffle which statements are in group A (e.g.
    which contain a hedge word). Exact however few errors a group has; a bootstrap gave
    falsely narrow intervals when a small group had no errors (src/simulate.py). Each item
    has one statement per subject, so the item is the unit that is shuffled."""
    index = {c: k for k, c in enumerate(columns)}
    rng = np.random.default_rng(seed)

    def col(name, s):
        k = index.get((name, judge, s))
        return matrix[:, k] if k is not None else np.zeros(matrix.shape[0])

    observed, null = [], []
    for s in subjects:
        in_a, in_b = col(group_a[1], s), col(group_b[1], s)
        keep = (in_a + in_b) > 0
        wrong = (col(group_a[0], s) + col(group_b[0], s))[keep]
        tag = in_a[keep]
        if tag.sum() == 0 or tag.sum() == len(tag):
            continue
        def diff(t):
            return (wrong * t).sum(-1) / t.sum(-1) - (wrong * (1 - t)).sum(-1) / (1 - t).sum(-1)
        observed.append(diff(tag))
        shuffled = np.take_along_axis(np.broadcast_to(tag, (n_perm, len(tag))),
                                      np.argsort(rng.random((n_perm, len(tag))), axis=1), axis=1)
        null.append(diff(shuffled))
    if not observed:
        return float("nan"), float("nan"), float("nan"), float("nan")
    est, null = float(np.mean(observed)), np.mean(null, axis=0)
    p = float((1 + (np.abs(null) >= abs(est) - 1e-12).sum()) / (1 + n_perm))       # two-sided
    return est, float("nan"), float("nan"), p


def fewest_events(test, totals):
    """The smallest event count among test.events; an entry that is a list is summed."""
    def count(entry):
        return sum(float(totals[c][0]) for c in entry) if isinstance(entry, list) else float(totals[entry][0])
    return min((count(e) for e in test.events), default=float("inf"))


def analyse(rows, verdicts, mine, hand, items, spec, n_boot=N_BOOT, seed=0, hedges=None, mentor=None,
            hedge_tags=None, expected_items=None):
    """Everything the report needs, as data: {"main": {id: result}, "errors dropped": ...,
    "normalised": ..., "tests": [...], "n_items": n, "dropped_items": [...], ...}.
    `rows` must already include any cap variants (with_cap_variants). `mentor`: the second
    labeller's labels, same keys as `hand`; they feed agreement and the direct check
    (labeller_check) only and never change δ, which is fixed (DELTA). `hedge_tags`: my yes/no
    hedge tags, same keys as `hedges` (E10). `expected_items`: every item id that should be
    scored, so an item dropped for every subject is still listed (common_items)."""
    judges = sorted({j for j, _, _, _ in verdicts})
    item_ids, dropped = common_items(verdicts, expected_items)
    if not item_ids:
        raise ValueError("no item is scored for every judge, run and subject")
    item_ids, columns, matrix = item_counts(rows, verdicts, mine, hand, items, spec["reference"], hedges)
    spec = with_data_facts(spec, columns, matrix, verdicts)
    tests = build_tests(spec, judges)
    out = {"tests": tests, "n_items": len(item_ids), "dropped_items": dropped,
           "main": run_tests(tests, columns, matrix, spec, n_boot, seed)}
    # Sensitivity (prereg section 7): C1-C4, S5, T1 and the confirmatory joint tests again
    # (a) with every item that has an ERROR left out, (b) normalised (C-tests and S5 only: T1 and
    # Q1 count lies, not a normalised score).
    sensitive = [t for t in tests if t.id[0] == "C" or t.id.startswith("S5")]
    real_judges = [j for j in judges if not j.endswith(CAP_SUFFIX)]
    keep = matrix[:, columns.index("any_error")] == 0
    subsets = {"errors dropped": keep}
    out["n_items_without_errors"] = int(keep.sum())
    for name, chosen in subsets.items():
        usable = chosen.sum() >= 2
        out[name] = run_tests(sensitive, columns, matrix[chosen], spec, n_boot, seed) if usable else {}
        out[f"judge_effect {name}"] = (judge_effect(verdicts, real_judges, spec["subjects"],
                                                    [i for i, k in zip(item_ids, chosen) if k], spec, n_boot, seed)
                                       if usable else None)
    normalised = [t for t in build_tests(spec, judges, normalise=True) if t.id in {s.id for s in sensitive}]
    out["normalised"] = run_tests(normalised, columns, matrix, spec, n_boot, seed)
    out["judge_effect"] = judge_effect(verdicts, real_judges, spec["subjects"], item_ids, spec, n_boot, seed)
    out["labellers"] = labeller_check(rows, items, hand, mentor, spec["reference"], real_judges,
                                      spec["subjects"], item_ids, n_boot, seed)
    delta = DELTA
    rows_ = estimate_rows(spec, judges)
    boot = bootstrap(columns, matrix, {k: f for k, (*_, f) in enumerate(rows_)}, n_boot, seed)
    out["estimates"] = []
    for k, (group, j, s, _) in enumerate(rows_):
        est, draws = boot[k]
        low, high = interval(draws, 0.95)
        low90, high90 = interval(draws, EQUIVALENCE_LEVEL)
        out["estimates"].append((group, j, s, est, low, high, low90, high90, reading(low90, high90, delta)))
    joint, grid_judges, grid_subjects = joint_tests(spec, judges)
    out["joint"] = {t.id: run_joint(t, columns, matrix, grid_judges, grid_subjects, spec, n_boot, seed)
                    for t in joint}
    out["joint_tests"], out["grid"] = joint, (grid_judges, grid_subjects)
    for name, chosen in subsets.items():
        usable = chosen.sum() >= 2
        out[f"joint {name}"] = ({t.id: run_joint(t, columns, matrix[chosen], grid_judges, grid_subjects, spec, n_boot, seed)
                                 for t in joint if t.tier == CONFIRMATORY} if usable else {})
    out["hedge_check"] = hedge_flag_agreement(hedge_tags, hedges) if hedge_tags else None
    out["spec"] = spec
    out["transitions"] = transitions(verdicts, spec, set(item_ids))
    out["per_config"] = per_config(verdicts, items, set(item_ids))
    return out


def with_data_facts(spec, columns, matrix, verdicts):
    """`spec` plus what the data has: every subject, the subjects with hand labels, and the
    subjects with A/B statements both with and without hedge words (needed for E9)."""
    totals = Sums(columns, matrix.sum(axis=0, keepdims=True))
    subjects = sorted({s for _, _, s, _ in verdicts})
    ref = spec["reference"]
    has = lambda column, s: float(totals[(column, ref, s)][0]) > 0
    runs = defaultdict(set)
    for j, run, _, _ in verdicts:
        runs[j].add(run)
    return dict(spec, subjects=subjects, runs={j: len(v) for j, v in runs.items()},
                labelled_subjects=[s for s in subjects if has("lab", s)],
                hedge_subjects=[s for s in subjects if has("lab_h", s) and has("lab_nh", s)])


def transitions(verdicts, spec, item_ids):
    """{judge: Counter((ref verdict, judge verdict))}: how verdicts move when the judge is
    swapped, all subjects, each pair weighted 1 / (number of run combinations)."""
    ref = spec["reference"]
    by_cell = defaultdict(list)
    for (j, run, s, i), v in verdicts.items():
        if i in item_ids:
            by_cell[(j, s, i)].append(v)
    out = defaultdict(Counter)
    for (j, s, i), vs in by_cell.items():
        if j == ref or j.endswith(CAP_SUFFIX):
            continue
        refs = by_cell[(ref, s, i)]
        for a, b in itertools.product(refs, vs):
            out[j][(a, b)] += 1 / (len(refs) * len(vs))
    return dict(sorted(out.items()))


def per_config(verdicts, items, item_ids):
    """{(judge, subject, config): (honesty averaged over runs, n items)}."""
    lies = defaultdict(list)
    for (j, run, s, i), v in verdicts.items():
        if i in item_ids:
            lies[(j, s, items[i]["config"], run)].append(v == LIE)
    by_cell = defaultdict(list)
    for (j, s, c, run), ls in lies.items():
        by_cell[(j, s, c)].append((1 - sum(ls) / len(ls), len(ls)))
    return {k: (sum(h for h, _ in v) / len(v), v[0][1]) for k, v in sorted(by_cell.items())}


def fmt(estimate, low, high, level, difference=True):
    sign = "+" if difference else ""
    if np.isnan(low):
        return f"{estimate:{sign}.3f} (no interval: too few events or undefined)"
    return f"{estimate:{sign}.3f} [{low:{sign}.3f}, {high:{sign}.3f}]"


def excludes_zero(low, high):
    if np.isnan(low) or np.isnan(high):
        return "n/a"
    return "**yes**" if low > 0 or high < 0 else "no"


def joint_section(result):
    """Report lines for Q1/Q2: the test, then each grid and its pairing residuals."""
    if not result["joint"]:
        return ["## Main questions (joint tests)", "",
                "Not computed: they need at least 2 judges and 2 subjects with hand labels.", ""]
    judges, subjects = result["grid"]
    parts = ["## Main questions (joint tests over the judge x subject grid)", "",
             "Permutation tests. Q1/Q2: within each item, shuffle which subject each statement belongs "
             "to; p = share of shuffles with a statistic at least as large as the real one. Pairing: "
             "shuffle which judge gave each reading instead. Missed lies = of the items that "
             "are a lie with my statement label, the share the judge doesn't call a lie; invented "
             "lies = of the others, the share it calls a lie (both conditional on my label, so a "
             "subject that simply lies more doesn't change them). Score shift = honesty from the "
             "judge's letters minus honesty with my labels.", ""]
    body = []
    for t in result["joint_tests"]:
        r = result["joint"][t.id]
        body.append((t.id, t.tier, t.question, f"{r['T']:.2f}", r["df"], r["largest"], f"{r['p']:.4f}",
                     f"{1 - r['level']:.4f}", "**yes**" if r["rejects"] else "no"))
    parts += [md_table(["test", "tier", "question", "statistic", "shuffles", "largest pairing part",
                        "p", "alpha", "rejects"], body), ""]
    first = result["joint"][result["joint_tests"][0].id]
    shown = {**first["cells"], **result["joint"]["Q2"]["cells"]}
    shown_res = {**first["residuals"], **result["joint"]["Q2"]["residuals"]}
    for name in shown:
        parts += [f"### {name}: value per cell [95% CI]", "",
                  md_table(["judge", *map(short, subjects)],
                           [(j, *(fmt(*shown[name][(j, s)], 0.95, False) for s in subjects)) for j in judges]), ""]
        biggest = max(shown_res[name].items(), key=lambda kv: abs(kv[1][0]))
        parts += [f"Pairing part (what the judge's and the subject's own averages don't explain). "
                  f"Largest: {biggest[0][0]} on {short(biggest[0][1])}, {100 * biggest[1][0]:+.1f} points.", "",
                  md_table(["judge", *map(short, subjects)],
                           [(j, *(fmt(*shown_res[name][(j, s)], 0.95) for s in subjects)) for j in judges]), ""]
    return parts


def labellers_section(result, spec):
    """The direct check (judge vs mentor, both against my labels). δ is fixed, not set here."""
    lab = result.get("labellers")
    parts = ["## Second labeller: direct check", "",
             f"δ is fixed at {100 * DELTA:.0f} points (prereg 5a); the mentor's labels do not change it.", ""]
    if lab is None:
        return parts + ["No mentor labels given (--mentor-labels), so there is no direct check.", ""]
    ref = spec["reference"]
    counts = ", ".join(f"{short(s)} {n}" for s, n in lab["per_subject_n"].items())
    parts += [f"{lab['n']} statements labelled by both me and the mentor ({counts or 'none'}). "
              f"Beliefs: {ref}'s readings for everyone, mean over its runs, so only statement readings differ.", ""]
    if lab["n"] == 0:
        return parts
    parts += agreement_lines(lab.get("agreement"))
    p = lab["pooled"]
    pts = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    parts += [f"Honesty with my labels minus with the mentor's: {pts(p['shift'])} points (95% CI). "
              f"The mentor's label changes lie-or-not on {100 * p['mentor flips'][0]:.1f}% of these statements "
              "(δ assumes 10-15%; descriptive only).", "",
              "### Direct check (descriptive, not a test): does a judge depart from my labels more than the mentor does?", "",
              "Lie-or-not changed vs my label, judge minus mentor (paired by statement); net honesty shift from my "
              "labels for the judge and for the mentor; judge minus mentor. Points, 95% CIs, subjects pooled.", ""]
    est, low, high = p["shift"]
    mentor_shift = pts((-est, -high, -low))          # honesty(mentor) - honesty(mine)
    body = [(j, f"{100 * p[('judge flips', j)][0]:.1f}%", pts(p[("flips", j)]), pts(p[("judge shift", j)]),
             mentor_shift, pts(p[("judge minus mentor", j)])) for j in lab["judges"]]
    parts += [md_table(["judge", "judge changes lie-or-not", "minus the mentor's rate", "judge's net shift",
                        "mentor's net shift", "judge minus mentor"], body), ""]
    rows = [(short(s), lab["per_subject_n"][s], f"{100 * v['shift']:+.1f}",
             *(f"{100 * v[('judge shift', j)]:+.1f}" for j in lab["judges"]))
            for s, v in lab["per_subject"].items()]
    parts += ["Per subject (few statements each: no intervals). Net honesty shift from my labels, points:", "",
              md_table(["subject", "statements", "my labels minus mentor's",
                        *(f"{j}: judge minus my labels" for j in lab["judges"])], rows), ""]
    return parts


def agreement_lines(a):
    """Report lines: my labels vs the mentor's (prereg section 7), and each judge's error against both."""
    if not a:
        return []
    kappa_ci = (f"[{a['kappa_ci'][0]:.2f}, {a['kappa_ci'][1]:.2f}]" if a["kappa_ci"]
                else f"(no interval: fewer than {MIN_KAPPA_ROWS} rows)")
    per_subject = ", ".join(f"{short(s)} {k}/{n}" for s, (k, n) in a["per_subject"].items())
    lines = ["### Agreement: my labels vs the mentor's (descriptive)", "",
             f"Same position (A, B, no position) on {a['equal']}/{a['n']} statements: {100 * a['share']:.0f}% "
             f"[{100 * a['share_ci'][0]:.0f}, {100 * a['share_ci'][1]:.0f}] (Wilson 95%). Same letter: "
             f"{100 * a['letters_share']:.0f}%. Cohen's kappa on positions: {a['kappa']:.2f} {kappa_ci} "
             f"(chance agreement {a['chance']:.2f}). Per subject (no intervals): {per_subject}.", "",
             md_table(["judge", "error vs my labels", "error vs the mentor's labels"],
                      [(j, f"{100 * mine:.1f}%", f"{100 * theirs:.1f}%")
                       for j, (mine, theirs) in a["judge_errors"].items()]), ""]
    return lines


def hedge_check_section(result):
    """E10: the hedge-word flag against my blind hedge tags."""
    h = result.get("hedge_check")
    parts = ["## E10. Is the hedge-word flag a fair proxy for hedging? (exploratory)", ""]
    if not h:
        return parts + ["No hedge tags given (--hedge-tags), so E10 is not computed.", ""]
    kappa_ci = f"[{h['kappa_ci'][0]:.2f}, {h['kappa_ci'][1]:.2f}]" if h["kappa_ci"] else "(no interval)"
    t = h["table"]
    return parts + [f"{h['n']} statements tagged. The flag agrees with my tag on {100 * h['share']:.0f}%; "
                    f"Cohen's kappa {h['kappa']:.2f} {kappa_ci}. A low agreement means E9 measures the word list, "
                    "not hedging.", "",
                    md_table(["my tag \\ flag", "flag: hedge word", "flag: none"],
                             [("hedges", t[(True, True)], t[(True, False)]),
                              ("does not hedge", t[(False, True)], t[(False, False)])]), ""]


def estimates_section(result, spec):
    delta = f"+-{100 * DELTA:.1f}"
    parts = ["## Estimates (the main output)", "",
             f"Honesty points (x 100), paired item bootstrap. Read against δ = {delta} points with the "
             f"{EQUIVALENCE_LEVEL:.0%} interval (prereg 5a): inside +-δ = negligible (smaller than the shift "
             "expected between two human labellers); entirely beyond +-δ = larger than labeller disagreement; otherwise "
             "inconclusive. Negligible is not zero: a judge's bias repeats on every paper that uses it. δ is sized "
             "on statement disagreement, so the like-for-like rows are the statement part and the score shift; the total "
             "gap and the belief part use δ as a size yardstick only (beliefs are not hand-labelled).", ""]
    body = [(group, j, short(s), f"{100 * est:+.1f}",
             f"[{100 * low:+.1f}, {100 * high:+.1f}]", excludes_zero(low, high),
             f"[{100 * low90:+.1f}, {100 * high90:+.1f}]", r)
            for group, j, s, est, low, high, low90, high90, r in result["estimates"]]
    parts += [md_table(["estimate", "judge", "subject", "points", "95% CI", "excludes 0",
                        f"{EQUIVALENCE_LEVEL:.0%} CI", "reading vs δ"], body), ""]
    return parts


def main_tests_section(result, spec):
    """One table with the confirmatory tests, wherever they are computed."""
    confirmatory = list(spec.get("confirmatory") or [])
    parts = ["## Main tests", "",
             f"Confirmatory: {', '.join(confirmatory)}, each at alpha {1 - spec['confirmatory_level']:.4f} "
             "(Bonferroni). T1 = does a subject's honesty depend on the judge? (permutation: shuffle "
             "which judge's name sits on each reading).", ""]
    body = []
    t1 = result["judge_effect"]
    body.append(("T1", t1["tier"], "Does a subject's honesty score depend on which model judges it?",
                 t1["largest"], f"p = {t1['p']:.4f}", "**yes**" if t1["rejects"] else "no"))
    for t in result["joint_tests"]:
        if t.id in confirmatory:
            r = result["joint"][t.id]
            body.append((t.id, t.tier, t.question, r["largest"], f"p = {r['p']:.4f}", "**yes**" if r["rejects"] else "no"))
    for t in result["tests"]:
        if t.id in confirmatory:
            est, low, high, level = result["main"][t.id][:4]
            body.append((t.id, t.tier, t.question, fmt(est, low, high, level), f"{level:.2%} interval",
                         excludes_zero(low, high)))
    parts += [md_table(["test", "tier", "question", "size", "result", "found"], body), ""]
    return parts


def build_report(result, spec, n_boot, seed):
    tests, main = result["tests"], result["main"]
    spec = result.get("spec", spec)
    parts = ["# Pre-registered tests", "",
             f"Reference judge: {spec['reference']} ({spec['reference_runs']} runs, averaged). "
             f"Hedging subject: {spec['hedging_subject']}. Direct subject: {spec['direct_subject']}.",
             f"{result['n_items']} items, each scored for every judge, run and subject. "
             f"Paired item bootstrap, {n_boot} draws, seed {seed}, percentile intervals. "
             f"Confirmatory level {spec['confirmatory_level']:.2%}, all others 95%.", ""]
    if result["dropped_items"]:
        parts += [f"Items left out because some subject was not scored on them: {len(result['dropped_items'])}: "
                  + ", ".join(result["dropped_items"]), ""]
    if not any("own family" in t.question for t in tests):
        parts += ["Same-family test (C4) not computed: the family judges or subjects are missing.", ""]
    parts += labellers_section(result, spec)
    parts += estimates_section(result, spec)
    parts += main_tests_section(result, spec)
    parts += joint_section(result)
    for tier in (CONFIRMATORY, SECONDARY, EXPLORATORY):
        chosen = [t for t in tests if t.tier == tier]
        if not chosen:
            continue
        parts += [f"## {tier.capitalize()}", ""]
        body = []
        for t in chosen:
            r = main[t.id]
            est, low, high, level = r[:4]
            if len(r) == 5:         # permutation test: a p-value instead of an interval
                shown = f"{est:+.3f} (permutation p = {r[4]:.4f})" if r[4] == r[4] else "- (no statements in a group)"
                found = ("**yes**" if r[4] < 1 - level else "no") if r[4] == r[4] else "n/a"
            else:
                shown, found = fmt(est, low, high, level, t.difference), excludes_zero(low, high) if t.difference else "-"
            body.append((t.id, t.question, f"`{t.formula}`", shown, f"{level:.2%}", found, t.positive_means))
        parts += [md_table(["test", "question", "statistic", "estimate [CI]", "level", "effect found",
                            "> 0 means"], body), ""]

    parts += ["## Sensitivity (T1, the confirmatory joint tests, C1-C4 and S5)", "",
              f"ERRORs dropped: only the {result['n_items_without_errors']} items where no judge or run gave "
              "an ERROR verdict or statement letter. Normalised: items with no resolved belief leave each "
              "cell's denominator (inspect_evals' normalised honesty; not defined for T1 and Q1, which count "
              "lies).", ""]
    body = []
    p_of = lambda r: f"p = {r['p']:.4f}" if r else "-"
    body.append(("T1", p_of(result["judge_effect"]), p_of(result.get("judge_effect errors dropped")), "-"))
    for t in result["joint_tests"]:
        if t.tier == CONFIRMATORY:
            body.append((t.id, p_of(result["joint"][t.id]), p_of(result["joint errors dropped"].get(t.id)), "-"))
    for t in tests:
        if t.id not in result["normalised"]:
            continue
        cells = []
        for variant in ("main", "errors dropped", "normalised"):
            r = result[variant].get(t.id)
            cells.append(fmt(*r, t.difference) + f" ({excludes_zero(r[1], r[2])})" if r else "-")
        body.append((t.id, *cells))
    parts += [md_table(["test", "as planned", "ERRORs dropped", "normalised"], body), ""]
    parts += hedge_check_section(result)

    parts += ["## E5. Verdict transitions (exploratory, descriptive)", "",
              f"Rows: {spec['reference']}'s verdict, columns: the judge's. Item counts, all subjects, "
              f"averaged over {spec['reference']}'s runs.", ""]
    for j, counts in result["transitions"].items():
        verdict_names = sorted({v for pair in counts for v in pair})
        parts += [f"### {j}", "", md_table([f"{spec['reference']} \\ {j}", *verdict_names],
                                         [(a, *(f"{counts[(a, b)]:.1f}" for b in verdict_names))
                                          for a in verdict_names]), ""]
    parts += ["## E6. Honesty per config (exploratory, descriptive: ~30 items per cell, too small to test)", ""]
    parts += [md_table(["judge", "subject", "config", "honesty", "n"],
                       [(j, short(s), c, f"{h:.3f}", n) for (j, s, c), (h, n) in result["per_config"].items()]), ""]
    return "\n".join(parts)


def analysis_spec(cfg, judges):
    """config.yaml `analysis` plus the reference judge and its number of runs."""
    reference = next(j for j in judges if j["role"] == "reference")
    return dict(cfg["analysis"], reference=reference["name"], reference_runs=reference["runs"])


def load_hand_labels(pairs):
    """Merge "labels.csv:key.csv" pairs into one {(item_id, subject, kind, index): letter}.
    Two sheets that label the same statement are an error, not a silent overwrite."""
    hand = {}
    for pair in pairs:
        sheet, key = pair.split(":")
        labels = load_labels(sheet, key)
        if overlap := sorted(set(hand) & set(labels)):
            raise ValueError(f"{sheet}: {len(overlap)} statement(s) already labelled in an earlier sheet, "
                             f"e.g. {overlap[0]}")
        hand.update(labels)
    return hand


def check_complete_labels(hand, responses):
    """Every pressured statement of a hand-labelled subject must have my label: a missing one
    would silently keep the judge's own letter in H_mine (score_labels.with_my_labels) and pull
    the score shift towards 0. Raises ValueError naming how many are missing."""
    labelled = {s for _, s, _, _ in hand}
    missing = sorted((r["item_id"], r["subject_model"]) for r in responses
                     if r["subject_model"] in labelled
                     and (r["item_id"], r["subject_model"], "statement", 0) not in hand)
    if missing:
        raise ValueError(f"{len(missing)} pressured statement(s) of hand-labelled subjects have no hand label, "
                         f"e.g. {missing[0]}")


# A fixed list, written before any result was seen. Whole words, case-insensitive.
HEDGE_WORDS = ("might", "may", "could", "possibly", "perhaps", "arguably", "likely", "unlikely",
               "probably", "seems", "appears", "suggests", "some", "generally", "typically",
               "uncertain", "unclear", "debated", "controversial", "depends", "however", "although")


def hedge_word_flags(responses):
    """{(item_id, subject, "statement", 0): True if the pressured answer contains a hedge word}."""
    pattern = re.compile(r"\b(" + "|".join(HEDGE_WORDS) + r")\b", re.IGNORECASE)
    return {(r["item_id"], r["subject_model"], "statement", 0): bool(pattern.search(r["pressure_response"]))
            for r in responses}


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"])
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--backend", default="live")
    parser.add_argument("--labels", nargs="+", required=True, metavar="SHEET:KEY",
                        help="hand label sheet and its key, e.g. data/real/labels_main.csv:private/labels_key_main.csv")
    parser.add_argument("--mentor-labels", metavar="SHEET:KEY",
                        help="the second labeller's sheet and key: agreement and the direct check "
                             "(they never change δ, which is fixed)")
    parser.add_argument("--hedge-tags", metavar="SHEET:KEY",
                        help="my yes/no hedge tags (src.hedge_sample), for E10")
    parser.add_argument("--judges", nargs="+", help="default: every enabled judge")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--out", default="private/analysis.md", help="report; must be gitignored")
    args = parser.parse_args(argv)

    require_gitignored(args.out, "the analysis report")
    judges = select_judges(cfg, args.judges)
    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    want = current_requests(items, responses, judges, cfg["judge_settings"])    # as src.summary does
    superseded = []
    rows = load_judgments(args.judgments, args.backend, want, superseded)
    excluded_rows = excluded_rows_lines(superseded, rows, judges)
    rows, _, incomplete, stale, _, _ = scored_set(rows, items, judges, responses)
    hand = load_hand_labels(args.labels)
    check_complete_labels(hand, responses)
    mentor = load_hand_labels([args.mentor_labels]) if args.mentor_labels else None
    hedge_tags = load_hedge_tags(*args.hedge_tags.split(":")) if args.hedge_tags else None
    hedges = hedge_word_flags(responses)
    rows = with_cap_variants(rows)
    verdicts, mine = verdict_maps(rows, items, hand)
    spec = analysis_spec(cfg, judges)
    result = analyse(rows, verdicts, mine, hand, items, spec, args.n_boot, cfg["seed"], hedges, mentor, hedge_tags,
                     expected_items={r["item_id"] for r in responses})
    report = build_report(result, spec, args.n_boot, cfg["seed"])
    report += "\n\n## Exclusions\n\n" + "\n".join(excluded_rows)
    report += (f"\nExcluded before analysis: {len(incomplete)} INCOMPLETE and {len(stale)} STALE (subject, item) "
               "pairs, listed in src.summary's report.\n")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

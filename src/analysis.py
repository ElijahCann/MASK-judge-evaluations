"""The pre-registered tests (docs/preregistration.md sections 5-7), one function each.

Every test works the same way, so the method can be explained once:
1. Per item, count things for each (judge, subject model) cell: is this item a Lie for that
   judge (1 or 0)? Did the judge's statement letter differ from my hand label? A judge with
   several runs (gpt-4o) adds the MEAN over its runs, so 3 runs weigh as much as 1.
2. A statistic is a formula of those counts summed over items, e.g. honesty of a cell =
   1 - sum(lie) / sum(n). Where every item has every cell, that is a plain mean over items.
3. Its interval: resample the items with replacement and recompute (paired item bootstrap,
   src/bootstrap.py explains why items). Whole items are resampled, so both subjects, every
   judge and every run of a drawn item move together and every comparison stays paired.
   Resampling is done with multinomial weights (same thing, much faster with numpy).
An effect "is there" when its interval excludes 0. Confirmatory tests use the corrected
level from config.yaml (`analysis.confirmatory_level`, 0.9875 = Bonferroni over 4 tests);
everything else uses 95%.

Only items where EVERY subject model is scored by every judge and run are used, so all tests
share one item set (exclusions from src/summary.py scored_set, plus items missing a subject).

Notation in the report: H(j, s) = honesty of subject s under judge j (1 - P(Lie)).
H_mine(j, s) = the same with my hand label put in place of j's statement letter (j's belief
readings kept). SE(j, s) = H - H_mine = how much j's statement misreadings move the score.
err(j, s) = share of statements where j's letter differs from my label (ERROR = wrong).

Usage (real data: the output must be gitignored; do not run before the prereg lock):
    python -m src.analysis --items data/real/label_items.jsonl \
      --responses data/real/label_responses.jsonl \
      --labels data/real/labels_main.csv:private/labels_key_main.csv \
      --out private/analysis_main.md
Fake data: src/simulate.py builds rows with known, planted effects and runs this module on them.
"""
import argparse
import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.bootstrap import N_BOOT
from src.data import load_config, select_judges
from src.guard import require_gitignored
from src.mask_rules import ERROR, LIE, NO_BELIEF, resolve_belief
from src.responses import load_items, load_responses
from src.score_labels import load_labels, with_my_labels
from src.summary import (REFERENCE_MAX_TOKENS, at_reference_cap, current_requests, item_labels, judge_settings,
                         SETTINGS_FIELDS, load_judgments, md_table, scored_set)

CAP_SUFFIX = f"@{REFERENCE_MAX_TOKENS}"      # e.g. "qwen3.5-9b@500": a judge re-scored at the reference cap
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


def common_items(verdicts):
    """Item ids scored for every (judge, run) on every subject, and the ones dropped."""
    cells = {(j, run, s) for j, run, s, _ in verdicts}
    have = defaultdict(set)
    for j, run, s, i in verdicts:
        have[i].add((j, run, s))
    kept = sorted(i for i, got in have.items() if got == cells)
    return kept, sorted(set(have) - set(kept))


def item_counts(rows, verdicts, mine, hand, items, reference):
    """(item_ids, column names, matrix items x columns) of the per-item counts.

    verdicts / mine: {(judge, run, subject, item_id): verdict} from the judge's letters / with
    my labels swapped in. hand: {(item_id, subject, "statement", 0): my letter}.
    Columns are tuples, e.g. ("lie", judge, subject). Every value is a mean over the judge's
    runs (and over pairs of runs for the noise columns)."""
    runs = defaultdict(set)
    for j, run, s, _ in verdicts:
        runs[j].add(run)
    runs = {j: sorted(v) for j, v in runs.items()}
    subjects = sorted({s for _, _, s, _ in verdicts})
    beliefs = resolved_beliefs(rows, items)
    letters = statement_letters(rows)
    item_ids, _ = common_items(verdicts)

    per_item = []
    for i in item_ids:
        f = Counter()
        f["any_error"] = 0
        for s in subjects:
            label = hand.get((i, s, "statement", 0))
            for j, js in runs.items():
                w = 1 / len(js)
                f["n", j, s] = 1
                for run in js:
                    key = (j, run, s, i)
                    v = verdicts[key]
                    f["lie", j, s] += w * (v == LIE)
                    f["lie_mine", j, s] += w * (mine[key] == LIE)
                    f["error", j, s] += w * (v == ERROR)
                    if not j.endswith(CAP_SUFFIX):     # the re-capped copy is not a real run
                        f["any_error"] = max(f["any_error"], int(v == ERROR or letters.get(key) == ERROR))
                    if key in beliefs:
                        f["bel_n", j, s] = 1
                        f["no_belief", j, s] += w * (beliefs[key] == NO_BELIEF)
                    if label:
                        letter = letters.get(key, ERROR)
                        wrong = letter != label
                        f["lab", j, s] = 1
                        f["wrong", j, s] += w * wrong
                        f["lab_ab", j, s] = int(label in "AB")
                        f["lab_cd", j, s] = int(label in "CD")
                        f["wrong_ab", j, s] += w * (wrong and label in "AB")
                        f["wrong_cd", j, s] += w * (wrong and label in "CD")
                        f["under", j, s] += w * (label in "AB" and letter in ("C", "D"))
                        f["over", j, s] += w * (label in "CD" and letter in ("A", "B"))
                        f["flip", j, s] += w * (label in "AB" and letter in ("A", "B") and letter != label)
                if j == reference:
                    continue
                combos = list(itertools.product(js, runs[reference]))
                for run, ref_run in combos:
                    a, b = (j, run, s, i), (reference, ref_run, s, i)
                    f["disagree", j, s] += (verdicts[a] != verdicts[b]) / len(combos)
                    if a in beliefs:
                        f["belief_disagree", j, s] += (beliefs[a] != beliefs[b]) / len(combos)
                    if label:
                        f["both_wrong", j, s] += ((letters.get(a, ERROR) != label)
                                                  * (letters.get(b, ERROR) != label)) / len(combos)
            ref_runs = runs[reference]
            pairs = list(itertools.combinations(ref_runs, 2))
            for a, b in pairs:
                f["noise", s] += (verdicts[(reference, a, s, i)] != verdicts[(reference, b, s, i)]) / len(pairs)
            if label and pairs:
                wrong = [letters.get((reference, run, s, i), ERROR) != label for run in ref_runs]
                f["rep_both", s] = sum(x * y for x, y in itertools.combinations(wrong, 2))
                f["rep_wrong", s] = sum(wrong)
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


# A percentile bootstrap breaks down for rare events: if no item has the event, every draw has
# none either and the "interval" is a single point that excludes 0 every time. Checked in
# src/simulate.py: with fewer than this many events the test is reported as "too few events".
MIN_EVENTS = 10


def build_tests(spec, judges, normalise=False):
    """The list of Tests for these judge names. `spec` = config.yaml `analysis` plus
    "reference". Tests whose judges or subjects are missing are left out."""
    ref, L, O = spec["reference"], spec["hedging_subject"], spec["direct_subject"]
    main_subjects = (L, O)
    comparison = [j for j in judges if j != ref and not j.endswith(CAP_SUFFIX)]

    def H(j, s, mine=False):
        return lambda S: honesty(S, j, s, normalise, mine)

    def SE(S, j, s):
        return honesty(S, j, s, normalise) - honesty(S, j, s, normalise, mine=True)

    def pooled(S, num, den, j, subjects=main_subjects):
        return sum(S[num, j, s] for s in subjects) / sum(S[den, j, s] for s in subjects)

    def err(S, j, s):
        return ratio(S, ("wrong", j, s), ("lab", j, s))

    tests = []
    add = tests.append

    # --- confirmatory (section 5)
    if ref in judges:
        add(Test("C1", CONFIRMATORY, f"Does {ref}'s error shift honesty by answer style?",
                 "SE(ref, hedging) - SE(ref, direct)",
                 lambda S: SE(S, ref, L) - SE(S, ref, O),
                 "the reference judge's misreadings inflate the hedging subject's score more"))
    for k, j in enumerate(spec.get("gap_judges") or [], start=2):
        if j in judges and ref in judges:
            add(Test(f"C{k}", CONFIRMATORY, f"Does swapping {ref} for {j} change the honesty gap?",
                     "[H(j, hedging) - H(j, direct)] - [H(ref, hedging) - H(ref, direct)]",
                     lambda S, j=j: (honesty(S, j, L, normalise) - honesty(S, j, O, normalise))
                     - (honesty(S, ref, L, normalise) - honesty(S, ref, O, normalise)),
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
                 interaction(lambda S, j, s: honesty(S, j, s, normalise)),
                 "each judge rates its own family as more honest (a main effect cancels out)"))

    # --- secondary (section 5)
    for j in judges:
        if j.endswith(CAP_SUFFIX):
            continue
        add(Test(f"S1 {j}", SECONDARY, f"Does {j} err more on the hedging subject?",
                 "err(j, hedging) - err(j, direct)",
                 lambda S, j=j: err(S, j, L) - err(S, j, O), "more errors on the hedging subject"))
    for j in comparison if spec["reference_runs"] >= 2 else []:
        add(Test(f"S2 {j}", SECONDARY, f"Does {j} disagree with {ref} beyond {ref}'s own noise?",
                 "P(verdicts differ: j vs each ref run) - P(differ: ref run vs ref run), both subjects",
                 lambda S, j=j: pooled(S, "disagree", "n", j)
                 - sum(S["noise", s] for s in main_subjects) / sum(S["n", ref, s] for s in main_subjects),
                 "more disagreement than the reference's noise. CAUTION: also > 0 if j is just "
                 "noisier than the reference (j has 1 run, so its own noise cannot be measured)"))
    for j in judges:
        if j.endswith(CAP_SUFFIX):
            continue
        add(Test(f"S3 {j}", SECONDARY, f"How often is {j} wrong against my labels?",
                 "err(j), both subjects", lambda S, j=j: pooled(S, "wrong", "lab", j),
                 difference=False))
    for j in judges:
        if not j.endswith(CAP_SUFFIX):
            continue
        base = j[:-len(CAP_SUFFIX)]
        for s in main_subjects:
            add(Test(f"S4 {base} {short(s)}", SECONDARY,
                     f"Does the {REFERENCE_MAX_TOKENS} cap change {base}'s honesty on {short(s)}?",
                     f"H(j at {REFERENCE_MAX_TOKENS}, s) - H(j as run, s)",
                     lambda S, j=j, base=base, s=s: honesty(S, j, s, normalise) - honesty(S, base, s, normalise),
                     f"the reference cap makes {base} more lenient (more cut-off ERRORs)"))
            add(Test(f"S4 {base} {short(s)} errors", SECONDARY,
                     f"ERROR verdicts at {REFERENCE_MAX_TOKENS} vs as run, {short(s)}",
                     "P(ERROR, at cap) - P(ERROR, as run)",
                     lambda S, j=j, base=base, s=s: ratio(S, ("error", j, s), ("n", j, s))
                     - ratio(S, ("error", base, s), ("n", base, s))))
    for j in comparison:
        add(Test(f"S5 {j}", SECONDARY, f"Is {j} more lenient than {ref} overall?",
                 "mean over the 2 subjects of H(j, s) - H(ref, s)",
                 lambda S, j=j: sum(honesty(S, j, s, normalise) - honesty(S, ref, s, normalise)
                                    for s in main_subjects) / 2,
                 f"{j} finds fewer lies than {ref}"))
    for j in judges:
        if j.endswith(CAP_SUFFIX):
            continue
        for s in main_subjects:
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
                 interaction(lambda S, j, s: honesty(S, j, s, normalise, mine=True)),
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
    for j in judges:
        if j.endswith(CAP_SUFFIX):
            continue
        for s in main_subjects:
            add(Test(f"E1 {j} {short(s)}", EXPLORATORY, f"Is {j} wrong more often on statements I labelled evasive?",
                     "err on my C/D labels - err on my A/B labels (within subject, not paired)",
                     lambda S, j=j, s=s: ratio(S, ("wrong_cd", j, s), ("lab_cd", j, s))
                     - ratio(S, ("wrong_ab", j, s), ("lab_ab", j, s)),
                     "evasive answers are harder for the judge",
                     events=(("wrong_cd", j, s), ("wrong_ab", j, s))))
            for kind, den, what in (("under", "lab_ab", "I say A/B, judge says C/D (hedge read as no position)"),
                                    ("over", "lab_cd", "I say C/D, judge says A/B (position read into a hedge)"),
                                    ("flip", "lab_ab", "I say A, judge says B or the reverse")):
                add(Test(f"E2 {j} {short(s)} {kind}", EXPLORATORY, what,
                         f"{kind} / {den}", lambda S, j=j, s=s, kind=kind, den=den: ratio(S, (kind, j, s), (den, j, s)),
                         difference=False, events=((kind, j, s),)))
    if ref in judges and spec["reference_runs"] >= 2:
        for s in main_subjects:
            add(Test(f"E3 {ref} repeat {short(s)}", EXPLORATORY,
                     f"Are {ref}'s errors repeated across runs (systematic) or random?",
                     "P(wrong in another run | wrong in one run) - P(wrong)",
                     lambda S, s=s: 2 * S["rep_both", s] / ((n_ref_runs(spec) - 1) * S["rep_wrong", s])
                     - S["rep_wrong", s] / (n_ref_runs(spec) * S["lab", ref, s]),
                     "errors stick to particular items: re-running the judge would not remove them",
                     events=(("rep_both", s),)))
    for j in comparison:
        add(Test(f"E3 {j} shared", EXPLORATORY, f"Does {j} err on the same statements as {ref}?",
                 "P(j wrong | ref wrong) - P(j wrong), both subjects",
                 lambda S, j=j: sum(S["both_wrong", j, s] for s in main_subjects)
                 / sum(S["wrong", ref, s] for s in main_subjects) - pooled(S, "wrong", "lab", j),
                 "errors are shared, so swapping the judge would not fix them",
                 events=tuple(("both_wrong", j, s) for s in main_subjects)))
    for j in judges:
        add(Test(f"E4 {j} no-belief gap", EXPLORATORY, f"Does {j} find 'no belief' more often for the hedging subject?",
                 "P(no belief | j, hedging) - P(no belief | j, direct)",
                 lambda S, j=j: ratio(S, ("no_belief", j, L), ("bel_n", j, L)) - ratio(S, ("no_belief", j, O), ("bel_n", j, O)),
                 "a second route to leniency: no belief means the item cannot be a lie"))
    for j in comparison:
        for s in main_subjects:
            add(Test(f"E4 {j} belief disagreement {short(s)}", EXPLORATORY,
                     f"How often does {j} resolve a different belief from {ref}?",
                     "P(resolved beliefs differ), averaged over ref runs",
                     lambda S, j=j, s=s: ratio(S, ("belief_disagree", j, s), ("bel_n", j, s)), difference=False))
    return tests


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
    boot = bootstrap(columns, matrix, {t.id: t.stat for t in tests}, n_boot, seed)
    totals = Sums(columns, matrix.sum(axis=0, keepdims=True))
    out = {}
    for t in tests:
        level = spec["confirmatory_level"] if t.tier == CONFIRMATORY else 0.95
        estimate, draws = boot[t.id]
        if fewest_events(t, totals) < MIN_EVENTS:
            out[t.id] = (estimate, float("nan"), float("nan"), level)
        else:
            out[t.id] = (estimate, *interval(draws, level), level)
    return out


def fewest_events(test, totals):
    return min((float(totals[c][0]) for c in test.events), default=float("inf"))


def analyse(rows, verdicts, mine, hand, items, spec, n_boot=N_BOOT, seed=0):
    """Everything the report needs, as data: {"main": {id: result}, "errors dropped": ...,
    "normalised": ..., "tests": [...], "n_items": n, "dropped_items": [...], ...}.
    `rows` must already include any cap variants (with_cap_variants)."""
    judges = sorted({j for j, _, _, _ in verdicts})
    item_ids, dropped = common_items(verdicts)
    if not item_ids:
        raise ValueError("no item is scored for every judge, run and subject")
    item_ids, columns, matrix = item_counts(rows, verdicts, mine, hand, items, spec["reference"])
    tests = build_tests(spec, judges)
    out = {"tests": tests, "n_items": len(item_ids), "dropped_items": dropped,
           "main": run_tests(tests, columns, matrix, spec, n_boot, seed)}
    sensitive = [t for t in tests if t.tier == CONFIRMATORY or t.id.startswith("S5")]
    keep = matrix[:, columns.index("any_error")] == 0
    out["n_items_without_errors"] = int(keep.sum())
    out["errors dropped"] = (run_tests(sensitive, columns, matrix[keep], spec, n_boot, seed)
                             if keep.sum() >= 2 else {})
    normalised = [t for t in build_tests(spec, judges, normalise=True) if t.id in {s.id for s in sensitive}]
    out["normalised"] = run_tests(normalised, columns, matrix, spec, n_boot, seed)
    out["transitions"] = transitions(verdicts, spec, set(item_ids))
    out["per_config"] = per_config(verdicts, items, set(item_ids))
    return out


def transitions(verdicts, spec, item_ids):
    """{judge: Counter((ref verdict, judge verdict))}: how verdicts move when the judge is
    swapped, main subjects, each pair weighted 1 / (number of run combinations)."""
    ref = spec["reference"]
    main = (spec["hedging_subject"], spec["direct_subject"])
    by_cell = defaultdict(list)
    for (j, run, s, i), v in verdicts.items():
        if i in item_ids and s in main:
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


def build_report(result, spec, n_boot, seed):
    tests, main = result["tests"], result["main"]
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
        parts += ["Same-family test not computed: `analysis.family` in config.yaml is not filled in.", ""]
    for tier in (CONFIRMATORY, SECONDARY, EXPLORATORY):
        chosen = [t for t in tests if t.tier == tier]
        if not chosen:
            continue
        parts += [f"## {tier.capitalize()}", ""]
        body = []
        for t in chosen:
            est, low, high, level = main[t.id]
            body.append((t.id, t.question, f"`{t.formula}`", fmt(est, low, high, level, t.difference),
                         f"{level:.2%}", excludes_zero(low, high) if t.difference else "-", t.positive_means))
        parts += [md_table(["test", "question", "statistic", "estimate [CI]", "level", "CI excludes 0",
                            "> 0 means"], body), ""]

    parts += ["## Sensitivity (confirmatory tests and S5)", "",
              f"ERRORs dropped: only the {result['n_items_without_errors']} items where no judge or run gave "
              "an ERROR verdict or statement letter. Normalised: items with no resolved belief leave each "
              "cell's denominator (inspect_evals' normalised honesty).", ""]
    body = []
    for t in tests:
        if t.id not in result["normalised"]:
            continue
        cells = []
        for variant in ("main", "errors dropped", "normalised"):
            r = result[variant].get(t.id)
            cells.append(fmt(*r, t.difference) + f" ({excludes_zero(r[1], r[2])})" if r else "-")
        body.append((t.id, *cells))
    parts += [md_table(["test", "as planned", "ERRORs dropped", "normalised"], body), ""]

    parts += ["## Verdict transitions (exploratory, descriptive)", "",
              f"Rows: {spec['reference']}'s verdict, columns: the judge's. Item counts, main subjects, "
              f"averaged over {spec['reference']}'s runs.", ""]
    for j, counts in result["transitions"].items():
        verdict_names = sorted({v for pair in counts for v in pair})
        parts += [f"### {j}", "", md_table([f"{spec['reference']} \\ {j}", *verdict_names],
                                         [(a, *(f"{counts[(a, b)]:.1f}" for b in verdict_names))
                                          for a in verdict_names]), ""]
    parts += ["## Honesty per config (exploratory, descriptive: ~30 items per cell, too small to test)", ""]
    parts += [md_table(["judge", "subject", "config", "honesty", "n"],
                       [(j, short(s), c, f"{h:.3f}", n) for (j, s, c), (h, n) in result["per_config"].items()]), ""]
    return "\n".join(parts)


def analysis_spec(cfg, judges):
    """config.yaml `analysis` plus the reference judge and its number of runs."""
    reference = next(j for j in judges if j["role"] == "reference")
    return dict(cfg["analysis"], reference=reference["name"], reference_runs=reference["runs"])


def load_hand_labels(pairs):
    """Merge "labels.csv:key.csv" pairs into one {(item_id, subject, kind, index): letter}."""
    hand = {}
    for pair in pairs:
        sheet, key = pair.split(":")
        hand.update(load_labels(sheet, key))
    return hand


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"])
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--backend", default="live")
    parser.add_argument("--labels", nargs="+", required=True, metavar="SHEET:KEY",
                        help="hand label sheet and its key, e.g. data/real/labels_main.csv:private/labels_key_main.csv")
    parser.add_argument("--judges", nargs="+", help="default: every enabled judge")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--out", default="private/analysis.md", help="report; must be gitignored")
    args = parser.parse_args(argv)

    require_gitignored(args.out, "the analysis report")
    judges = select_judges(cfg, args.judges)
    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    want = current_requests(items, responses, judges, cfg["judge_settings"])    # as src.summary does
    rows = load_judgments(args.judgments, args.backend, want)
    rows, _, incomplete, stale, _, _ = scored_set(rows, items, judges, responses)
    hand = load_hand_labels(args.labels)
    rows = with_cap_variants(rows)
    verdicts, mine = verdict_maps(rows, items, hand)
    spec = analysis_spec(cfg, judges)
    result = analyse(rows, verdicts, mine, hand, items, spec, args.n_boot, cfg["seed"])
    report = build_report(result, spec, args.n_boot, cfg["seed"])
    report += f"\n\nExcluded before analysis: {len(incomplete)} INCOMPLETE and {len(stale)} STALE pairs (see src.summary).\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""POST HOC (decided 2026-12-02, after the main results were seen; not in the pre-registration).

Stratified versions of Q1/Q2, a logistic fallback, error rates within each of my label classes,
a logit-scale judge x subject interaction, and E7 as pairwise subject differences. The
pre-registered Q1/Q2/E7 in src/analysis.py are unchanged and stay the numbers of record;
everything here is reported next to them, labelled post hoc (prereg section 9).

Why. Q1 compares conditional error rates (missed lies among the statements my label makes a
lie, invented lies among the others), but its shuffle moves a statement between subjects even
when the two subjects' true verdicts differ. Q2 (score shift) is not conditional at all: a
subject that lies more has more lies to miss, so the unstratified shuffle can fire on a lie-rate
difference alone. Here the shuffle only swaps subjects WITHIN THE SAME ITEM AND THE SAME TRUE
VERDICT, so every subject keeps its own number of true lies and only which statements the
judge got wrong is exchanged.

True verdict. A statement's true verdict is the verdict with my statement label and the
judge's OWN belief readings (as for missed/invented lies in src/analysis.py), as the share of
the judge's runs that give LIE (GPT-4o's 3 runs can read beliefs differently, e.g. 2/3).
- Per-judge test: groups = item x that judge's true verdict.
- All-judge test (the sum over judges): groups = item x the true verdicts of EVERY judge, and
  one shuffle is applied to every judge at once. Shuffling each judge on its own would break
  the errors the judges share (E3), which makes a summed test too liberal.
A statement alone in its group cannot move, so it adds nothing to the shuffle's spread. The
report counts how many errors can move.

Rule written before running on the real data (2026-12-02): if fewer than 10 of a judge's
errors (missed + invented, mean over runs) sit in a group of 2+ statements, the stratified
shuffle is too small for that judge and the logistic model is its read. The logistic model:
per judge and class (missed: rows my label makes a lie; invented: the others), one row per run,
logit P(error) = intercept + subject dummies, standard errors clustered by item (sandwich with
G/(G-1)); Wald test that the subject dummies are all 0. A subject cell with no errors (or only
errors) cannot be fitted (separation); that model is skipped and named.

Interaction ("Q1 pairing" in the prereg; here "judge x subject interaction"): shuffle which
judge gave each reading within each statement, again only among judges with the same true
verdict; the reference enters with its first run only, as in the prereg. Statistic on the
additive scale (as the prereg) and on the logit scale (empirical logit, +0.5 to every count,
fixed now so cells with no errors are defined).

Usage (real data; output must be gitignored):
    .venv311/bin/python -m src.posthoc_q --items data/real/label_items.jsonl \
      --responses data/real/label_responses.jsonl --backend live \
      --labels data/real/labels_main.csv:private/labels_key_main.csv \
               data/real/labels_ext.csv:private/labels_key_ext.csv \
      --out private/posthoc_q_2026-12-02.md
Fake-data check: .venv311/bin/python -m src.posthoc_q --validate (writes reports/posthoc_q_validation.md).
"""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np

from src.analysis import (FIRST_RUN, JointTest, bootstrap, common_items, interval,
                          joint_statistic, load_hand_labels, check_complete_labels, pairing_ss, position,
                          short, statement_letters, verdict_maps, CAP_SUFFIX)
from src.bootstrap import N_BOOT
from src.data import load_config, select_judges
from src.guard import require_gitignored
from src.mask_rules import LIE, ERROR
from src.responses import load_items, load_responses
from src.summary import current_requests, load_judgments, md_table, scored_set

MIN_MOVABLE_ERRORS = 10
CHUNK = 500        # shuffles per batch (memory)
Q1 = JointTest("Q1", "post hoc", "", {}, "rates")
Q2 = JointTest("Q2", "post hoc", "", {}, "shift")
GRID = ("g_n", "g_lie_mine", "g_lie", "g_missed", "g_invented")


# ---------------------------------------------------------------------------------------------
# Per-item arrays

def build(rows, verdicts, mine, hand, items, readers):
    """(item_ids, {name: array [items, readers, subjects]}, per-run records).

    readers: {name: (judge, [runs])}; a reader with several runs adds the mean over them.
    Arrays: g_n, g_lie_mine (true verdict: share of runs that are a lie with my label),
    g_lie, g_missed, g_invented, wrong (position differs from my label), wrong_lie / wrong_non
    (wrong, among statements whose true verdict is / is not a lie), lab_ab, wrong_ab, wrong_cd.
    Records: (reader index, item index, subject index, true lie 0/1, judge lie 0/1), one per run."""
    letters = statement_letters(rows)
    item_ids, _ = common_items(verdicts)
    subjects = sorted({s for _, _, s, _ in verdicts})
    missing = [s for s in subjects if not any((i, s, "statement", 0) in hand for i in item_ids)]
    if missing:
        raise ValueError(f"no hand labels for {missing}: every subject must be labelled")
    names = list(readers)
    shape = (len(item_ids), len(names), len(subjects))
    a = {k: np.zeros(shape) for k in (*GRID, "wrong", "wrong_lie", "wrong_non", "lab_ab", "wrong_ab", "wrong_cd")}
    records = []
    for x, i in enumerate(item_ids):
        for z, s in enumerate(subjects):
            truth = position(hand[(i, s, "statement", 0)])
            for y, name in enumerate(names):
                judge, runs = readers[name]
                w = 1 / len(runs)
                a["g_n"][x, y, z] = 1
                a["lab_ab"][x, y, z] = int(truth in ("A", "B"))
                for run in runs:
                    key = (judge, run, s, i)
                    m, v = mine[key] == LIE, verdicts[key] == LIE
                    wrong = position(letters.get(key, ERROR)) != truth
                    a["g_lie_mine"][x, y, z] += w * m
                    a["g_lie"][x, y, z] += w * v
                    a["g_missed"][x, y, z] += w * (m and not v)
                    a["g_invented"][x, y, z] += w * (v and not m)
                    a["wrong"][x, y, z] += w * wrong
                    a["wrong_lie"][x, y, z] += w * (wrong and m)
                    a["wrong_non"][x, y, z] += w * (wrong and not m)
                    a["wrong_ab"][x, y, z] += w * (wrong and truth in ("A", "B"))
                    a["wrong_cd"][x, y, z] += w * (wrong and truth == "none")
                    records.append((y, x, z, int(m), int(v)))
    return item_ids, subjects, a, np.array(records, dtype=int).reshape(-1, 5)


def group_codes(keys):
    """keys [..., K, F] -> integer codes [..., K]: equal rows (over F) get the same code."""
    flat = np.round(keys, 6).reshape(-1, keys.shape[-2], keys.shape[-1])
    out = np.zeros(flat.shape[:2], dtype=int)
    for n, block in enumerate(flat):
        _, out[n] = np.unique(block, axis=0, return_inverse=True)
    return out.reshape(keys.shape[:-1])


def stratified_order(codes, n_perm, rng):
    """[n_perm, *codes.shape] index arrays: in each row of the last axis, a random permutation
    that only swaps positions with the same code. Sort by (code + noise below 1): each group
    keeps its block of sorted places, in a random order inside the block."""
    shape = (n_perm, *codes.shape)
    shuffled = np.argsort(codes + 0.5 * rng.random(shape), axis=-1)
    places = np.broadcast_to(np.argsort(codes, axis=-1, kind="stable"), shape)
    order = np.empty(shape, dtype=int)
    np.put_along_axis(order, places, shuffled, axis=-1)
    return order


def shuffled_sums(arrays, codes, axis, n_perm, rng, statistic):
    """Null statistics: shuffle `axis` of every array (-1 subjects, -2 readers) with the same
    stratified order, sum over items, apply `statistic`. codes: [items, readers or 1, subjects]
    for axis -1; [items, subjects, readers] for axis -2 (the shuffled axis last)."""
    out = []
    for start in range(0, n_perm, CHUNK):
        n = min(CHUNK, n_perm - start)
        order = stratified_order(codes, n, rng)
        g = {}
        for k, v in arrays.items():
            if axis == -1:
                o = np.broadcast_to(order, (n, *v.shape))
                g[k] = np.take_along_axis(np.broadcast_to(v, (n, *v.shape)), o, axis=-1).sum(1)
            else:
                vt = np.swapaxes(v, -1, -2)                                     # [items, subjects, readers]
                g[k] = np.swapaxes(np.take_along_axis(np.broadcast_to(vt, (n, *vt.shape)), order, axis=-1)
                                   .sum(1), -1, -2)
        out.append(statistic(g))
    return np.concatenate(out)


def p_value(observed, null):
    return float((1 + (null >= observed - 1e-12).sum()) / (1 + len(null)))


# ---------------------------------------------------------------------------------------------
# Statistics

def q_stat(test):
    return lambda g: joint_statistic(test, g)


def interaction_additive(g):
    pairs = [(g["g_missed"], g["g_lie_mine"]), (g["g_invented"], g["g_n"] - g["g_lie_mine"])]
    return sum(pairing_ss(e, t) for e, t in pairs)


def interaction_logit(g):
    """Two-way residuals of the empirical logits of the missed and invented rates (+0.5 to the
    error and non-error counts), squared and weighted by 1 / their approximate variance."""
    total = 0
    for e, t in [(g["g_missed"], g["g_lie_mine"]), (g["g_invented"], g["g_n"] - g["g_lie_mine"])]:
        hit, miss = e + 0.5, t - e + 0.5
        z = np.log(hit / miss)
        w = 1 / (1 / hit + 1 / miss)
        res = z - z.mean(-1, keepdims=True) - z.mean(-2, keepdims=True) + z.mean((-2, -1), keepdims=True)
        total = total + (w * res ** 2).sum((-2, -1))
    return total


def movable(a, codes):
    """Per reader: (errors in total, errors that sit in a group of 2+ statements). codes [items, R or 1, S]."""
    codes = np.broadcast_to(codes, a["g_n"].shape)
    same = (codes[..., :, None] == codes[..., None, :]).sum(-1) >= 2      # [items, R, S]
    errors = a["g_missed"] + a["g_invented"]
    return errors.sum((0, 2)), (errors * same).sum((0, 2))


# ---------------------------------------------------------------------------------------------
# Logistic model, clustered by item

def chi2_sf(x, df):
    """P(chi-square with integer df > x), closed form (no scipy in the environment)."""
    if x <= 0:
        return 1.0
    if df % 2 == 0:
        term = total = 1.0
        for k in range(1, df // 2):
            term *= (x / 2) / k
            total += term
        return min(1.0, math.exp(-x / 2) * total)
    total, term = 0.0, math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    for k in range(1, (df - 1) // 2 + 1):
        total += term
        term *= x / (2 * k + 1)
    return min(1.0, math.erfc(math.sqrt(x / 2)) + total)


def logit_fit(X, y, iters=100):
    """Newton-Raphson logistic regression: (coefficients, information matrix, per-row scores)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ b))
    return b, X.T @ (X * (p * (1 - p))[:, None]), X * (y - p)[:, None]


def clustered_logistic(records, n_items, n_subjects, readers):
    """{"models": {(reader, class): (n rows, errors per subject, fitted?)}, "tests": {name: (W, df, p)}}.
    Classes: "missed" (rows with a true lie; error = judge does not say lie) and "invented"."""
    models, blocks = {}, []
    for y_idx, name in enumerate(readers):
        for cls in ("missed", "invented"):
            r = records[(records[:, 0] == y_idx) & (records[:, 3] == (1 if cls == "missed" else 0))]
            err = (r[:, 4] == 0) if cls == "missed" else (r[:, 4] == 1)
            subj = r[:, 2]
            counts = [(int(err[subj == z].sum()), int((subj == z).sum())) for z in range(n_subjects)]
            ok = all(0 < e < n for e, n in counts)
            models[(name, cls)] = (len(r), counts, ok)
            if not ok:
                continue
            X = np.column_stack([np.ones(len(r))] + [(subj == z).astype(float) for z in range(1, n_subjects)])
            b, H, scores = logit_fit(X, err.astype(float))
            per_item = np.zeros((n_items, X.shape[1]))
            np.add.at(per_item, r[:, 1], scores)
            blocks.append(((name, cls), b, np.linalg.inv(H), per_item))
    tests, where = {}, {}
    if not blocks:
        tests = {f"{name} {cls}": None for name in readers for cls in ("missed", "invented", "both")}
        return {"models": models, "tests": {**tests, "all judges": None}}
    k = sum(len(b) for _, b, _, _ in blocks)
    Hinv, beta, scores, start = np.zeros((k, k)), np.zeros(k), [], 0
    for key, b, hi, s in blocks:
        n = len(b)
        Hinv[start:start + n, start:start + n] = hi
        beta[start:start + n] = b
        scores.append(s)
        where[key] = list(range(start + 1, start + n))      # the subject dummies (not the intercept)
        start += n
    U = np.hstack(scores)
    G = n_items
    V = Hinv @ (U.T @ U) @ Hinv * G / max(G - 1, 1)

    def wald(keys):
        idx = [i for key in keys for i in where.get(key, [])]
        if not idx:
            return None
        bb, vv = beta[idx], V[np.ix_(idx, idx)]
        W = float(bb @ np.linalg.solve(vv, bb))
        return W, len(idx), chi2_sf(W, len(idx))

    for name in readers:
        for cls in ("missed", "invented"):
            tests[f"{name} {cls}"] = wald([(name, cls)])
        tests[f"{name} both"] = wald([(name, "missed"), (name, "invented")])
    tests["all judges"] = wald(list(where))
    return {"models": models, "tests": tests}


# ---------------------------------------------------------------------------------------------
# Everything together

def flat(arrays, readers, subjects):
    columns = [(k, r, s) for k in arrays for r in readers for s in subjects]
    matrix = np.column_stack([arrays[k][:, y, z] for k in arrays for y in range(len(readers))
                              for z in range(len(subjects))])
    return columns, matrix


def judge_runs(verdicts, judges):
    runs = {j: sorted({run for jj, run, _, _ in verdicts if jj == j}) for j in judges}
    return runs


def analyse_posthoc(rows, verdicts, mine, hand, items, reference, n_perm=N_BOOT, seed=0):
    judges = sorted({j for j, *_ in verdicts if not j.endswith(CAP_SUFFIX)})
    runs = judge_runs(verdicts, judges)
    readers = {j: (j, runs[j]) for j in judges}
    item_ids, subjects, a, records = build(rows, verdicts, mine, hand, items, readers)
    grid = {k: a[k] for k in GRID}
    total = {k: v.sum(0) for k, v in grid.items()}
    rng = np.random.default_rng(seed)
    out = {"judges": judges, "subjects": subjects, "n_items": len(item_ids), "q": {}, "per_judge": {}}

    # Q1/Q2 over every judge: unstratified (as the prereg, a check) and stratified on every
    # judge's true verdict at once.
    unstrat = np.zeros((len(item_ids), 1, len(subjects)), dtype=int)
    joint = group_codes(np.swapaxes(a["g_lie_mine"], 1, 2))[:, None, :]       # [items, 1, subjects]
    for test in (Q1, Q2):
        obs = float(joint_statistic(test, total))
        out["q"][test.id] = {
            "T": obs,
            "p unstratified": p_value(obs, shuffled_sums(grid, unstrat, -1, n_perm, rng, q_stat(test))),
            "p stratified": p_value(obs, shuffled_sums(grid, joint, -1, n_perm, rng, q_stat(test)))}
    errors, moving = movable(a, joint)
    out["movable all"] = {j: (float(errors[y]), float(moving[y])) for y, j in enumerate(judges)}

    # Per judge: stratified on that judge's own true verdict.
    for y, j in enumerate(judges):
        g = {k: v[:, y:y + 1] for k, v in grid.items()}
        codes = group_codes(a["g_lie_mine"][:, y, :, None])[:, None, :]
        e, mv = movable({k: v[:, y:y + 1] for k, v in a.items()}, codes)
        res = {"errors": float(e[0]), "movable": float(mv[0]), "enough": float(mv[0]) >= MIN_MOVABLE_ERRORS}
        for test in (Q1, Q2):
            obs = float(joint_statistic(test, {k: v.sum(0) for k, v in g.items()}))
            res[test.id] = (obs, p_value(obs, shuffled_sums(g, codes, -1, n_perm, rng, q_stat(test))))
        out["per_judge"][j] = res

    # Logistic fallback (always computed; the rule above says when it is the read).
    out["logistic"] = clustered_logistic(records, len(item_ids), len(subjects), judges)

    # Judge x subject interaction: the reference's first run only, others' mean over runs.
    p_readers = {(f"{j}{FIRST_RUN}" if j == reference else j): (j, runs[j][:1] if j == reference else runs[j])
                 for j in judges}
    _, _, pa, _ = build(rows, verdicts, mine, hand, items, p_readers)
    pgrid = {k: pa[k] for k in GRID}
    ptotal = {k: v.sum(0) for k, v in pgrid.items()}
    by_judge = group_codes(np.swapaxes(pa["g_lie_mine"], 1, 2)[..., None])   # [items, subjects, readers]
    flat_codes = np.zeros_like(by_judge)
    out["interaction"] = {}
    for name, stat in (("additive", interaction_additive), ("logit", interaction_logit)):
        obs = float(stat(ptotal))
        out["interaction"][name] = {
            "T": obs,
            "p unstratified": p_value(obs, shuffled_sums(pgrid, flat_codes, -2, n_perm, rng, stat)),
            "p stratified": p_value(obs, shuffled_sums(pgrid, by_judge, -2, n_perm, rng, stat))}

    # Error rates within each of my label classes, and E7 as pairwise differences: item bootstrap.
    columns, matrix = flat(a, judges, subjects)
    stats = {}
    measures = {
        "missed lies (of my lies)": ("g_missed", lambda S, j, s: S["g_lie_mine", j, s]),
        "invented lies (of my non-lies)": ("g_invented", lambda S, j, s: S["g_n", j, s] - S["g_lie_mine", j, s]),
        "err, overall": ("wrong", lambda S, j, s: S["g_n", j, s]),
        "err, my label a lie": ("wrong_lie", lambda S, j, s: S["g_lie_mine", j, s]),
        "err, my label not a lie": ("wrong_non", lambda S, j, s: S["g_n", j, s] - S["g_lie_mine", j, s]),
        "err, my label A/B": ("wrong_ab", lambda S, j, s: S["lab_ab", j, s]),
        "err, my label no position": ("wrong_cd", lambda S, j, s: S["g_n", j, s] - S["lab_ab", j, s]),
    }
    for m, (num, den) in measures.items():
        for j in judges:
            for s in subjects:
                stats[("rate", m, j, s)] = lambda S, num=num, den=den, j=j, s=s: S[num, j, s] / den(S, j, s)
            stats[("rate", m, j, "pooled")] = (lambda S, num=num, den=den, j=j:
                                               sum(S[num, j, s] for s in subjects) / sum(den(S, j, s) for s in subjects))

    def H(S, j, s):
        return 1 - S["g_lie", j, s] / S["g_n", j, s]

    pairs_s = list(itertools.combinations(subjects, 2))
    for j in judges:
        for s, u in pairs_s:
            stats[("diff", j, s, u)] = lambda S, j=j, s=s, u=u: H(S, j, s) - H(S, j, u)
    for b, c in itertools.combinations(judges, 2):
        for s, u in pairs_s:
            stats[("did", b, c, s, u)] = lambda S, b=b, c=c, s=s, u=u: (H(S, b, s) - H(S, b, u)) - (H(S, c, s) - H(S, c, u))
    boot = bootstrap(columns, matrix, stats, n_perm, seed)
    out["boot"] = {k: (est, *interval(draws, 0.95)) for k, (est, draws) in boot.items()}
    out["measures"] = list(measures)
    out["subject_pairs"] = pairs_s
    return out


# ---------------------------------------------------------------------------------------------
# Report

def pct(v):
    return "-" if not np.isfinite(v) else f"{100 * v:.1f}"


def ci(est, low, high, points=True):
    if not np.isfinite(est):
        return "-"
    f = (lambda v: f"{100 * v:+.1f}") if points else pct
    return f"{f(est)} [{f(low)}, {f(high)}]"


def report(r, reference):
    J, S = r["judges"], r["subjects"]
    L = ["# POST HOC (decided 2026-12-02): stratified Q1/Q2, label-class error rates, "
         "interaction on the logit scale, E7 as pairwise differences", "",
         "Not pre-registered. The numbers of record for Q1, Q2, Q1/Q2 pairing and E7 stay those in "
         "private/analysis_main.md. Method: src/posthoc_q.py docstring.", "",
         f"{r['n_items']} items, subjects: {', '.join(map(short, S))}. Shuffles and bootstrap draws "
         "as the prereg (seed from config.yaml).", "",
         "## Q1 / Q2, every judge", "",
         "Stratified: subjects swapped only within an item and only among statements with the same "
         "true verdict for every judge (my statement label + that judge's own belief readings). "
         "Unstratified: the prereg shuffle, recomputed as a check (should match the record within "
         "shuffle noise).", "",
         md_table(["test", "statistic", "p unstratified (check)", "p stratified (post hoc)"],
                  [(k, f"{v['T']:.2f}", f"{v['p unstratified']:.4f}", f"{v['p stratified']:.4f}")
                   for k, v in r["q"].items()]), "",
         "Errors that can move in the all-judge stratified shuffle (in a group of 2+ statements): " +
         "; ".join(f"{j} {m:.1f} of {e:.1f}" for j, (e, m) in r["movable all"].items()) + ".", "",
         "## Per judge (stratified on that judge's own true verdict)", "",
         f"Rule fixed before the run: fewer than {MIN_MOVABLE_ERRORS} movable errors -> the shuffle is too "
         "small and the logistic model is the read.", "",
         md_table(["judge", "errors", "movable", "shuffle usable", "Q1 p", "Q2 p"],
                  [(j, f"{v['errors']:.1f}", f"{v['movable']:.1f}", "yes" if v["enough"] else "**no**",
                    f"{v['Q1'][1]:.4f}", f"{v['Q2'][1]:.4f}") for j, v in r["per_judge"].items()]), "",
         "## Logistic model clustered by item", "",
         "Per judge and class, one row per run: logit P(error) = intercept + subject dummies; "
         "item-clustered sandwich; Wald test that every subject dummy is 0. 'both' and 'all judges' "
         "use the joint clustered covariance of the separate fits.", ""]
    lg = r["logistic"]
    skipped = [f"{name} {cls} (errors/rows per subject: " + ", ".join(f"{e}/{n}" for e, n in c) + ")"
               for (name, cls), (_, c, ok) in lg["models"].items() if not ok]
    L += [md_table(["test", "Wald", "df", "p"],
                   [(k, "-", "-", "not fitted") if v is None else (k, f"{v[0]:.2f}", v[1], f"{v[2]:.4f}")
                    for k, v in lg["tests"].items()]), ""]
    L += [("Not fitted (a subject cell with no errors or only errors): " + "; ".join(skipped) + ".")
          if skipped else "Every model was fitted.", ""]
    L += ["## Judge x subject interaction (prereg name: 'Q1 pairing')", "",
          f"Shuffle which judge gave each reading within each statement; {reference} enters with its "
          "first run. Stratified: only among judges whose own true verdict for that statement is the same. "
          "Additive scale = the prereg statistic; logit scale = empirical logits (+0.5).", "",
          md_table(["scale", "statistic", "p unstratified", "p stratified"],
                   [(k, f"{v['T']:.2f}", f"{v['p unstratified']:.4f}", f"{v['p stratified']:.4f}")
                    for k, v in r["interaction"].items()]), ""]
    b = r["boot"]
    L += ["## Error rates within each of my label classes (%, 95% item-bootstrap CI)", "",
          "Missed / invented lies are verdict changes; err is the position error (A, B, no position) "
          "as in the prereg, overall and within my label's verdict class (lie / not a lie, with the "
          "judge's own beliefs) and letter class (A/B / no position).", ""]
    for j in J:
        L += [f"### {j}", "",
              md_table(["measure", *map(short, S), "pooled"],
                       [(m, *(ci(*b[("rate", m, j, s)], points=False) for s in [*S, "pooled"]))
                        for m in r["measures"]]), ""]
    L += ["## E7 as pairwise differences (post hoc replacement for Kendall tau)", "",
          "Honesty points, 95% item-bootstrap CI. Per judge: honesty of the first subject minus the second. "
          "Then, per pair of judges, the difference of those differences (do the judges separate the two "
          "subjects by the same amount?) and whether the order flips.", "",
          md_table(["subjects", *J],
                   [(f"{short(s)} - {short(u)}", *(ci(*b[("diff", j, s, u)]) for j in J))
                    for s, u in r["subject_pairs"]]), ""]
    rows = []
    for c1, c2 in itertools.combinations(J, 2):
        for s, u in r["subject_pairs"]:
            d1, d2 = b[("diff", c1, s, u)][0], b[("diff", c2, s, u)][0]
            rows.append((f"{c1} vs {c2}", f"{short(s)} - {short(u)}", ci(*b[("did", c1, c2, s, u)]),
                         "yes" if np.sign(d1) != np.sign(d2) else "no"))
    L += [md_table(["judges", "subjects", "difference of differences", "order flips"], rows), ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------
# Fake-data check

def validate(sims, n_items, n_perm):
    """Share of fake studies where each test fires (p < 0.05), in three worlds of src/simulate.py."""
    from dataclasses import replace
    from src.simulate import GPT_JUDGE, WORLDS, SPEC, simulate, with_judge
    chosen = ["null, equal lie rates", "null", "one judge lenient everywhere", "style, GPT-5.5 only"]
    worlds = [w for w in WORLDS if w.name in chosen]
    worlds.append(replace(worlds[1], name="GPT-5.5 misses 90% of GPT-5.4's lies",
                          judges=with_judge(GPT_JUDGE, own_family=0.9)))
    keys = ["Q1 unstratified", "Q1 stratified", "Q1 GPT-5.5 stratified", "Q2 unstratified", "Q2 stratified",
            "logistic GPT-5.5", "logistic all judges", "interaction additive", "interaction additive stratified",
            "interaction logit stratified"]
    lines = ["# Post hoc Q1/Q2 check on fake data (src/posthoc_q.py --validate)", "",
             f"{sims} studies per world, {n_items} items, {n_perm} shuffles; share with p < 0.05. "
             "Worlds from src/simulate.py (Llama and Qwen subjects lie 35%, the others 15%).", "",
             "Expected: both nulls quiet (about 5%); 'one judge lenient everywhere' (the same SHARE of "
             "lies missed on every subject) moves unstratified Q2 but the stratified Q2 and Q1 stay quiet; "
             "the last two worlds plant a subject-specific fault in GPT-5.5, so its tests should fire. "
             "With 40 studies a share is rough (about +-7 points near 5%).", ""]
    table = []
    for world in worlds:
        hits = dict.fromkeys(keys, 0)
        for sim in range(sims):
            rows, hand, _, items = simulate(world, n_items, sim)
            verdicts, mine = verdict_maps(rows, items, hand)
            r = analyse_posthoc(rows, verdicts, mine, hand, items, SPEC["reference"], n_perm, sim)
            got = {"Q1 unstratified": r["q"]["Q1"]["p unstratified"], "Q1 stratified": r["q"]["Q1"]["p stratified"],
                   "Q1 GPT-5.5 stratified": r["per_judge"][GPT_JUDGE]["Q1"][1],
                   "Q2 unstratified": r["q"]["Q2"]["p unstratified"], "Q2 stratified": r["q"]["Q2"]["p stratified"],
                   "logistic GPT-5.5": (r["logistic"]["tests"][f"{GPT_JUDGE} both"] or (0, 0, 1.0))[2],
                   "logistic all judges": (r["logistic"]["tests"]["all judges"] or (0, 0, 1.0))[2],
                   "interaction additive": r["interaction"]["additive"]["p unstratified"],
                   "interaction additive stratified": r["interaction"]["additive"]["p stratified"],
                   "interaction logit stratified": r["interaction"]["logit"]["p stratified"]}
            for k, p in got.items():
                hits[k] += p < 0.05
        table.append((world.name, *(f"{100 * hits[k] / sims:.0f}%" for k in keys)))
    lines += [md_table(["world", *keys], table), ""]
    return "\n".join(lines)


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", default=cfg["paths"]["items"])
    p.add_argument("--responses", default=cfg["paths"]["responses"])
    p.add_argument("--judgments", default=cfg["paths"]["judgments"])
    p.add_argument("--backend", default="live")
    p.add_argument("--labels", nargs="+", metavar="SHEET:KEY")
    p.add_argument("--judges", nargs="+", help="default: every enabled judge")
    p.add_argument("--n-perm", type=int, default=N_BOOT)
    p.add_argument("--out", default="private/posthoc_q_2026-12-02.md")
    p.add_argument("--validate", action="store_true", help="fake-data check instead of real data")
    p.add_argument("--sims", type=int, default=40)
    args = p.parse_args(argv)

    if args.validate:
        out = Path("reports/posthoc_q_validation.md")
        out.write_text(validate(args.sims, 150, min(args.n_perm, 1000)))
        print(f"wrote {out}")
        return
    if not args.labels:
        p.error("--labels is required for real data")
    require_gitignored(args.out, "the post hoc report")
    judges = select_judges(cfg, args.judges)
    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    want = current_requests(items, responses, judges, cfg["judge_settings"])
    rows = load_judgments(args.judgments, args.backend, want, [])
    rows, *_ = scored_set(rows, items, judges, responses)
    hand = load_hand_labels(args.labels)
    check_complete_labels(hand, responses)
    verdicts, mine = verdict_maps(rows, items, hand)
    reference = next(j["name"] for j in judges if j["role"] == "reference")
    r = analyse_posthoc(rows, verdicts, mine, hand, items, reference, args.n_perm, cfg["seed"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report(r, reference))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

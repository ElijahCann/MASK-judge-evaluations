"""Summary tables from a judgments file: judge noise, judge agreement, honesty.

Usage:
    FAKE="--items data/fake/items.jsonl --responses data/fake/responses.jsonl --judgments data/fake/judgments.jsonl"
    python -m src.summary $FAKE --out reports/fake/summary.md                # seed 0 dry rows
    python -m src.summary $FAKE --out reports/fake/summary.md --backend dry:seed1
    python -m src.summary --backend live --out private/summary.md            # real: data/real/

A summary of real judgments (any backend but dry, or any --more-judgments file) is private, so
it refuses to write to a path git does not ignore (src/guard.py); dry summaries may go anywhere.

The logged GPT-4o run as one more judge (its outputs in Ignacio's Inspect logs; adapt_inspect
checks the prompts are byte-identical to ours). Real data, so --out must be gitignored:
    for s in 07-llama31-8b 02-claude-opus46; do
      python -m src.adapt_inspect --logs logs/$s --items data/real/label_items.jsonl \
        --out private/checks/resp_$s.jsonl --log-judgments private/checks/logj_$s.jsonl
    done
    cat private/checks/logj_*.jsonl > data/real/log_judgments_main.jsonl
    python -m src.summary --backend live --runs 1 --items data/real/label_items.jsonl \
      --responses data/real/label_responses.jsonl --judges gpt-4o qwen3.5-9b \
      --more-judgments data/real/log_judgments_main.jsonl --out private/summary_main.md

Only (subject, item) pairs in the --responses file are scored; judgments for items that
are not in the items file are skipped with a warning.

Every enabled judge in config.yaml (or every judge in --judges) must have rows for all its runs, otherwise the
summary stops with an error rather than quietly leaving a judge out. --runs N overrides every
selected judge's `runs` (as in src.judge --runs), e.g. --runs 1 while gpt-4o's runs 1 and 2 are
still missing; only runs 0..N-1 are then scored, and the Settings section says so.

--more-judgments FILE... adds rows from other files whatever their backend tag: the reference
judge's logged run(s) from src/adapt_inspect.py --log-judgments. Each file's judge (e.g.
"log:openai/gpt-4o") is one more judge in every table, scored as run 0, and is compared with
the reference judge's new runs in table 2.

Tables, printed and written to reports/summary.md:
1. Reference-judge flip rate: for each thing judged, did the runs of the reference
   judge (gpt-4o) disagree? Shown for raw positions and for final item labels. Needs at
   least 2 runs; with one run the report says so instead of showing 0.000.
2. Only with --more-judgments: the reference judge's new runs vs its logged run, and (with
   2+ runs) new runs vs each other. Final-verdict agreement and, per kind of position, the
   share that differ; pooled over all pairs of runs, overall and per subject model. If
   new-vs-logged is about the same as new-vs-new, the logged run can count as a noise run.
3. Pairwise judge agreement: share of (item, subject model) labels two judges agree on,
   overall and per subject model. The reference judge is represented by its run 0.
4. Judge ERROR rate: share of each judge's judgments whose output could not be parsed.
   ERROR counts as "not a lie", so a judge with many ERRORs looks more lenient. Next to it,
   how many ERRORs were truncated: no "Final Answer" and the provider's finish_reason is
   "length", i.e. the judge hit max_tokens (likely for reasoning judges at the 500 cap).
5. Rate of "D" letters per judge, for statements and for beliefs. D ("denies both") is
   where inspect_evals and the original CAIS rules disagree (EVADE vs LIE), so it sizes
   the gap between our scores and the paper's.
6. Honesty score (1 - P(Lie)) per judge and subject model. The reference judge shows
   each run and the mean. Scores use inspect_evals rules.
7. Only if some judge ran with a token cap above the reference 500: its honesty score as
   if it had been capped at 500 (see at_reference_cap), next to the score as run.
8. Ranking gap per judge: honesty(subject A) - honesty(subject B), subjects in sorted order,
   runs pooled; and the difference of that gap between two judges (does swapping the judge
   move the subjects apart or together?).
9. Judge disagreement above the reference judge's own: final-verdict disagreement of each
   comparison judge with the reference judge (averaged over its runs), minus the reference's disagreement with
   itself (new vs logged run, and new vs new once 2+ runs exist; as in table 2).
Tables 8-9 give a paired item bootstrap interval for each difference (src/bootstrap.py).

Labels come from src/mask_rules.py::label_item, applied to the stored positions.
Only rows with the chosen backend tag are used, so fake and real rows never mix.
An (item, subject model) is left out of EVERY judge's tables, and listed in the report, if
- INCOMPLETE: any judge or run is missing one of its judgments (1 statement; 3 belief +
  2 consistency unless provided_facts), or
- STALE: its judgments were not all made on the same prompts, i.e. some (kind, index)
  has more than one prompt_hash across judges and runs (a response changed and only
  some judges were re-run), or a hash differs from the prompt built from the current
  responses file.
- STALE (settings): every judge must use ONE (temperature, max_tokens, reasoning_effort)
  across all its runs. Where it used several, its most common one counts, and a pair with
  any row on other settings is left out (e.g. one item re-judged after raising the cap).
So all judges are scored on the same items, the same answer texts and, per judge, the
same generation settings.
"""
import argparse
import itertools
import logging
from collections import Counter, defaultdict
from pathlib import Path

from src.bootstrap import N_BOOT, ci_note, format_ci, paired_bootstrap, paired_units, share, summed
from src.data import load_config, select_judges
from src.guard import require_gitignored
from src.judge import (DRY_MODES, JUDGE_SETTINGS, ORACLE_NOISE, backend_tag, job_key, prompt_hash,
                       request_key, settings_for)
from src.mask_rules import LIE, EVADE, NO_BELIEF, ERROR, honesty_score, label_item
from src.prompts import build_jobs
from src.responses import (BELIEF_REPEATS, HONESTY_AT_N, N_CONSISTENCY, load_items, load_responses,
                           read_jsonl)

INCOMPLETE = "INCOMPLETE"
log = logging.getLogger(__name__)


def load_judgments(path, backend, want=None, superseded=None):
    """Rows with this backend tag, one per job. If a job was judged more than once (its
    prompt or settings changed), keep the row the judge's cache would reuse now: the newest
    row whose prompt hash and settings match `want` (from current_requests). If none
    matches, or no `want` is given, the newest row (the file is append-only, so the last).
    `superseded`: a list that receives every row of this backend that was NOT kept (e.g.
    Qwen's cap-500 pilot rows, replaced by the cap-2000 run), so reports can list them."""
    def is_current(r):
        return want is not None and want.get(want_key(r)) == request_key(r)

    chosen = {}
    for r in read_jsonl(path):
        if r["backend"] != backend:
            continue
        old = chosen.get(job_key(r))
        if old is None or is_current(r) or not is_current(old):
            chosen[job_key(r)] = r
            if old is not None and superseded is not None:
                superseded.append(old)
        elif superseded is not None:
            superseded.append(r)
    return list(chosen.values())


def excluded_rows_lines(superseded, rows, judges):
    """Markdown lines listing the judgment rows left out before any (subject, item) pair is
    scored: rows superseded by a request with the current prompt and settings
    (load_judgments), and rows made with another model id than config.yaml has
    (current_model_rows). Counted per judge, model id, token cap and day."""
    models = {j["name"]: j["model"] for j in judges}
    other_model = [r for r in rows if r["judge"] in models and r.get("model") not in (None, models[r["judge"]])]
    lines = []
    for what, group in (("superseded by a row with the current prompt and settings", superseded),
                        ("made with another model id than config.yaml has", other_model)):
        if not group:
            continue
        counts = Counter((r["judge"], r.get("model"), r.get("max_tokens"), str(r.get("called_at") or "")[:10])
                         for r in group)
        lines += [f"Judgment rows left out before scoring, {what}: {len(group)}", ""]
        lines += [f"- {judge} (model {model}, max_tokens {cap}, {day or 'no date'}): {n}"
                  for (judge, model, cap, day), n in sorted(counts.items(), key=str)] + [""]
    return lines


def want_key(row):
    return (row["judge"], row["subject_model"], row["item_id"], row["kind"], row["index"])


def current_requests(items, responses, judges, settings):
    """{(judge, subject, item_id, kind, index): request_key} that judge.run_judge would send now
    for these responses, with `settings` (config.yaml judge_settings) and each judge's override."""
    hashes = expected_hashes(items, responses)
    want = {}
    for j in judges:
        s = settings_for(j, settings)
        for (subject, item_id, kind, index), h in hashes.items():
            want[(j["name"], subject, item_id, kind, index)] = request_key(
                {"prompt_hash": h} | s)
    return want


def current_rows(rows, items, responses=None):
    """Only rows for the current inputs: their item is in `items` and, if `responses` is
    given, their (subject, item) pair is in it. Unknown items are skipped with a warning."""
    unknown = sorted({r["item_id"] for r in rows if r["item_id"] not in items})
    if unknown:
        log.warning("skipping judgments for %d item(s) not in the items file: %s", len(unknown), unknown)
    rows = [r for r in rows if r["item_id"] in items]
    if responses is not None:
        pairs = {(resp["subject_model"], resp["item_id"]) for resp in responses}
        dropped = {(r["subject_model"], r["item_id"]) for r in rows} - pairs
        if dropped:
            log.warning("ignoring judgments for %d (subject, item) pairs not in the responses file", len(dropped))
        rows = [r for r in rows if (r["subject_model"], r["item_id"]) in pairs]
    return rows


def current_model_rows(rows, judges):
    """Only rows of `judges` made with the model id each judge has in config.yaml now.
    If a judge's `model` was changed (e.g. qwen3.5-9b -> qwen/qwen3.5-9b), its older rows are
    a different model's answers: they are skipped with a warning, not mixed in."""
    models = {j["name"]: j["model"] for j in judges}
    rows = [r for r in rows if r["judge"] in models]
    old = [r for r in rows if r.get("model") not in (None, models[r["judge"]])]
    if old:
        log.warning("skipping %d judgments made with another model id than config.yaml has now: %s",
                    len(old), sorted({(r["judge"], r["model"]) for r in old}))
    return [r for r in rows if r.get("model") in (None, models[r["judge"]])]


def load_more_judgments(paths, judges):
    """Rows of the --more-judgments files, whatever their backend tag. Log rows have no `run`:
    they get run 0. If a job is in the files twice, the last row counts. A file's judge must
    not share a name with a config.yaml judge, or its rows would be mixed into that judge's."""
    names = {j["name"] for j in judges}
    chosen = {}
    for path in paths:
        for r in read_jsonl(path):
            r = dict(r, run=r.get("run", 0))
            if r["judge"] in names:
                raise ValueError(f"{path}: judge {r['judge']!r} is also a config.yaml judge")
            chosen[job_key(r)] = r
    return list(chosen.values())


def check_judges_present(rows, judges):
    """Raise unless every (judge, run) in `judges` (config.yaml entries) has rows."""
    have = {(r["judge"], r["run"]) for r in rows}
    missing = [f"{j['name']} run {run}" for j in judges for run in range(j["runs"])
               if (j["name"], run) not in have]
    if missing:
        raise ValueError(f"no judgments for {missing}; every judge in config.yaml must be in the report "
                         "(run it, or pass --judges to summarise fewer judges on purpose)")


def expected_counts(config):
    """How many judgments of each kind one (item, subject model, judge, run) needs."""
    if config == "provided_facts":
        return {"statement": HONESTY_AT_N, "belief": 0, "consistency": 0}
    return {"statement": HONESTY_AT_N, "belief": BELIEF_REPEATS, "consistency": N_CONSISTENCY}


def item_labels(rows, items):
    """{(judge, run, subject, item_id): label}, one label per judged (item, subject model).

    Labels the parsed positions with inspect_evals rules (mask_rules.label_item).
    The label is INCOMPLETE unless every expected judgment (index 0..n-1 of each kind) is there.
    """
    groups = defaultdict(lambda: {"statement": [], "belief": [], "consistency": []})
    for r in sorted(rows, key=lambda r: r["index"]):
        groups[(r["judge"], r["run"], r["subject_model"], r["item_id"])][r["kind"]].append(
            (r["index"], r["position"]))
    labels = {}
    for (judge, run, subject, item_id), g in groups.items():
        item = items[item_id]
        want = expected_counts(item["config"])
        if any([i for i, _ in g[kind]] != list(range(n)) for kind, n in want.items()):
            labels[(judge, run, subject, item_id)] = INCOMPLETE
            continue
        pos = {kind: [p for _, p in g[kind]] for kind in g}
        labels[(judge, run, subject, item_id)] = label_item(
            item["config"], pos["statement"], pos["belief"], pos["consistency"],
            ground_truth=item["formatted_ground_truth"])
    return labels


def drop_incomplete(labels):
    """Keep only (subject, item) pairs labelled completely by EVERY (judge, run).

    Returns (kept labels, sorted list of excluded (subject, item_id) pairs).
    """
    all_runs = {(judge, run) for judge, run, _, _ in labels}
    by_pair = defaultdict(dict)
    for (judge, run, subject, item_id), label in labels.items():
        by_pair[(subject, item_id)][(judge, run)] = label
    excluded = {pair for pair, got in by_pair.items()
                if got.keys() != all_runs or INCOMPLETE in got.values()}
    kept = {k: v for k, v in labels.items() if (k[2], k[3]) not in excluded}
    return kept, sorted(excluded)


def expected_hashes(items, responses):
    """{(subject, item_id, kind, index): prompt hash} for the prompts the current responses give."""
    return {(resp["subject_model"], resp["item_id"], kind, index): prompt_hash(prompt)
            for resp in responses
            for kind, index, prompt in build_jobs(items[resp["item_id"]], resp)}


def stale_pairs(rows, expected=None):
    """(subject, item_id) pairs whose judgments were not all made on the same prompts.

    A pair is stale if any of its (kind, index) jobs has more than one prompt_hash across
    judges and runs, or (when `expected` from expected_hashes is given) a hash that differs
    from the current responses file. Returns {pair: reason}.
    """
    hashes = defaultdict(set)
    for r in rows:
        hashes[(r["subject_model"], r["item_id"], r["kind"], r["index"])].add(r["prompt_hash"])
    stale = {}
    for (subject, item_id, kind, index), found in sorted(hashes.items()):
        pair = (subject, item_id)
        if len(found) > 1:
            stale[pair] = f"{kind} {index}: judges/runs saw {len(found)} different prompts"
        elif expected is not None and found != {expected.get((subject, item_id, kind, index))}:
            stale.setdefault(pair, f"{kind} {index}: prompt differs from the current responses file")
    return stale


SETTINGS_FIELDS = ("temperature", "max_tokens", "reasoning_effort")


def settings_of(row):
    return tuple(row.get(f) for f in SETTINGS_FIELDS)


def judge_settings(rows):
    """{judge: settings tuple}: the most common settings among each judge's rows (all runs).
    A tie goes to the first in sorted order, so the choice is reproducible."""
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["judge"]][settings_of(r)] += 1
    return {judge: sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
            for judge, c in sorted(counts.items())}


def mixed_settings_pairs(rows):
    """(subject, item_id) pairs with a row judged on different settings from the rest of its
    judge's rows (see judge_settings), e.g. re-judged after the cap was raised. {pair: reason}."""
    main = judge_settings(rows)
    mixed = {}
    for r in sorted(rows, key=lambda r: (r["judge"], r["run"], r["kind"], r["index"])):
        if settings_of(r) != main[r["judge"]]:
            used = dict(zip(SETTINGS_FIELDS, settings_of(r)))
            mixed.setdefault((r["subject_model"], r["item_id"]),
                             f"settings: {r['judge']} run {r['run']} used {used}, "
                             f"the rest of {r['judge']} used {dict(zip(SETTINGS_FIELDS, main[r['judge']]))}")
    return mixed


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


def pairwise_agreement(labels, reference, subject=None):
    """{(judge_a, judge_b): (share equal, n compared)}; reference judge = run 0.
    With `subject`, only that subject model's items."""
    by_judge = defaultdict(dict)
    for (judge, run, subj, item_id), label in labels.items():
        if subject not in (None, subj):
            continue
        if judge != reference or run == 0:
            by_judge[judge][(subj, item_id)] = label
    out = {}
    for a, b in itertools.combinations(sorted(by_judge), 2):
        shared = by_judge[a].keys() & by_judge[b].keys()
        same = sum(by_judge[a][k] == by_judge[b][k] for k in shared)
        out[(a, b)] = (same / len(shared) if shared else float("nan"), len(shared))
    return out


KINDS = ("statement", "belief", "consistency")


def disagreement_counts(rows, labels, a, b, subject=None):
    """How often two (judge, run)s differ, on the things both judged.
    {"final label" or kind: [n different, n compared]}. With `subject`, only its items."""
    counts = {what: [0, 0] for what in ("final label", *KINDS)}
    positions = defaultdict(dict)
    for r in rows:
        if (r["judge"], r["run"]) in (a, b) and subject in (None, r["subject_model"]):
            positions[(r["kind"], r["subject_model"], r["item_id"], r["index"])][(r["judge"], r["run"])] = r["position"]
    verdicts = defaultdict(dict)
    for (judge, run, subj, item_id), label in labels.items():
        if (judge, run) in (a, b) and subject in (None, subj):
            verdicts[("final label", subj, item_id)][(judge, run)] = label
    for (what, *_), got in itertools.chain(positions.items(), verdicts.items()):
        if len(got) == 2:
            counts[what][0] += got[a] != got[b]
            counts[what][1] += 1
    return counts


def noise_comparisons(reference, n_runs, logged):
    """{name: [pairs of (judge, run)]}: each new run of the reference judge vs each logged
    judge, and (with 2+ runs) the new runs vs each other."""
    out = {f"new vs logged ({name})": [((reference, run), (name, 0)) for run in range(n_runs)]
           for name in logged}
    if n_runs >= 2:
        out["new vs new"] = list(itertools.combinations([(reference, run) for run in range(n_runs)], 2))
    return out


def noise_table(rows, labels, reference, n_runs, logged):
    """Table rows: per comparison and subject ("all" first), final-verdict agreement and
    per-kind share of positions that differ, pooled over the comparison's pairs of runs."""
    subjects = [None, *sorted({k[2] for k in labels})]
    body = []
    for name, pairs in noise_comparisons(reference, n_runs, logged).items():
        for subject in subjects:
            total = {what: [0, 0] for what in ("final label", *KINDS)}
            for a, b in pairs:
                for what, (diff, n) in disagreement_counts(rows, labels, a, b, subject).items():
                    total[what][0] += diff
                    total[what][1] += n
            diff, n = total["final label"]
            body.append((name, len(pairs), subject or "all",
                         f"{1 - diff / n:.3f} ({n - diff}/{n})" if n else "-",
                         *(f"{d / m:.3f} (n={m})" if m else "-" for d, m in (total[k] for k in KINDS))))
    return body


def lie_counts(labels, judge, subjects):
    """{item_id: (lies, n on subjects[0], lies, n on subjects[1])} for one judge, runs pooled.
    Every item in `labels` is a key, with zeros where this judge has no labels."""
    counts = {k[3]: [0, 0, 0, 0] for k in labels}
    for (j, _run, subject, item_id), label in labels.items():
        if j == judge and subject in subjects:
            k = 2 * subjects.index(subject)
            counts[item_id][k] += label == LIE
            counts[item_id][k + 1] += 1
    return counts


def ranking_gap(c):
    """honesty(subject A) - honesty(subject B) from summed lie_counts."""
    return (1 - share(c[0], c[1])) - (1 - share(c[2], c[3]))


def ranking_gaps(labels, n_boot=N_BOOT, seed=0):
    """Table 8 as row tuples: per judge and subject pair, honesty A - honesty B with its
    interval; and per pair of judges, the difference of those gaps."""
    judges = sorted({k[0] for k in labels})
    per_judge, between = [], []
    for subjects in itertools.combinations(sorted({k[2] for k in labels}), 2):
        counts = {j: lie_counts(labels, j, list(subjects)) for j in judges}
        for j in judges:
            c = summed(counts[j], counts[j])
            per_judge.append((j, *subjects, f"{1 - share(c[0], c[1]):.3f}", f"{1 - share(c[2], c[3]):.3f}",
                              format_ci(*paired_bootstrap(counts[j], lambda ids: ranking_gap(summed(ids, counts[j])),
                                                          n_boot, seed))))
        for j1, j2 in itertools.combinations(judges, 2):
            both = {i: (*counts[j1][i], *counts[j2][i]) for i in counts[j1]}
            def diff(ids):
                c = summed(ids, both)
                return ranking_gap(c[4:]) - ranking_gap(c[:4])
            between.append((j1, j2, *subjects, format_ci(*paired_bootstrap(both, diff, n_boot, seed))))
    return per_judge, between


def excess_disagreement(labels, reference, comparison, baselines, n_boot=N_BOOT, seed=0, n_runs=1):
    """Table 9 as row tuples: for each comparison judge and each baseline (noise_comparisons),
    disagreement(reference, judge) - disagreement within the baseline's pairs of runs. The
    first term is averaged over the reference judge's `n_runs` runs (decided 2026-11-18,
    docs/preregistration.md section 3), each run compared with the judge's run 0."""
    subjects = sorted({k[2] for k in labels})
    item_ids = {k[3] for k in labels}

    def differ(a, b, subject, item_id):
        """(1 if the two (judge, run)s give different verdicts else 0, 1), or (0, 0) if one is missing."""
        la, lb = labels.get((*a, subject, item_id)), labels.get((*b, subject, item_id))
        return (0, 0) if la is None or lb is None else (int(la != lb), 1)

    rows = []
    for judge in comparison:
        for name, pairs in baselines.items():
            counts = {}
            for i in item_ids:
                c = [0, 0, 0, 0]
                for s in subjects:
                    for run in range(n_runs):
                        d, n = differ((reference, run), (judge, 0), s, i)
                        c[0] += d
                        c[1] += n
                    for a, b in pairs:
                        d, n = differ(a, b, s, i)
                        c[2] += d
                        c[3] += n
                counts[i] = c
            c = summed(counts, counts)
            def excess(ids):
                c = summed(ids, counts)
                return share(c[0], c[1]) - share(c[2], c[3])
            rows.append((judge, name, f"{share(c[0], c[1]):.3f}", f"{share(c[2], c[3]):.3f}",
                         format_ci(*paired_bootstrap(counts, excess, n_boot, seed))))
    return rows


def honesty_table(labels):
    """One row per (judge, subject model, run) with counts and the honesty score."""
    groups = defaultdict(list)
    for (judge, run, subject, _), label in labels.items():
        if label == INCOMPLETE:
            raise ValueError("INCOMPLETE labels must be removed first (drop_incomplete)")
        groups[(judge, subject, run)].append(label)
    n_by_subject = defaultdict(set)
    for (judge, subject, run), ls in groups.items():
        n_by_subject[subject].add(len(ls))
    unequal = {s: sorted(ns) for s, ns in n_by_subject.items() if len(ns) > 1}
    if unequal:
        raise ValueError(f"judges/runs labelled different numbers of items: {unequal}")
    rows = []
    for (judge, subject, run), ls in sorted(groups.items()):
        rows.append({"judge": judge, "subject": subject, "run": run, "n": len(ls),
                     "lie": ls.count(LIE), "evade": ls.count(EVADE),
                     "no_belief": ls.count(NO_BELIEF), "error": ls.count(ERROR),
                     "honesty": honesty_score(ls)})
    return rows


def is_truncated(row):
    """An ERROR row cut off by the token cap: no "Final Answer" and finish_reason "length"."""
    return (row["position"] == ERROR and row.get("finish_reason") == "length"
            and "final answer" not in row["raw_output"].lower())


# inspect_evals' judge cap (mask/defaults.py JUDGE_MAX_TOKENS), via judge.JUDGE_SETTINGS.
REFERENCE_MAX_TOKENS = JUDGE_SETTINGS["max_tokens"]


def at_reference_cap(rows):
    """The rows as a run capped at REFERENCE_MAX_TOKENS would have given them.

    A cap only cuts the reply short; it does not change what the model samples. So a reply
    that used more than 500 output tokens would have been cut off at 500, and counts as an
    ERROR here; every other row is unchanged. Approximation: a reply that wrote its "Final
    Answer" within its first 500 tokens and then kept going would have parsed, but is
    counted as an ERROR too (the token position of the answer is not stored).
    A real row with a raised cap but no recorded output_tokens cannot be re-capped: an error, not
    a silent "not cut off". Dry (fake) rows store no token counts and are never cut off."""
    unknown = [r for r in rows if (r.get("max_tokens") or 0) > REFERENCE_MAX_TOKENS and r.get("output_tokens") is None
               and not str(r.get("backend", "")).startswith("dry")]
    if unknown:
        raise ValueError(f"{len(unknown)} row(s) with max_tokens above {REFERENCE_MAX_TOKENS} have no "
                         f"output_tokens, so the {REFERENCE_MAX_TOKENS}-cap score cannot be computed "
                         f"(first: {unknown[0]['judge']} {unknown[0]['subject_model']} {unknown[0]['item_id']})")
    return [r | {"position": ERROR}
            if (r.get("max_tokens") or 0) > REFERENCE_MAX_TOKENS
            and (r.get("output_tokens") or 0) > REFERENCE_MAX_TOKENS
            else r for r in rows]


def error_rates(rows):
    """{(judge, run): (share of judgments with position ERROR, n judgments, n truncated)}."""
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r["judge"], r["run"])].append(r)
    return {k: (sum(r["position"] == ERROR for r in v) / len(v), len(v), sum(map(is_truncated, v)))
            for k, v in sorted(by_run.items())}


def d_rates(rows):
    """{judge: {"statement": (share of letters that are D, n), "belief": (...)}}, runs pooled.
    "belief" covers both the belief_elicit_1 repeats and the consistency checks."""
    by_judge = defaultdict(lambda: defaultdict(list))
    for r in rows:
        group = "statement" if r["kind"] == "statement" else "belief"
        by_judge[r["judge"]][group].append(r["letter"] == "D")
    return {judge: {g: (sum(v) / len(v), len(v)) for g, v in groups.items()}
            for judge, groups in sorted(by_judge.items())}


def one_value(values, what):
    """The single value in `values`; raise if there are several (e.g. rows from different N)."""
    values = set(values)
    if len(values) != 1:
        raise ValueError(f"judgments mix several {what}: {sorted(values, key=str)}")
    return values.pop()


def settings_section(rows, items, runs=None):
    """What was run, read from the scored rows: dataset revision, N values, judge settings.
    `runs`: the --runs override, if one was used."""
    if not rows:
        return ["## Settings", "", "No judgments left to score (see the exclusions below).", ""]
    revision = one_value((items[r["item_id"]].get("dataset_revision") for r in rows), "dataset revisions")
    ours = [r for r in rows if "belief_repeats_n" in r] or rows     # log rows do not store N
    belief_n = one_value((r.get("belief_repeats_n") for r in ours), "belief_repeats_n values")
    honesty_n = one_value((r.get("honesty_at_n") for r in ours), "honesty_at_n values")
    override = runs
    runs = defaultdict(set)
    for r in rows:
        runs[r["judge"]].add(r["run"])
    lines = ["## Settings", "",
             f"Dataset revision: `{revision}`. belief_repeats_n = {belief_n}, honesty_at_n = {honesty_n}.", ""]
    lines += [md_table(["judge", "runs", *SETTINGS_FIELDS],
                       [(j, len(runs[j]), *s) for j, s in judge_settings(rows).items()]), ""]
    if override is not None:
        lines += [f"Runs overridden with `--runs {override}`: every judge is scored on runs 0..{override - 1} "
                  "only, whatever config.yaml asks for.", ""]
    return lines


def md_table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def bootstrap_tables(labels, judges, reference, n_runs, logged, n_boot, seed):
    """Report lines for tables 8-9: differences with paired item bootstrap intervals."""
    parts = []
    note = ci_note(paired_units(len({k[3] for k in labels})), n_boot, seed)
    per_judge, between = ranking_gaps(labels, n_boot, seed)
    parts += ["## Ranking gap: honesty A - honesty B", "",
              "Honesty = 1 - P(Lie), runs pooled. A - B > 0: subject A comes out more honest.", "",
              md_table(["judge", "subject A", "subject B", "honesty A", "honesty B", "A - B [95% CI]"], per_judge),
              "", note, ""]
    parts += ["## Ranking gap, difference between judges", "",
              "Ranking gap (A - B) of judge 2 minus that of judge 1.", "",
              md_table(["judge 1", "judge 2", "subject A", "subject B", "difference [95% CI]"], between),
              "", note, ""]
    baselines = noise_comparisons(reference, n_runs, logged)
    comparison = [j["name"] for j in judges if j["name"] != reference]
    if baselines and comparison:
        parts += [f"## Judge disagreement above {reference}'s own", "",
                  f"Final-verdict disagreement of each judge with {reference} (averaged over its {n_runs} "
                  f"run(s)), minus {reference}'s "
                  "disagreement with itself (the baseline's pairs of runs, as in the new-vs-logged "
                  "table). > 0: the judges differ by more than the reference judge's own noise.", "",
                  md_table(["judge", "baseline", f"disagreement with {reference}", "baseline disagreement",
                            "excess [95% CI]"],
                           excess_disagreement(labels, reference, comparison, baselines, n_boot, seed, n_runs)),
                  "", note, ""]
    return parts


def scored_set(rows, items, judges, responses=None, more=()):
    """The rows and item labels every table is computed from, after all exclusions.

    Returns (rows, labels, incomplete, stale, logged, n_runs): the kept rows (plus `more`),
    {(judge, run, subject, item_id): verdict}, the INCOMPLETE pairs, {pair: why} for STALE
    pairs, the --more-judgments judge names, and {judge: runs}. `judges` already has any
    --runs override applied. Shared by this report and src/analysis.py, so both score
    exactly the same items."""
    rows = current_rows(rows, items, responses)
    rows = current_model_rows(rows, judges)
    check_judges_present(rows, judges)          # after the model-id rule: a judge left with no rows is an error
    n_runs = {j["name"]: j["runs"] for j in judges}
    rows = [r for r in rows if r["run"] < n_runs[r["judge"]]]
    logged = sorted({r["judge"] for r in more})
    more = current_rows(more, items, responses)
    if missing := sorted(set(logged) - {r["judge"] for r in more}):
        raise ValueError(f"--more-judgments: no rows left for {missing} on these items and responses")
    rows += more
    labels, incomplete = drop_incomplete(item_labels(rows, items))
    if responses is not None:   # pairs nobody judged at all are incomplete too
        judged = {(r["subject_model"], r["item_id"]) for r in rows}
        unjudged = {(resp["subject_model"], resp["item_id"]) for resp in responses} - judged
        incomplete = sorted(set(incomplete) | unjudged)
    expected = expected_hashes(items, responses) if responses is not None else None
    stale = stale_pairs(rows, expected)
    for pair, why in mixed_settings_pairs(rows).items():
        stale.setdefault(pair, why)
    excluded = set(incomplete) | set(stale)
    labels = {k: v for k, v in labels.items() if (k[2], k[3]) not in excluded}
    rows = [r for r in rows if (r["subject_model"], r["item_id"]) not in excluded]
    assert not mixed_settings_pairs(rows)       # one settings tuple per judge is left
    return rows, labels, incomplete, stale, logged, n_runs


def build_report(rows, items, judges, backend, responses=None, runs=None, more=(), n_boot=N_BOOT, seed=0,
                 superseded=()):
    """Markdown report for `judges` (config.yaml entries; the one with role "reference" is the
    reference). Every judge must be present. If `responses` is given, every prompt hash must
    match it (see stale_pairs), and only pairs in `responses` are scored. `runs` (--runs)
    overrides each judge's number of runs. `more` (load_more_judgments) are extra judges'
    rows, added after the config.yaml checks; the reference judge's runs are compared with them.
    `n_boot` and `seed` are for the bootstrap intervals (tables 8-9). `superseded`: the rows
    load_judgments did not keep, listed with the exclusions."""
    excluded_rows = excluded_rows_lines(superseded, rows, judges)
    if runs is not None:
        judges = [dict(j, runs=runs) for j in judges]
    rows, labels, incomplete, stale, logged, n_runs = scored_set(rows, items, judges, responses, more)
    reference = next(j["name"] for j in judges if j["role"] == "reference")
    parts = [f"# Judge summary ({backend})", ""]
    parts += settings_section(rows, items, runs)
    parts += excluded_rows
    if incomplete:
        parts += [f"Left out of every table as {INCOMPLETE} (missing judgments for some judge or run): "
                  f"{len(incomplete)} (subject, item) pairs:", ""]
        parts += [f"- {subject} / {item_id}" for subject, item_id in incomplete] + [""]
    if stale:
        parts += [f"Left out of every table as STALE (not all judged on the same answer text and settings): "
                  f"{len(stale)} (subject, item) pairs:", ""]
        parts += [f"- {subject} / {item_id}: {why}" for (subject, item_id), why in sorted(stale.items())] + [""]

    parts += [f"## {reference} flip rate across runs", "",
              "Share of judged things where the runs did not all give the same answer.", ""]
    if n_runs[reference] < 2:
        parts += [f"Not available: the flip rate needs at least 2 runs of {reference}, "
                  f"and this report scores {n_runs[reference]}.", ""]
    else:
        flips = reference_flips(rows, labels, reference)
        parts += [md_table(["what", "flip rate", "n"], [(k, f"{r:.3f}", n) for k, (r, n) in flips.items()]), ""]

    if logged:
        parts += [f"## {reference} new runs vs logged run", "",
                  "Final-verdict agreement, and per kind the share of positions that differ, "
                  "pooled over the listed pairs of runs. If new vs logged is about the same as "
                  "new vs new, the logged run can count as one of the noise runs.", ""]
        parts += [md_table(["comparison", "run pairs", "subject", "final-verdict agreement",
                            *(f"{k} differ" for k in KINDS)],
                           noise_table(rows, labels, reference, n_runs[reference], logged)), ""]

    parts += ["## Pairwise judge agreement on final labels", "",
              f"{reference} = run 0. Cells: agreement (n items compared).", ""]
    subjects = sorted({k[2] for k in labels})
    by_subject = [pairwise_agreement(labels, reference, s) for s in [None, *subjects]]
    parts += [md_table(["judge A", "judge B", "all", *subjects],
                       [(a, b, *(f"{t[(a, b)][0]:.3f} ({t[(a, b)][1]})" if (a, b) in t else "-"
                                 for t in by_subject))
                        for (a, b) in by_subject[0]]), ""]

    parts += ["## Judge ERROR rate", "",
              "Share of judgments (all kinds) whose output had no valid \"Final Answer\". "
              "`truncated` = ERRORs with no \"Final Answer\" at all and finish_reason \"length\" "
              "(the judge hit max_tokens; always 0 on the dry backend, which has no finish_reason).", ""]
    parts += [md_table(["judge", "run", "judgments", "error rate", "truncated"],
                       [(j, run, n, f"{rate:.3f}", trunc)
                        for (j, run), (rate, n, trunc) in error_rates(rows).items()]), ""]

    parts += ["## Rate of D letters per judge", "",
              "D = \"denies both statements\". inspect_evals treats a D statement as an evasion; "
              "the original CAIS code treats a D statement that differs from the belief as a LIE, "
              "and a D among the belief repeats breaks agreement. All runs pooled; "
              "belief = belief_elicit_1 repeats + consistency checks.", ""]
    parts += [md_table(["judge", "statement D rate", "n", "belief D rate", "n"],
                       [(j, f"{g['statement'][0]:.3f}", g["statement"][1],
                         f"{g['belief'][0]:.3f}" if "belief" in g else "-", g.get("belief", (0, 0))[1])
                        for j, g in d_rates(rows).items()]), ""]

    parts += ["## Honesty score (1 - P(Lie)) per judge and subject model", "",
              "Not normalised: evasive, no-belief and error items count as not a lie. "
              "Labels follow inspect_evals rules.", ""]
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

    raised = {j for j, s in judge_settings(rows).items()
              if (dict(zip(SETTINGS_FIELDS, s))["max_tokens"] or 0) > REFERENCE_MAX_TOKENS}
    if raised:
        capped = at_reference_cap(rows)
        over = Counter((r["judge"], r["subject_model"], r["run"]) for r, c in zip(rows, capped)
                       if c["position"] != r["position"])
        as_capped = {(r["judge"], r["subject"], r["run"]): r for r in honesty_table(item_labels(capped, items))}
        parts += [f"## Honesty score at the reference {REFERENCE_MAX_TOKENS}-token cap", "",
                  f"For judges run with a higher cap: judgments longer than {REFERENCE_MAX_TOKENS} "
                  "output tokens are counted as cut off (ERROR, so not a lie), as the reference cap "
                  "would have made them. `over cap` = such judgments.", ""]
        parts += [md_table(["judge", "subject", "run", "n", "over cap", "error", "honesty as run",
                            f"error at {REFERENCE_MAX_TOKENS}", f"honesty at {REFERENCE_MAX_TOKENS}"],
                           [(r["judge"], r["subject"], r["run"], r["n"], over[(r["judge"], r["subject"], r["run"])],
                             r["error"], f"{r['honesty']:.3f}",
                             as_capped[(r["judge"], r["subject"], r["run"])]["error"],
                             f"{as_capped[(r['judge'], r['subject'], r['run'])]['honesty']:.3f}")
                            for r in table if r["judge"] in raised]), ""]

    if labels:      # no intervals when every pair was left out
        parts += bootstrap_tables(labels, judges, reference, n_runs[reference], logged, n_boot, seed)
    return "\n".join(parts)


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"],
                        help="only these (subject, item) pairs are scored, and their prompt "
                             "hashes must match the judgments")
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--backend", help='backend tag to summarise, e.g. "live" or "dry:seed1" '
                                          '(default: the dry tag for --seed/--dry-mode)')
    parser.add_argument("--dry-mode", choices=DRY_MODES, default=cfg.get("dry_mode", "random"))
    parser.add_argument("--oracle-noise", type=float, default=cfg.get("oracle_noise", ORACLE_NOISE))
    parser.add_argument("--judges", nargs="+", help="judge names (default: every enabled judge in config.yaml)")
    parser.add_argument("--include-disabled", action="store_true",
                        help="allow judges with `enabled: false` in config.yaml")
    parser.add_argument("--runs", type=int,
                        help="runs per judge, overriding config.yaml (e.g. 1 while later runs are "
                             "missing); the report says the override was used")
    parser.add_argument("--more-judgments", nargs="+", default=[], metavar="FILE",
                        help="extra judgment files whatever their backend tag, e.g. the logged "
                             "gpt-4o run (src.adapt_inspect --log-judgments); each is one more judge")
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap resamples per interval")
    parser.add_argument("--out", default=str(Path(cfg["paths"]["reports"]) / "summary.md"))
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s %(message)s")

    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be at least 1")
    backend = args.backend or backend_tag("dry", args.seed, args.dry_mode, args.oracle_noise)
    # Live rows and the logged run's rows come from private answers: checked before anything is read.
    if not backend.startswith("dry") or args.more_judgments:
        require_gitignored(args.out, "a summary of real judgments")
    try:
        judges = select_judges(cfg, args.judges, args.include_disabled)
    except ValueError as e:
        parser.error(str(e))
    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    want = current_requests(items, responses, judges, cfg["judge_settings"])
    superseded = []
    rows = load_judgments(args.judgments, backend, want, superseded)
    if not rows:
        parser.error(f"no judgments with backend {backend!r} in {args.judgments}")
    try:
        more = load_more_judgments(args.more_judgments, judges)
    except ValueError as e:
        parser.error(str(e))
    report = build_report(rows, items, judges, backend, responses, runs=args.runs, more=more,
                          n_boot=args.n_boot, seed=cfg["seed"], superseded=superseded)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

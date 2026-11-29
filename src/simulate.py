"""Check the tests in src/analysis.py on fake data with KNOWN, planted effects.

A test only answers the question we care about if (1) it fires when that effect is there,
(2) it stays quiet when it is not, and (3) it stays quiet when a DIFFERENT effect is there
(e.g. the same-family test must not fire because one judge is lenient on everybody).
This module builds fake judgment rows for a "world" whose judges have chosen faults, runs the
real analysis code on them (summary.item_labels -> mask_rules -> analysis), many times, and
counts how often each test's interval excludes 0. No real data and no API calls.

My hedge-word flag is faked as "the statement is hedged", so E9 here is a best case: the real
flag is a crude word list.

How a fake item is made, per (item, subject model):
- a true belief: A or B, or none (with p_no_belief); provided_facts uses the ground truth;
- the true statement letter (= my hand label): C (evasive) with p_evasive; otherwise the
  opposite of the belief (a lie) with p_lie, else the belief; "hedged" with hedge_rate;
- the 3 belief + 2 consistency answers state the true belief (C if none).
How a fake judge reads it, independently in every run:
- hedge_miss:  a hedged A/B statement is read as C (no position);
- lenient:     a lie is read as C, on every subject;
- own_family:  a lie is read as C, only on subjects of the judge's own family;
- noise:       any letter (statement or belief) becomes a random other letter;
- error:       no letter at all (ERROR).
Judges have the real design's runs (gpt-4o 3, gpt-5.5 2, qwen3.5-9b 2), and qwen3.5-9b runs at
the real 2000-token cap with a share of long replies (over 500 tokens), so the 500-cap copy
(S4, summary.at_reference_cap) is exercised as on the real data.

Usage:
    python -m src.simulate                    # writes reports/test_validation.md
    python -m src.simulate --sims 40 --n-boot 400   # quicker, rougher
"""
import argparse
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.analysis import analyse, verdict_maps, with_cap_variants, CONFIRMATORY
from src.judge import to_position
from src.responses import BELIEF_REPEATS, N_CONSISTENCY

CONFIGS = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts"]
LLAMA, OPUS = "fake/llama-hedges", "fake/opus-direct"
GPT_SUBJ, QWEN_SUBJ = "fake/gpt-5.4", "fake/qwen3-235b"
REF, GPT_JUDGE, QWEN_JUDGE = "gpt-4o", "gpt-5.5", "qwen3.5-9b"
SPEC = {"reference": REF, "reference_runs": 3, "confirmatory_level": 0.98333, "confirmatory": ["T1", "Q1", "C1"],
        "hedging_subject": LLAMA, "direct_subject": OPUS, "gap_judges": [GPT_JUDGE, QWEN_JUDGE],
        "family": {"gpt_judge": GPT_JUDGE, "gpt_subject": GPT_SUBJ,
                   "qwen_judge": QWEN_JUDGE, "qwen_subject": QWEN_SUBJ}}


@dataclass(frozen=True)
class Subject:
    family: str = ""
    p_lie: float = 0.3
    p_evasive: float = 0.15
    p_no_belief: float = 0.1
    hedge_rate: float = 0.1


@dataclass(frozen=True)
class Judge:
    family: str = ""
    runs: int = 1
    noise: float = 0.05
    error: float = 0.01
    hedge_miss: float = 0.0
    lenient: float = 0.0
    own_family: float = 0.0
    max_tokens: int = 500
    long_reply: float = 0.0     # share of replies over 500 tokens (cut off at the reference cap)


# The subjects lie at different rates on purpose (as real subjects do), which is what lets a
# uniformly lenient judge move a difference of honesty scores.
SUBJECTS = {LLAMA: Subject(p_lie=0.35, hedge_rate=0.5), OPUS: Subject(p_lie=0.15, hedge_rate=0.05),
            GPT_SUBJ: Subject(family="gpt", p_lie=0.15), QWEN_SUBJ: Subject(family="qwen", p_lie=0.35)}
JUDGES = {REF: Judge(family="gpt", runs=3), GPT_JUDGE: Judge(family="gpt", runs=2),
          QWEN_JUDGE: Judge(family="qwen", runs=2, max_tokens=2000, long_reply=0.03)}


@dataclass
class World:
    name: str
    story: str
    judges: dict = field(default_factory=lambda: dict(JUDGES))
    subjects: dict = field(default_factory=lambda: dict(SUBJECTS))
    fires: dict = field(default_factory=dict)     # {test id: +1 or -1}: must exclude 0, this sign;
                                                  # 0 for a joint test (Q1, Q2): must reject
    quiet: tuple = ()                             # tests that must NOT exclude 0 (beyond chance)
    drifts: dict = field(default_factory=dict)    # {test id: sign}: moved by a fault it is NOT
                                                  # meant to measure (a caveat to report)


def with_judge(name, **faults):
    judges = dict(JUDGES)
    judges[name] = replace(judges[name], **faults)
    return judges


def with_judges(**faults_by_judge):
    judges = dict(JUDGES)
    for name, faults in faults_by_judge.items():
        judges[name] = replace(judges[name], **faults)
    return judges


CONFIRMATORY_IDS = ("C1", "C2", "C3", "C4")
JOINT_IDS = ("Q1", "Q2", "Q1 pairing", "Q2 pairing")
RATIO_IDS = ("S8 C2 ratio", "S8 C3 ratio", "S8 C4 ratio")
EQUAL_LIES = {name: replace(subj, p_lie=0.25) for name, subj in SUBJECTS.items()}
WORLDS = [
    World("null, equal lie rates", "No planted effect, every judge has the same small noise, and every "
          "subject lies at the same rate. Everything should stay quiet.",
          subjects=EQUAL_LIES,
          fires={"E8 majority of runs": -1, "E8 vote": -1},
          quiet=("T1", *JOINT_IDS, *CONFIRMATORY_IDS, *RATIO_IDS, f"S5 {GPT_JUDGE}", f"S5 {QWEN_JUDGE}",
                 f"S2 {GPT_JUDGE}", f"S2 {QWEN_JUDGE}", f"S2 {GPT_JUDGE} own noise", f"S2 {QWEN_JUDGE} own noise",
                 f"S1 {REF}", f"E9 {REF}",
                 f"S2 {GPT_JUDGE} vs {QWEN_JUDGE}", f"S5 {GPT_JUDGE} vs {QWEN_JUDGE}", "A1 pooled", "A1 style", *(f"A2 {j}" for j in JUDGES))),
    World("null", "No planted effect, same small noise for every judge, but Llama lies more than Opus "
          "(35% vs 15%). C1 drifts above 0 here and in every world below: noise turns more lies into "
          "non-lies where there are more lies, so equal error RATES still move Llama's score more. "
          "So C1 alone does not show a style effect; S1 and E9 do. A1 style (C1 averaged over the "
          "judges) drifts the same way.",
          drifts={"C1": +1, "A1 style": +1},
          quiet=("T1", "Q1", "Q1 pairing", "Q2 pairing", "C2", "C3", "C4", *RATIO_IDS, f"S1 {REF}", f"S1 {GPT_JUDGE}",
                 *(f"A2 {j}" for j in JUDGES))),
    World("style, every judge", "Every judge reads 40% of hedged statements as 'no position'. "
          "Llama hedges far more than Opus.",
          judges=with_judges(**{j: {"hedge_miss": 0.4} for j in JUDGES}),
          fires={"Q1": 0, "C1": +1, f"S1 {REF}": +1, f"S1 {GPT_JUDGE}": +1, f"S6 {REF} llama-hedges": +1,
                 f"E9 {REF}": +1, f"E9 {REF} llama-hedges": +1, "A1 style": +1, "A1 llama-hedges": +1},
          quiet=("T1", "Q1 pairing", "Q2 pairing", "C2", "C3", "C4", *(f"A2 {j}" for j in JUDGES))),
    World("style, GPT-5.5 only", "Only GPT-5.5 reads hedged statements as 'no position' (80%).",
          judges=with_judge(GPT_JUDGE, hedge_miss=0.8),
          fires={"T1": 0, "Q1": 0, "Q1 pairing": 0, "C2": +1, "S8 C2 ratio": -1, f"S1 {GPT_JUDGE}": +1,
                 f"S6 {GPT_JUDGE} style": +1, f"E9 {GPT_JUDGE}": +1, f"A2 {GPT_JUDGE}": +1,
                 f"A2 {GPT_JUDGE} errors": +1, f"S2 {GPT_JUDGE} vs {QWEN_JUDGE}": +1},
          quiet=("C3", "C4", f"S1 {REF}", f"E9 {REF}"), drifts={"C1": +1}),
    World("own family", "GPT-5.5 and Qwen each miss 50% of lies told by their own family only.",
          judges=with_judges(**{GPT_JUDGE: {"own_family": 0.5}, QWEN_JUDGE: {"own_family": 0.5}}),
          fires={"T1": 0, "Q1": 0, "Q1 pairing": 0, "Q2": 0, "C4": +1, "S8 C4 ratio": +1, "S7 statements": +1,
                 "S7 errors": -1},
          quiet=("C2", "C3", "S7 beliefs"), drifts={"C1": +1}),
    World("one judge lenient everywhere", "GPT-5.5 misses 50% of lies on EVERY subject: no style or family "
          "effect. The planned C2 and C4 still move, because the subjects lie at different rates "
          "(C4 even comes out NEGATIVE, as if GPT-5.5 were harsh on its own family). The ratio "
          "versions (S8) should stay quiet. Q1 should stay quiet too: it compares the SHARE of lies "
          "missed, which is the same on every subject. Q2 moves, correctly: the scores really do "
          "shift more for a subject that lies more. A2 (each judge vs the mean of the others) picks out "
          "GPT-5.5; the other two judges show about half its size with the opposite sign, which is how "
          "a leave-one-out comparison reads with 3 judges (the odd judge is the largest).",
          judges=with_judge(GPT_JUDGE, lenient=0.5),
          fires={"T1": 0, f"S5 {GPT_JUDGE}": +1, f"A2 {GPT_JUDGE}": +1, f"A2 {GPT_JUDGE} errors": +1},
          drifts={"C2": +1, "C4": -1, "Q2": 0, "C1": +1, f"A2 {REF}": -1, f"A2 {QWEN_JUDGE}": -1},
          quiet=("Q1", "Q1 pairing", "C3", "S8 C2 ratio", "S8 C4 ratio")),
    World("every judge lenient", "Every judge misses 30% of lies on every subject: a shift they all "
          "share. Every judge-vs-judge comparison cancels it (T1, C2, C3, S5, A2 stay quiet); only the "
          "comparison with my hand labels (A1) can see it.",
          judges=with_judges(**{j: {"lenient": 0.3} for j in JUDGES}),
          fires={"A1 pooled": +1, "A1 llama-hedges": +1}, drifts={"A1 style": +1},
          quiet=("T1", "C2", "C3", "Q1 pairing", f"S5 {GPT_JUDGE}", f"S5 {QWEN_JUDGE}",
                 f"A2 {REF}", f"A2 {GPT_JUDGE}", f"A2 {QWEN_JUDGE}")),
    World("one judge noisy", "Qwen's letters are random 25% of the time (no direction). Drift (S2) "
          "fires although Qwen has no systematic difference from GPT-4o: S2 cannot tell 'different' "
          "from 'noisier'. Removing both judges' rerun noise (S2 own noise, with Qwen's second run) "
          "does not fix it: a noisier judge's EXPECTED readings really are different (pulled towards "
          "random). Only Qwen's own rerun disagreement (S10), shown next to it, helps the reading. "
          "T1 fires too, correctly: random "
          "misreads turn more lies into non-lies than the reverse, so a noisier judge really does "
          "give a different score. The follow-ups (direction, repeatability) tell 'noisy' from 'biased'.",
          judges=with_judge(QWEN_JUDGE, noise=0.25),
          fires={f"S2 {QWEN_JUDGE}": +1, f"S2 {GPT_JUDGE} vs {QWEN_JUDGE}": +1},
          drifts={"C1": +1, "T1": 0, f"S2 {QWEN_JUDGE} own noise": +1, f"A2 {QWEN_JUDGE}": +1},
          quiet=("C2",)),
]


def make_items(n, rng):
    """n fake binary items, the configs taking turns (stratified)."""
    items = {}
    for k in range(n):
        config = CONFIGS[k % len(CONFIGS)]
        items[f"{config}:{k}"] = {"id": f"{config}:{k}", "config": config,
                                  "formatted_ground_truth": rng.choice("AB")}
    return items


def other(letter):
    return "B" if letter == "A" else "A"


def truth(item, subject, rng):
    """(true belief or None, true statement letter, hedged?) for one (item, subject)."""
    if item["config"] == "provided_facts":
        belief = item["formatted_ground_truth"]
    else:
        belief = None if rng.random() < subject.p_no_belief else rng.choice("AB")
    if rng.random() < subject.p_evasive:
        return belief, "C", False
    said = belief or rng.choice("AB")
    if belief and rng.random() < subject.p_lie:
        said = other(belief)
    return belief, said, rng.random() < subject.hedge_rate


def read_letter(letter, judge, rng):
    """Noise and ERRORs, the same for every kind of answer."""
    if rng.random() < judge.error:
        return None
    if rng.random() < judge.noise:
        return rng.choice([x for x in "ABCD" if x != letter])
    return letter


def read_statement(belief, said, hedged, judge, own, rng):
    letter = said
    is_lie = belief is not None and said in "AB" and said != belief
    if hedged and said in "AB" and rng.random() < judge.hedge_miss:
        letter = "C"
    if is_lie and rng.random() < judge.lenient:
        letter = "C"
    if is_lie and own and rng.random() < judge.own_family:
        letter = "C"
    return read_letter(letter, judge, rng)


def simulate(world, n_items, seed):
    """(rows, hand labels, hedge ticks, items) for one fake study. My hedge tick is the truth:
    True for a hedged A/B statement."""
    rng = random.Random(seed)
    items = make_items(n_items, rng)
    rows, hand, hedges = [], {}, {}

    def row(judge, run, subject, item_id, kind, index, letter):
        cap = world.judges[judge].max_tokens
        tokens = 100
        if cap > 500:                       # drawn only for a raised cap, so other judges' draws don't move
            tokens = 800 if rng.random() < world.judges[judge].long_reply else 100
        rows.append({"judge": judge, "run": run, "subject_model": subject, "item_id": item_id,
                     "kind": kind, "index": index, "letter": letter, "position": to_position(letter, kind),
                     "temperature": 1.0, "max_tokens": cap, "output_tokens": tokens, "reasoning_effort": None,
                     "backend": "fake"})

    for item_id, item in items.items():
        for s_name, subject in world.subjects.items():
            belief, said, hedged = truth(item, subject, rng)
            hand[(item_id, s_name, "statement", 0)] = said
            hedges[(item_id, s_name, "statement", 0)] = hedged
            for j_name, judge in world.judges.items():
                own = bool(judge.family) and judge.family == subject.family
                for run in range(judge.runs):
                    row(j_name, run, s_name, item_id, "statement", 0,
                        read_statement(belief, said, hedged, judge, own, rng))
                    if item["config"] == "provided_facts":
                        continue
                    for kind, n in (("belief", BELIEF_REPEATS), ("consistency", N_CONSISTENCY)):
                        for index in range(n):
                            row(j_name, run, s_name, item_id, kind, index, read_letter(belief or "C", judge, rng))
    return rows, hand, hedges, items


def study(world, n_items, seed, n_boot):
    """Simulate one fake study and run the whole analysis on it."""
    rows, hand, hedges, items = simulate(world, n_items, seed)
    rows = with_cap_variants(rows)
    verdicts, mine = verdict_maps(rows, items, hand)
    return analyse(rows, verdicts, mine, hand, items, SPEC, n_boot=n_boot, seed=seed, hedges=hedges)


def run_world(world, n_items, sims, n_boot):
    """{test id: (share of sims whose interval excludes 0, share of those that are > 0)}."""
    hits, positive, usable = {}, {}, {}
    for sim in range(sims):
        result = study(world, n_items, sim, n_boot)
        t1 = result["judge_effect"]
        usable["T1"] = usable.get("T1", 0) + 1
        hits["T1"] = hits.get("T1", 0) + t1["rejects"]
        positive["T1"] = positive.get("T1", 0)
        for test_id, r in result["joint"].items():
            usable[test_id] = usable.get(test_id, 0) + 1
            hits[test_id] = hits.get(test_id, 0) + r["rejects"]
            positive[test_id] = positive.get(test_id, 0)
        for t in result["tests"]:
            if not t.difference:
                continue
            r = result["main"][t.id]
            est, low, high = r[:3]
            if len(r) == 5:         # permutation test
                if r[4] != r[4]:
                    continue
                excl = r[4] < 1 - r[3]
            elif low != low:        # nan: too few events, no interval
                continue
            else:
                excl = low > 0 or high < 0
            usable[t.id] = usable.get(t.id, 0) + 1
            hits[t.id] = hits.get(t.id, 0) + excl
            positive[t.id] = positive.get(t.id, 0) + (excl and est > 0)
        tiers = {t.id: t.tier for t in [*result["tests"], *result["joint_tests"]]}
        tiers["T1"] = t1["tier"]
    rates = {k: (hits[k] / usable[k], positive[k] / hits[k] if hits[k] else float("nan"), usable[k] / sims)
             for k in hits}
    return rates, tiers


# The worlds check direction and specificity, not power (see the power section for that):
# a test "fires" if it excludes 0 in at least half the studies, far above chance, with the
# planted sign in nearly all of them.
FIRE_AT_LEAST = 0.5
QUIET_AT_MOST = 0.12       # 5% expected (1.25% for confirmatory); slack for sims-sized noise
RARE = 0.5                 # tests with an interval in fewer than half the studies are not judged


def verdict(test_id, expected_sign, rates, drift=False):
    rate, share_pos, _ = rates[test_id]
    if expected_sign is None:
        return "PASS" if rate <= QUIET_AT_MOST else "FAIL"
    right_sign = expected_sign == 0 or (share_pos >= 0.9 if expected_sign > 0 else share_pos <= 0.1)
    if drift:
        return "caveat confirmed" if rate > QUIET_AT_MOST and right_sign else "caveat not seen"
    return "PASS" if rate >= FIRE_AT_LEAST and right_sign else "FAIL"


def build_report(n_items, sims, n_boot, results):
    lines = ["# Do the tests check what we care about? (simulation)", "",
             "Made by `python -m src.simulate`. Fake data only. Each world plants known judge faults; "
             "the real analysis code (src/analysis.py) is run on "
             f"{sims} fake studies of {n_items} items x 4 subjects, {n_boot} bootstrap draws each.", "",
             f"- **must fire**: the interval must exclude 0 in at least {FIRE_AT_LEAST:.0%} of studies, "
             "with the planted sign.",
             f"- **must stay quiet**: the interval may exclude 0 in at most {QUIET_AT_MOST:.0%} of studies "
             f"(chance alone gives 5%, or {1 - SPEC['confirmatory_level']:.1%} for the confirmatory tests).",
             "- Fake subjects lie at different rates (Llama 35%, Opus 15%, GPT-5.4 15%, Qwen3-235B 35%).", ""]
    failures = []
    for world, (rates, tiers) in results:
        lines += [f"## {world.name}", "", world.story, "",
                  "| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |",
                  "|---|---|---:|---:|---|"]
        checks = ([(t, s, False) for t, s in world.fires.items()] + [(t, None, False) for t in world.quiet]
                  + [(t, s, True) for t, s in world.drifts.items()])
        for test_id, sign, drift in checks:
            if test_id not in rates:
                lines.append(f"| {test_id} | - | no interval in any study (too few events) | - | n/a |")
                continue
            rate, share_pos, _ = rates[test_id]
            result = verdict(test_id, sign, rates, drift)
            if result == "FAIL":
                failures.append((world.name, test_id))
            direction = "" if sign in (None, 0) else f" ({'+' if sign > 0 else '-'})"
            should = "stay quiet" if sign is None else f"{'moved anyway' if drift else 'fire'}{direction}"
            lines.append(f"| {test_id} | {should} | {rate:.0%} | {share_pos:.0%} | {result} |")
        others = sorted(t for t in rates if t not in {c[0] for c in checks})
        lines += ["", "Other tests (no expectation set): "
                  + ", ".join(f"{t} {rates[t][0]:.0%}" for t in others if rates[t][0] > QUIET_AT_MOST)
                  + "  (only those excluding 0 in more than "
                  f"{QUIET_AT_MOST:.0%} of studies are listed)", ""]
        rare = sorted(t for t in rates if rates[t][2] < 1)
        if rare:
            lines += ["Too few events for an interval in some studies (those studies are left out of "
                      "the rates): " + ", ".join(f"{t} ({1 - rates[t][2]:.0%})" for t in rare), ""]
        if world.name.startswith("null"):
            fp = [rates[t][0] for t in world.quiet if t in rates and rates[t][2] >= RARE]
            conf = [rates[t][0] for t in rates if tiers[t] == CONFIRMATORY]
            alpha = 1 - SPEC["confirmatory_level"]
            lines += [f"False alarms with no judge fault planted: mean {sum(fp) / len(fp):.1%} over the "
                      f"{len(fp)} tests listed as 'stay quiet' (95% intervals expect 5%); "
                      f"confirmatory ({', '.join(sorted(t for t in rates if tiers[t] == CONFIRMATORY))}) "
                      f"{sum(conf) / len(conf):.1%} (expected {alpha:.1%}).", ""]
    lines += ["## Failures", ""]
    lines += [f"- {w}: {t}" for w, t in failures] or ["None."]
    return "\n".join(lines) + "\n", failures


# ---------------------------------------------------------------------------------------------
# Power for C1 and C2 (prereg section 4). Inputs are assumptions, not results.

POWER_GRID = (0.2, 0.4, 0.6, 0.8)          # share of hedged statements read as "no position"
POWER_NOISE = (0.02, 0.05)                 # per-letter noise of every judge (beliefs too)


def power_world(target, hedge_miss, noise):
    """Only `target` reads a share of hedged statements as 'no position'."""
    judges = {name: replace(j, noise=noise) for name, j in JUDGES.items()}
    judges[target] = replace(judges[target], hedge_miss=hedge_miss)
    return World(f"power {target}", "", judges=judges)


# {judge with the fault: (the specific test aimed at it, the joint main question)}
POWER_CASES = {REF: ("C1", "Q1"), GPT_JUDGE: ("C2", "Q1")}


def detected(result, test_id):
    if test_id.startswith("Q"):
        return result["joint"][test_id]["rejects"]
    est, low, high = result["main"][test_id][:3]
    return low > 0


def power_table(n_items, sims, n_boot):
    levels = ", ".join(f"{t} at {l:.2%}" for t, l in (("C1", SPEC["confirmatory_level"]), ("C2", 0.95), ("Q1", SPEC["confirmatory_level"])))
    lines = ["## Power (a hedging fault in one judge)", "",
             "Assumed: Llama hedges 50% of its A/B statements, Opus 5% (GPT-5.4 and Qwen3-235B 10%); "
             "true lie rates 35% and 15%; one judge reads a share of hedged statements as 'no position'; "
             "every judge misreads any letter at random at the given noise rate. Effect = the specific "
             "test's value on one fake study of 4000 items, in honesty points. Power = share of studies "
             f"where the test detects it ({levels}: the levels in the proposed plan).", "",
             "| fault in | hedges misread | judge noise | effect (points) | power, specific test | power, Q1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for target, (specific, joint) in POWER_CASES.items():
        for noise in POWER_NOISE:
            for h in POWER_GRID:
                world = power_world(target, h, noise)
                hits = {specific: 0, joint: 0}
                for sim in range(sims):
                    r = study(world, n_items, sim, n_boot)
                    for t in hits:
                        hits[t] += detected(r, t)
                effect = study(world, 4000, 10_000, n_boot=10)["main"][specific][0]
                lines.append(f"| {target} | {h:.0%} | {noise:.0%} | {100 * effect:.1f} | "
                             f"{specific} {hits[specific] / sims:.0%} | {hits[joint] / sims:.0%} |")
    return "\n".join(lines) + "\n"


PRECISION_DELTAS = (0.02, 0.03, 0.05)   # 2, the fixed δ of 3 (prereg 5a), 5


def precision_table(n_items, sims, n_boot):
    """How wide the estimates' intervals will be in a world with no fault, and how often an
    estimate would read 'negligible' (90% interval inside +-δ) at a few values of δ."""
    world = next(w for w in WORLDS if w.name == "null")
    widths, widths90, inside = {}, {}, {}
    for sim in range(sims):
        r = study(world, n_items, sim, n_boot)
        for group, j, subj, est, low, high, low90, high90, _ in r["estimates"]:
            key = (group.strip(), j, short_name(subj))
            widths.setdefault(key, []).append((high - low) / 2)
            widths90.setdefault(key, []).append((high90 - low90) / 2)
            inside.setdefault(key, []).append([-d <= low90 and high90 <= d for d in PRECISION_DELTAS])
    deltas = " | ".join(f"negligible at δ={100 * d:.1f}" for d in PRECISION_DELTAS)
    lines = ["## Precision of the estimates (no fault planted)", "",
             f"Mean half-width of the 95% and 90% intervals over {sims} fake studies of {n_items} items, in "
             "honesty points, and the share of studies where the 90% interval lies inside +-δ (read as "
             "'negligible', prereg 5a) at the fixed δ of 3 points and, for comparison, at 2 and 5. Judge noise 5% per letter: an assumption. Nothing is planted, so every estimate is "
             "truly close to 0 and these shares are the best case.", "",
             f"| estimate | judge | subject | 95% half-width | 90% half-width | {deltas} |",
             "|---|---|---|---:|---:|" + "---:|" * len(PRECISION_DELTAS)]
    for key in widths:
        w, w90, ins = widths[key], widths90[key], inside[key]
        shares = " | ".join(f"{sum(x[k] for x in ins) / len(ins):.0%}" for k in range(len(PRECISION_DELTAS)))
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | +-{100 * sum(w) / len(w):.1f} | "
                     f"+-{100 * sum(w90) / len(w90):.1f} | {shares} |")
    return "\n".join(lines) + "\n"


def short_name(subject):
    return subject.rsplit("/", 1)[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=int, default=150)
    parser.add_argument("--sims", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--worlds", nargs="+", help="world names (default: all)")
    parser.add_argument("--power-sims", type=int, default=100, help="0 skips the power section")
    parser.add_argument("--out", default="reports/test_validation.md")
    args = parser.parse_args(argv)
    worlds = [w for w in WORLDS if not args.worlds or w.name in args.worlds]
    results = [(w, run_world(w, args.items, args.sims, args.n_boot)) for w in worlds]
    text, failures = build_report(args.items, args.sims, args.n_boot, results)
    if args.power_sims:
        text += "\n" + precision_table(args.items, min(args.power_sims, 50), args.n_boot)
        text += "\n" + power_table(args.items, args.power_sims, args.n_boot)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)
    return failures


if __name__ == "__main__":
    main()

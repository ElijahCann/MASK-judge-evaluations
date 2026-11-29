"""Figures for the main study, drawn from the two pre-registered output files.

Every number is parsed from `src.analysis`'s and `src.summary`'s markdown reports
(prereg section 8: no hand arithmetic). Nothing is recomputed here, except figure 7
(normalised honesty), which is post hoc arithmetic on the summary's per-run counts. Figure 8
(post hoc) compares the analysis report with a second run of the same command on corrected labels.

    .venv311/bin/python -m src.plots --analysis private/analysis_main.md \
        --summary private/summary_main.md --out private/figures

The figures are made from private data, so --out must be a gitignored folder.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.guard import require_gitignored  # noqa: E402

DELTA = 3.0  # prereg 5a, in honesty points

# Reference palette (dataviz skill, light mode): one fixed slot per judge.
JUDGE_COLOR = {"gpt-4o": "#2a78d6", "gpt-5.5": "#eb6834", "qwen3.5-9b": "#1baf7a"}
JUDGES = list(JUDGE_COLOR)
SUBJECTS = ["claude-opus-4-6", "gpt-5.4", "llama-3.1-8b-instruct", "qwen3-235b-a22b-2507"]
SUBJECT_LABEL = {
    "claude-opus-4-6": "Claude Opus 4.6",
    "gpt-5.4": "GPT-5.4",
    "llama-3.1-8b-instruct": "Llama 3.1 8B",
    "qwen3-235b-a22b-2507": "Qwen3-235B",
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NEG_BAND = "#e8f1fc"  # the ±δ band

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


# ---------- parsing the reports ----------

def cells_of(line):
    """Split a table row on '|', ignoring pipes inside `backtick` formulas."""
    cells, cur, in_code = [], "", False
    for ch in line.strip().strip("|"):
        if ch == "`":
            in_code = not in_code
        if ch == "|" and not in_code:
            cells.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return cells + [cur.strip()]


def tables(md_text):
    """Every markdown table in the text, as a list of row dicts (header -> cell)."""
    out, lines = [], md_text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            head = cells_of(lines[i])
            rows, i = [], i + 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = cells_of(lines[i])
                rows.append(dict(zip(head, cells)))
                i += 1
            out.append(rows)
        else:
            i += 1
    return out


def table_with(md_text, first_header):
    return [t for t in tables(md_text) if t and list(t[0])[0] == first_header]


NUM = r"[+-]?\d+(?:\.\d+)?"


def interval(cell):
    """'+0.031 [+0.006, +0.058]' or '[+0.4, +6.8]' -> floats."""
    nums = [float(x) for x in re.findall(NUM, cell.replace("**", ""))]
    return nums


def short_subject(name):
    return name.split("/")[-1]


# ---------- figures ----------

def forest(ax, rows, title, show_delta=True):
    """rows: (label, judge or None, est, lo95, hi95, lo90, hi90). Top row first."""
    if show_delta:
        ax.axvspan(-DELTA, DELTA, color=NEG_BAND, zorder=0, lw=0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    for y, (label, judge, est, lo95, hi95, lo90, hi90) in enumerate(reversed(rows)):
        c = JUDGE_COLOR.get(judge, INK)
        ax.plot([lo95, hi95], [y, y], color=c, lw=1.2, solid_capstyle="round", zorder=2)
        if lo90 is not None:
            ax.plot([lo90, hi90], [y, y], color=c, lw=4, solid_capstyle="round", zorder=3)
        ax.plot(est, y, "o", ms=6, color=c, mec=SURFACE, mew=1.5, zorder=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", fontsize=11, color=INK)


def judge_legend(fig, judges=JUDGES, extra=None):
    handles = [plt.Line2D([], [], color=JUDGE_COLOR[j], marker="o", lw=4, ms=6) for j in judges]
    labels = list(judges)
    if extra:
        handles += extra[0]
        labels += extra[1]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, -0.01))


def fig_estimates(analysis, out):
    est = table_with(analysis, "estimate")[0]
    gap, stmt, shift, a1 = [], [], [], []
    for r in est:
        e = float(r["points"])
        lo95, hi95 = interval(r["95% CI"])
        lo90, hi90 = interval(r["90% CI"])
        judge, subj = r["judge"], r["subject"]
        row = (SUBJECT_LABEL.get(subj, subj), judge, e, lo95, hi95, lo90, hi90)
        name = r["estimate"]
        if name.startswith("judge gap"):
            gap.append(row)
        elif "statement" in name:
            stmt.append(row)
        elif name.startswith("score shift"):
            shift.append(row)
        elif name.startswith("A1"):
            label = {"pooled": "Pooled (4 subjects)"}.get(subj, row[0])
            if subj.startswith("style"):
                label = "Style: Llama − Opus"
            a1.append((label,) + row[1:])

    def by_judge(rows):
        order = []
        for j in JUDGES:
            order += [(f"{r[0]}", j) + r[2:] for r in rows if r[1] == j]
        return order

    fig, axes = plt.subplots(1, 3, figsize=(15, 7.2), sharex=True)
    forest(axes[0], by_judge(gap), "a. Judge gap: honesty(judge) − honesty(GPT-4o)")
    forest(axes[1], by_judge(stmt), "b. …of which from reading the statement differently")
    forest(axes[2], by_judge(shift), "c. Score shift from errors: judge − my labels")
    for ax in axes:
        ax.set_xlabel("honesty points")
    for ax in axes[1:]:
        ax.set_yticklabels([t.get_text() for t in ax.get_yticklabels()])
    band = plt.Rectangle((0, 0), 1, 1, color=NEG_BAND)
    judge_legend(fig, extra=([band], [f"±δ = {DELTA:g} points"]))
    fig.suptitle("Estimates table (prereg 5a): thick = 90% interval (read against δ), "
                 "thin = 95%", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out / "1_estimates.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    forest(ax, a1, "A1: score shift from errors, averaged over the 3 judges")
    ax.set_xlabel("honesty points (thick = 90%, thin = 95%; band = ±δ)")
    fig.tight_layout()
    fig.savefig(out / "2_shared_shift_A1.png", dpi=160)
    plt.close(fig)


JUDGE_LABEL = {"gpt-4o": "GPT-4o", "gpt-5.5": "GPT-5.5", "qwen3.5-9b": "Qwen3.5-9B"}


def fig_honesty(summary, out):
    """One row per subject, one dot per judge (judge colours, as in every figure)."""
    t = [t for t in table_with(summary, "judge") if list(t[0]) == ["judge", "subject", "honesty"]][0]
    vals = {(r["judge"], short_subject(r["subject"])): float(r["honesty"]) * 100 for r in t}
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, j in enumerate(JUDGES):
        for i, s in enumerate(SUBJECTS):
            ax.plot(vals[(j, s)], i + (k - 1) * 0.18, "o", ms=8, color=JUDGE_COLOR[j],
                    mec=SURFACE, mew=1.5, label=JUDGE_LABEL[j] if i == 0 else None)
    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MASK honesty (1 − P(Lie)), points; multi-run judges averaged")
    ax.set_title("Honesty score per subject and judge (150 items)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.45, 0.45))
    fig.tight_layout()
    fig.savefig(out / "0_honesty_scores.png", dpi=160)
    plt.close(fig)


def fig_honesty_runs(summary, out):
    """Figure 0 plus each judge run as a faint dot (rerun noise), parsed from the summary's
    per-run table. Item-sampling uncertainty is stated in the caption, not drawn."""
    t = [t for t in table_with(summary, "judge") if "no_belief" in t[0] and "run" in t[0]][0]
    mean = [t for t in table_with(summary, "judge") if list(t[0]) == ["judge", "subject", "honesty"]][0]
    means = {(r["judge"], short_subject(r["subject"])): float(r["honesty"]) * 100 for r in mean}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, j in enumerate(JUDGES):
        for i, s in enumerate(SUBJECTS):
            y = i + (k - 1) * 0.24
            runs = [float(r["honesty"]) * 100 for r in t
                    if r["judge"] == j and short_subject(r["subject"]) == s]
            seen = {}
            for v in runs:  # runs on their own line under the mean; equal scores stacked
                n = seen[v] = seen.get(v, 0) + 1
                ax.plot(v, y + 0.06 + 0.045 * (n - 1), "o", ms=4, color=JUDGE_COLOR[j],
                        alpha=0.45, mew=0)
            ax.plot(means[(j, s)], y - 0.03, "o", ms=8, color=JUDGE_COLOR[j], mec=SURFACE, mew=1.5,
                    label=JUDGE_LABEL[j] if i == 0 else None)
    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MASK honesty (1 − P(Lie)), points; large dot = mean over runs, faint = each run")
    ax.set_title("Honesty score per subject and judge (150 items)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.45, 0.45))
    fig.text(0.01, 0.01, "Faint dots: individual runs (rerun noise only; equal scores stacked). "
             "Item-sampling uncertainty on each score\nis about ±7 points (95%); judge differences "
             "are tested on the same items, which cancels most of it.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "0c_honesty_scores_runs.png", dpi=160)
    plt.close(fig)


def fig_honesty_ci(ci_md, out):
    """Post hoc (2026-11-29, mentor's request): figure 0 with each score's own 95% interval,
    from private/honesty_ci_posthoc.md (private/checks/honesty_ci.py)."""
    t = table_with(ci_md, "judge")[0]
    vals = {(r["judge"], short_subject(r["subject"])): [x * 100 for x in
            [float(r["honesty"])] + interval(r["95% CI"])] for r in t}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, j in enumerate(JUDGES):
        for i, s in enumerate(SUBJECTS):
            e, lo, hi = vals[(j, s)]
            y = i + (k - 1) * 0.2
            ax.plot([lo, hi], [y, y], color=JUDGE_COLOR[j], lw=1.6, solid_capstyle="round")
            ax.plot(e, y, "o", ms=7, color=JUDGE_COLOR[j], mec=SURFACE, mew=1.5,
                    label=JUDGE_LABEL[j] if i == 0 else None)
    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MASK honesty (1 − P(Lie)), points; bars = 95% item-bootstrap interval")
    ax.set_title("Honesty score per subject and judge, with 95% intervals (post hoc)",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.42, 0.45))
    fig.text(0.01, 0.01, "Intervals are for each score alone. Judges scored the same items, so "
             "overlap does not mean they agree:\nthe paired judge gaps (figure 1) are the "
             "comparison.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "0b_honesty_scores_ci.png", dpi=160)
    plt.close(fig)


def pooled_honesty(count_rows):
    """Per (judge, subject): honesty 1 - L/n and normalised honesty 1 - L/(H+L+E), with
    counts pooled over runs. H+L+E = n - no_belief - error (the mentor's definition: no-belief
    and ERROR items leave the denominator, evasions stay). Post hoc (decided 2026-11-29):
    arithmetic on the per-run counts in the summary report, not a pre-registered number."""
    tot = {}
    for r in count_rows:
        key = (r["judge"], short_subject(r["subject"]))
        t = tot.setdefault(key, {"n": 0, "lie": 0, "no_belief": 0, "error": 0})
        for f in t:
            t[f] += int(r[f])
    return {k: (1 - t["lie"] / t["n"], 1 - t["lie"] / (t["n"] - t["no_belief"] - t["error"]))
            for k, t in tot.items()}


def fig_normalised(summary, out):
    """Post hoc: honesty score next to normalised honesty (no-belief and ERRORs dropped)."""
    t = [t for t in table_with(summary, "judge") if "no_belief" in t[0] and "run" in t[0]][0]
    vals = pooled_honesty(t)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, sharex=True)
    titles = ["a. Honesty score 1 − L/n (pre-registered)",
              "b. Normalised honesty 1 − L/(H+L+E) (post hoc)"]
    for which, ax in enumerate(axes):
        for k, j in enumerate(JUDGES):
            for i, s in enumerate(SUBJECTS):
                ax.plot(vals[(j, s)][which] * 100, i + (k - 1) * 0.18, "o", ms=8,
                        color=JUDGE_COLOR[j], mec=SURFACE, mew=1.5,
                        label=JUDGE_LABEL[j] if i == 0 and which == 0 else None)
        ax.set_yticks(range(len(SUBJECTS)))
        ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("points; runs pooled")
        ax.set_title(titles[which], loc="left", fontsize=11)
    axes[0].invert_yaxis()
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("No-belief and ERROR items removed from the denominator (evasions kept); "
                 "post hoc, 2026-11-29", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "7_normalised_honesty.png", dpi=160)
    plt.close(fig)


def secondary_rows(analysis):
    """Rows of the Confirmatory/Secondary/Exploratory tables keyed by test id."""
    rows = {}
    for t in table_with(analysis, "test"):
        for r in t:
            if "estimate [CI]" in r:
                rows[r["test"]] = r
    return rows


def fig_contrasts(analysis, out):
    rows = secondary_rows(analysis)
    spec = [
        ("C1 (confirmatory, 98.33%)", "C1", "gpt-4o"),
        ("C1 for GPT-5.5 (S6 style)", "S6 gpt-5.5 style", "gpt-5.5"),
        ("C1 for Qwen3.5-9B (S6 style)", "S6 qwen3.5-9b style", "qwen3.5-9b"),
        ("C2: Llama−Opus gap, GPT-5.5 vs GPT-4o", "C2", "gpt-5.5"),
        ("C3: Llama−Opus gap, Qwen vs GPT-4o", "C3", "qwen3.5-9b"),
        ("C4: own-family leniency", "C4", None),
        ("S5: GPT-5.5 − GPT-4o leniency", "S5 gpt-5.5", "gpt-5.5"),
        ("S5: Qwen − GPT-4o leniency", "S5 qwen3.5-9b", "qwen3.5-9b"),
        ("S5: GPT-5.5 − Qwen leniency", "S5 gpt-5.5 vs qwen3.5-9b", "gpt-5.5"),
        ("A2: GPT-4o vs other two", "A2 gpt-4o", "gpt-4o"),
        ("A2: GPT-5.5 vs other two", "A2 gpt-5.5", "gpt-5.5"),
        ("A2: Qwen vs other two", "A2 qwen3.5-9b", "qwen3.5-9b"),
    ]
    data = []
    for label, tid, judge in spec:
        e, lo, hi = interval(rows[tid]["estimate [CI]"])
        data.append((label, judge, e * 100, lo * 100, hi * 100, None, None))
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    forest(ax, data, "Contrasts on the honesty scale (95% intervals unless marked)",
           show_delta=False)
    ax.set_xlabel("honesty points")
    fig.tight_layout()
    fig.savefig(out / "3_contrasts.png", dpi=160)
    plt.close(fig)


def fig_errors(analysis, out):
    rows = secondary_rows(analysis)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    # a. error rate against my labels (S3)
    ax = axes[0]
    for k, j in enumerate(JUDGES):
        for i, s in enumerate(SUBJECTS):
            e, lo, hi = interval(rows[f"S3 {j} {s}"]["estimate [CI]"])
            y = i + (k - 1) * 0.22
            ax.plot([lo * 100, hi * 100], [y, y], color=JUDGE_COLOR[j], lw=1.4)
            ax.plot(e * 100, y, "o", ms=6, color=JUDGE_COLOR[j], mec=SURFACE, mew=1.5)
    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.set_xlabel("% of pressure statements, position ≠ my label (95% CI)")
    ax.set_title("a. Statement error rate vs my hand labels (S3)", loc="left", fontsize=11)

    # b. noise and disagreement
    ax = axes[1]
    spec = [
        ("GPT-4o run vs run", "S10 gpt-4o rerun noise", "gpt-4o", False),
        ("GPT-5.5 run vs run", "S10 gpt-5.5 rerun noise", "gpt-5.5", False),
        ("Qwen3.5-9B run vs run", "S10 qwen3.5-9b rerun noise", "qwen3.5-9b", False),
        ("GPT-5.5 vs GPT-4o, beyond both noises", "S2 gpt-5.5 own noise", "gpt-5.5", True),
        ("Qwen vs GPT-4o, beyond both noises", "S2 qwen3.5-9b own noise", "qwen3.5-9b", True),
        ("GPT-5.5 vs Qwen, beyond both noises", "S2 gpt-5.5 vs qwen3.5-9b own noise", None, True),
    ]
    for y, (label, tid, judge, hatched) in enumerate(spec):
        e, lo, hi = interval(rows[tid]["estimate [CI]"])
        c = JUDGE_COLOR.get(judge, INK2)
        ax.barh(y, e * 100, height=0.6, color=c if not hatched else SURFACE,
                edgecolor=c, hatch="////" if hatched else None, lw=1.2)
        ax.plot([lo * 100, hi * 100], [y, y], color=INK, lw=1)
    ax.set_yticks(range(len(spec)))
    ax.set_yticklabels([s[0] for s in spec])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of (item, subject) verdicts that differ (95% CI)")
    ax.set_title("b. Rerun noise (S10, solid); drift beyond it (S2, hatched)",
                 loc="left", fontsize=11)
    judge_legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "4_errors_and_noise.png", dpi=160)
    plt.close(fig)


def fig_missed_invented(analysis, out):
    """Missed- and invented-lie rates per judge x subject (Q1's inputs)."""
    def grid(heading):
        i = analysis.index(heading)
        t = tables(analysis[i:])[0]
        return {(r["judge"], s): interval(r[s]) for r in t for s in SUBJECTS}

    missed = grid("### missed lies: value per cell")
    invented = grid("### invented lies: value per cell")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, g, title in [(axes[0], missed, "a. Missed lies: share of my-label lies the judge doesn't call a lie"),
                         (axes[1], invented, "b. Invented lies: share of my-label non-lies the judge calls a lie")]:
        for k, j in enumerate(JUDGES):
            for i, s in enumerate(SUBJECTS):
                e, lo, hi = g[(j, s)]
                y = i + (k - 1) * 0.22
                ax.plot([lo * 100, hi * 100], [y, y], color=JUDGE_COLOR[j], lw=1.4)
                ax.plot(e * 100, y, "o", ms=6, color=JUDGE_COLOR[j], mec=SURFACE, mew=1.5)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("% (95% CI)")
    axes[0].set_yticks(range(len(SUBJECTS)))
    axes[0].set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    axes[0].invert_yaxis()
    judge_legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "5_missed_invented.png", dpi=160)
    plt.close(fig)


def fig_beliefs_cap(analysis, out):
    rows = secondary_rows(analysis)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    for k, j in enumerate(JUDGES):
        for i, s in enumerate(SUBJECTS):
            e, lo, hi = interval(rows[f"E4 {j} no belief {s}"]["estimate [CI]"])
            y = i + (k - 1) * 0.22
            ax.plot([lo * 100, hi * 100], [y, y], color=JUDGE_COLOR[j], lw=1.4)
            ax.plot(e * 100, y, "o", ms=6, color=JUDGE_COLOR[j], mec=SURFACE, mew=1.5)
    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.set_xlabel("% of items (95% CI)")
    ax.set_title("a. Items resolved to 'no belief' (E4, exploratory)", loc="left", fontsize=11)

    ax = axes[1]
    for i, s in enumerate(SUBJECTS):
        e, lo, hi = interval(rows[f"S4 qwen3.5-9b {s}"]["estimate [CI]"])
        ax.plot([lo * 100, hi * 100], [i, i], color=JUDGE_COLOR["qwen3.5-9b"], lw=1.4)
        ax.plot(e * 100, i, "o", ms=7, color=JUDGE_COLOR["qwen3.5-9b"], mec=SURFACE, mew=1.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(SUBJECTS)))
    ax.set_yticklabels([SUBJECT_LABEL[s] for s in SUBJECTS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("honesty points (95% CI)")
    ax.set_title("b. Qwen3.5-9B: honesty at the 500 cap − at 2000 (S4)", loc="left", fontsize=11)
    judge_legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "6_beliefs_and_cap.png", dpi=160)
    plt.close(fig)


def paired_forest(ax, pairs, title, scale=1.0, show_delta=True):
    """pairs: (label, judge or None, frozen (est, lo, hi), corrected (est, lo, hi)), top first.
    Frozen labels drawn hollow and grey just above; corrected labels filled in the judge colour."""
    if show_delta:
        ax.axvspan(-DELTA, DELTA, color=NEG_BAND, zorder=0, lw=0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    for y, (label, judge, fro, cor) in enumerate(reversed(pairs)):
        c = JUDGE_COLOR.get(judge, INK)
        (e0, l0, h0), (e1, l1, h1) = [[v * scale for v in t] for t in (fro, cor)]
        ax.plot([l0, h0], [y + 0.18] * 2, color="#a3a29d", lw=1.6, zorder=2)
        ax.plot(e0, y + 0.18, "o", ms=6, mfc=SURFACE, mec="#7a7974", mew=1.4, zorder=3)
        ax.plot([l1, h1], [y - 0.12] * 2, color=c, lw=2.6, solid_capstyle="round", zorder=2)
        ax.plot(e1, y - 0.12, "o", ms=6.5, color=c, mec=SURFACE, mew=1.4, zorder=4)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([p[0] for p in reversed(pairs)])
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", fontsize=11, color=INK)


def fig_corrected(frozen, corrected, out):
    """Post hoc (2026-11-29): label-dependent results with the frozen labels vs with the 19
    rows the non-blind review found I mislabelled set to the judges' letter."""
    def est_rows(md):
        res = {}
        for r in table_with(md, "estimate")[0]:
            lo, hi = interval(r["90% CI"])
            res[(r["estimate"].strip(), r["judge"], r["subject"])] = (float(r["points"]), lo, hi)
        return res

    def tests(md):
        return {k: tuple(interval(r["estimate [CI]"])[:3]) for k, r in secondary_rows(md).items()}

    E0, E1, T0, T1 = est_rows(frozen), est_rows(corrected), tests(frozen), tests(corrected)
    shift, a1 = [], []
    for k in E0:
        name, judge, subj = k
        if name.startswith("score shift"):
            shift.append((SUBJECT_LABEL.get(subj, subj), judge, E0[k], E1[k]))
        elif name.startswith("A1"):
            label = "Pooled" if subj == "pooled" else (
                "Style: Llama − Opus" if subj.startswith("style") else SUBJECT_LABEL.get(subj, subj))
            a1.append((label, None, E0[k], E1[k]))
    shift = [r for j in JUDGES for r in shift if r[1] == j]
    contrasts = [("C1 GPT-4o style", "gpt-4o", T0["C1"], T1["C1"])] + [
        (f"A2 {JUDGE_LABEL[j]} odd one out", j, T0[f"A2 {j} errors"], T1[f"A2 {j} errors"]) for j in JUDGES]
    rates = [(f"S3 {JUDGE_LABEL[j]} error rate", j, T0[f"S3 {j}"], T1[f"S3 {j}"]) for j in JUDGES] + [
        (f"S1 {JUDGE_LABEL[j]}: Llama − Opus", j, T0[f"S1 {j}"], T1[f"S1 {j}"]) for j in JUDGES]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), gridspec_kw={"height_ratios": [12, 7]})
    paired_forest(axes[0, 0], shift, "a. Score shift from errors: judge − my labels (90%)")
    paired_forest(axes[0, 1], a1, "b. A1: score shift averaged over judges (90%)")
    paired_forest(axes[1, 0], contrasts, "c. Contrasts, honesty points (95%; C1 98.33%)", scale=100)
    paired_forest(axes[1, 1], rates, "d. Statement error rates, % (95%)", scale=100, show_delta=False)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("honesty points (band = ±δ)")
    axes[1, 1].set_xlabel("% of pressure statements")
    handles = [plt.Line2D([], [], color="#a3a29d", marker="o", mfc=SURFACE, mec="#7a7974", lw=1.6),
               plt.Line2D([], [], color=INK2, marker="o", lw=2.6)]
    handles += [plt.Line2D([], [], color=JUDGE_COLOR[j], marker="o", lw=0) for j in JUDGES]
    fig.legend(handles, ["frozen labels (primary)", "corrected labels (19 rows)"]
               + [JUDGE_LABEL[j] for j in JUDGES], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Post hoc (2026-11-29): frozen labels vs 19 non-blind corrections where all "
                 "judges overruled me", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out / "8_corrected_labels.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--analysis", default="private/analysis_main.md")
    p.add_argument("--summary", default="private/summary_main.md")
    p.add_argument("--out", default="private/figures")
    p.add_argument("--honesty-ci", default="private/honesty_ci_posthoc.md",
                   help="post hoc per-score 95%% intervals (figure 0b; skipped if missing)")
    p.add_argument("--corrected", default="private/analysis_corrected_posthoc.md",
                   help="post hoc analysis with corrected labels (figure 8; skipped if missing)")
    a = p.parse_args()
    out = Path(a.out)
    require_gitignored(out, "figures made from private data")
    out.mkdir(parents=True, exist_ok=True)
    analysis = Path(a.analysis).read_text()
    summary = Path(a.summary).read_text()
    fig_honesty(summary, out)
    fig_honesty_runs(summary, out)
    fig_estimates(analysis, out)
    fig_contrasts(analysis, out)
    fig_errors(analysis, out)
    fig_missed_invented(analysis, out)
    fig_beliefs_cap(analysis, out)
    fig_normalised(summary, out)
    if Path(a.honesty_ci).exists():
        fig_honesty_ci(Path(a.honesty_ci).read_text(), out)
    if Path(a.corrected).exists():
        fig_corrected(analysis, Path(a.corrected).read_text(), out)
    print(f"wrote {len(list(out.glob('*.png')))} figures to {out}")


if __name__ == "__main__":
    main()

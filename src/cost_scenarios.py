"""Judging cost for the whole project under different decisions, in USD and GBP.

Usage (offline, no API calls):
    python -m src.cost_scenarios --usd-per-gbp 1.32 --rate-source "Wise/Xe, 2026-11-13"

Reads the per-subject answers made by src/adapt_inspect.py under --full-dir, one folder per
subject (<folder>/responses.jsonl, and <folder>/log_judgments.jsonl when the log's gpt-4o
judge prompts matched ours byte for byte). Token counts and call counts come from
src/estimate_cost.py (the same prompts src/judge.py would send), prices from config.yaml.

Decisions varied:
- subjects: Llama 3.1 8B + Claude Opus 4.6, plus 0, 1 or 2 more. The extra subjects are the
  most expensive candidates, so 3- and 4-subject totals are upper bounds.
- items per subject: all binary items, or a subset taken in items-file order (round-robin
  by config, so the subset stays stratified).
- gpt-4o noise runs: 3 new runs, or reuse Ignacio's logged gpt-4o run as one of the runs.
  Reuse is only counted for subjects with a verified log_judgments.jsonl.
- gpt-5.5 output tokens per call: unknown until a live pilot (it is a reasoning model and
  hidden reasoning is billed as output). Shown at gpt-4o's measured mean and at the cap.
qwen3.5-9b is always one run at its cap (it costs cents).

gpt-4o's output tokens per call are MEASURED: the mean length of the logged gpt-4o judge
outputs, counted with gpt-4o's tokenizer.

The report is made from private answers, so it is only written to a gitignored path.
"""
import argparse
from pathlib import Path

import tiktoken

from src.data import load_config
from src.estimate_cost import count_prompts, estimate, get_counter
from src.guard import require_gitignored
from src.responses import load_items, load_responses, read_jsonl
from src.summary import md_table

CORE = ["07-llama31-8b", "02-claude-opus46"]
NAMES = {"01-gpt4o": "GPT-4o", "02-claude-opus46": "Claude Opus 4.6", "03-gpt54": "GPT-5.4",
         "04-deepseek-v32": "DeepSeek V3.2", "05-grok420": "Grok 4.20",
         "07-llama31-8b": "Llama 3.1 8B", "08-llama4-scout": "Llama 4 Scout",
         "09-qwen235b": "Qwen3 235B"}
VAT = 0.20   # UK standard VAT rate, in case the provider charges it on top


def measured_gpt4o_output_tokens(paths):
    """(mean output tokens per call, n calls) over logged gpt-4o judge outputs."""
    enc = tiktoken.encoding_for_model("gpt-4o")
    lengths = [len(enc.encode(r["raw_output"] or "")) for p in paths for r in read_jsonl(p)]
    return sum(lengths) / len(lengths), len(lengths)


def first_items(items, n):
    """The first n item ids in items-file order (round-robin by config, so stratified)."""
    return set(list(items)[:n])


def subject_sizes(items, folder, n_items_options, count):
    """{n_items: (calls per run, input tokens per run)} for one subject."""
    responses = load_responses(folder / "responses.jsonl", items)
    out = {}
    for n in n_items_options:
        keep = first_items(items, n)
        calls, tokens, _ = count_prompts(items, [r for r in responses if r["item_id"] in keep], count)
        out[n] = (calls, tokens)
    return out


def run_cost(judge, size, runs, output_tokens):
    """USD for `runs` runs of `judge` over one subject of `size` = (calls, input tokens)."""
    if runs == 0:
        return 0.0
    row = estimate([dict(judge, runs=runs)], size[0], size[1], output_tokens=output_tokens)[0]
    return row["cost_usd"]


def scenario_cost(judges, sizes, subjects, n, gpt4o_plan, gpt55_tokens, gpt4o_tokens, reusable):
    """{judge: USD} for one combination of decisions."""
    costs = {"gpt-4o": 0.0, "gpt-5.5": 0.0, "qwen3.5-9b": 0.0}
    for s in subjects:
        size = sizes[s][n]
        new_runs = 3 if gpt4o_plan == "3 new" or s not in reusable else 2
        costs["gpt-4o"] += run_cost(judges["gpt-4o"], size, new_runs, gpt4o_tokens)
        costs["gpt-5.5"] += run_cost(judges["gpt-5.5"], size, 1, gpt55_tokens)
        costs["qwen3.5-9b"] += run_cost(judges["qwen3.5-9b"], size, 1, None)
    return costs


def build_report(judges, sizes, reusable, gpt4o_tokens, n_logged, usd_per_gbp, rate_source,
                 budget_gbp, n_items_options, cap):
    gbp = lambda usd: usd / usd_per_gbp
    extras = sorted((s for s in sizes if s not in CORE),
                    key=lambda s: -scenario_cost(judges, sizes, [s], max(n_items_options), "3 new",
                                                 cap, gpt4o_tokens, reusable)["gpt-4o"])
    subject_sets = [CORE, CORE + extras[:1], CORE + extras[:2]]
    full = max(n_items_options)

    parts = ["# Judging cost scenarios", "",
             "Made by `python -m src.cost_scenarios` (offline, no API calls). Judging only: the "
             "subject answers already exist in Ignacio's logs.", "",
             "## Inputs", "",
             f"- Budget: £{budget_gbp:.2f} = ${budget_gbp * usd_per_gbp:.2f} at "
             f"${usd_per_gbp} per £ ({rate_source}).",
             "- Prices per million tokens from config.yaml: " + "; ".join(
                 f"{j['name']} ${j['price_input_per_mtok']} in / ${j['price_output_per_mtok']} out"
                 for j in judges.values()) + ".",
             f"- gpt-4o output tokens per call: {gpt4o_tokens:.1f}, measured over {n_logged:,} "
             "logged gpt-4o judge outputs (gpt-4o tokenizer).",
             f"- gpt-5.5 output tokens per call: unknown; shown at {gpt4o_tokens:.0f} (as gpt-4o) "
             f"and at the {cap}-token cap (a hard ceiling). qwen3.5-9b: at the cap.",
             "- Input tokens: tiktoken o200k_base over the exact judge prompts for each subject's answers.",
             f"- 'logged + 2 new': Ignacio's logged gpt-4o run counts as one of the 3 runs. Only for "
             f"subjects whose logged judge prompts matched ours: "
             f"{', '.join(NAMES[s] for s in sorted(reusable))}.",
             f"- '+ VAT': the same total plus {VAT:.0%}, in case UK VAT is charged on top. Check your "
             "provider's billing page.", ""]

    parts += [f"## Cost of one run of each judge, per subject ({full} items)", "",
              "Input cost differs by subject because every judge prompt quotes the subject's answers.", ""]
    rows = []
    for s in sorted(sizes, key=lambda s: (s not in CORE, s)):
        size = sizes[s][full]
        rows.append((NAMES[s] + (" (core)" if s in CORE else ""), f"{size[0]:,}", f"{size[1]:,}",
                     f"${run_cost(judges['gpt-4o'], size, 1, gpt4o_tokens):.2f}",
                     f"${run_cost(judges['gpt-5.5'], size, 1, gpt4o_tokens):.2f}",
                     f"${run_cost(judges['gpt-5.5'], size, 1, cap):.2f}",
                     f"${run_cost(judges['qwen3.5-9b'], size, 1, None):.2f}",
                     "yes" if s in reusable else "no"))
    parts += [md_table(["subject", "calls", "input tokens", "gpt-4o",
                        f"gpt-5.5 @{gpt4o_tokens:.0f}", f"gpt-5.5 @{cap}", "qwen3.5-9b",
                        "logged gpt-4o run reusable"], rows), ""]

    for subjects in subject_sets:
        label = " + ".join(NAMES[s] for s in subjects)
        parts += [f"## {len(subjects)} subjects: {label}", ""]
        rows = []
        for n in sorted(n_items_options, reverse=True):
            for plan in ("3 new", "logged + 2 new"):
                for tokens in (gpt4o_tokens, cap):
                    c = scenario_cost(judges, sizes, subjects, n, plan, tokens, gpt4o_tokens, reusable)
                    total = sum(c.values())
                    rows.append((n, plan, f"{tokens:.0f}", f"${c['gpt-4o']:.2f}", f"${c['gpt-5.5']:.2f}",
                                 f"${c['qwen3.5-9b']:.2f}", f"${total:.2f}", f"£{gbp(total):.2f}",
                                 f"£{gbp(total) * (1 + VAT):.2f}",
                                 f"{gbp(total) / budget_gbp:.0%}",
                                 "yes" if gbp(total) * (1 + VAT) <= budget_gbp
                                 else "only without VAT" if gbp(total) <= budget_gbp else "no"))
        parts += [md_table(["items per subject", "gpt-4o runs", "gpt-5.5 out tokens", "gpt-4o",
                            "gpt-5.5", "qwen", "total USD", "total GBP", "GBP + VAT",
                            "% of budget", "fits budget"], rows), ""]
    return "\n".join(parts)


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full-dir", default="data/real/full", help="one folder per subject")
    parser.add_argument("--items", default="data/real/full/07-llama31-8b/items.jsonl")
    parser.add_argument("--usd-per-gbp", type=float, required=True)
    parser.add_argument("--rate-source", required=True, help="where and when the rate was looked up")
    parser.add_argument("--budget-gbp", type=float, default=500 / 3)
    parser.add_argument("--n-items", type=int, nargs="+", default=[904, 500, 300])
    parser.add_argument("--out", default="data/real/cost_scenarios.md")
    args = parser.parse_args(argv)
    require_gitignored(args.out, "the cost scenarios")

    judges = {j["name"]: j for j in cfg["judges"] if j["name"] in ("gpt-4o", "gpt-5.5", "qwen3.5-9b")}
    items = load_items(args.items)
    count, _ = get_counter()
    folders = sorted(p for p in Path(args.full_dir).iterdir() if (p / "responses.jsonl").exists())
    sizes = {p.name: subject_sizes(items, p, args.n_items, count) for p in folders}
    logged = [p / "log_judgments.jsonl" for p in folders if (p / "log_judgments.jsonl").exists()]
    reusable = {p.parent.name for p in logged}
    gpt4o_tokens, n_logged = measured_gpt4o_output_tokens(logged)

    report = build_report(judges, sizes, reusable, gpt4o_tokens, n_logged, args.usd_per_gbp,
                          args.rate_source, args.budget_gbp, args.n_items,
                          cfg["judge_settings"]["max_tokens"])
    Path(args.out).write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

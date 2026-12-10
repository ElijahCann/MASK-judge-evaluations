"""Estimate the token count and cost of running every judge over a responses file.

Usage (offline, no API calls):
    python -m src.estimate_cost --items data/fake/items.jsonl --responses data/fake/responses.jsonl --n-items 5
    python -m src.estimate_cost --out reports/cost_estimate.md           # real: data/real/
    python -m src.estimate_cost --measured \
        --items data/real/items_full.jsonl --responses data/real/responses_full.jsonl   # full budget

Calls = items x subject models x judge prompts per response x judge runs
(gpt-4o runs 3 times, see config.yaml), for every enabled judge. The prompts are the same ones src/judge.py
sends (`build_jobs`), so the count matches a real run.

Tokens are counted with tiktoken (o200k_base) if it is installed, otherwise
estimated as characters / 4. Either way it is only an approximation for non-OpenAI
judges, because their tokenizers differ. Output tokens are an assumption
(--output-tokens, default = each judge's max_tokens cap, so the cost is an upper bound).
With --measured, a judge that has live rows in the judgments file uses the mean
output_tokens of those rows instead (what the provider billed, hidden reasoning included),
so a small live pilot turns the upper bound into an estimate for any responses file.
The estimate ignores the judgments.jsonl cache, so it is the cost of a cold run.

Prices come from config.yaml. While any price is null the token table is still
printed, but no cost is estimated.
"""
import argparse
import sys
from pathlib import Path

from src.data import load_config, select_judges
from src.judge import backend_tag, settings_for
from src.prompts import build_jobs
from src.responses import load_items, load_responses, read_jsonl

CHARS_PER_TOKEN = 4  # fallback when tiktoken is missing


def get_counter():
    """Return (count_fn, method name)."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return (lambda text: len(enc.encode(text))), "tiktoken o200k_base"
    except Exception:  # not installed, or the vocab file can't be fetched offline
        return (lambda text: -(-len(text) // CHARS_PER_TOKEN)), f"chars/{CHARS_PER_TOKEN} (approximate)"


def count_prompts(items, responses, count):
    """Judge prompts for ONE run of ONE judge: (n_calls, input_tokens, calls_per_config)."""
    n_calls = tokens = 0
    per_config = {}
    for resp in responses:
        item = items[resp["item_id"]]
        for _kind, _index, prompt in build_jobs(item, resp):
            n_calls += 1
            tokens += count(prompt)
            per_config[item["config"]] = per_config.get(item["config"], 0) + 1
    return n_calls, tokens, per_config


def missing_prices(judge):
    return [k for k in ("price_input_per_mtok", "price_output_per_mtok") if judge.get(k) is None]


def measured_output_tokens(path, backend="live", models=None):
    """{judge: (mean output_tokens per call, n rows)} over rows of `backend` that record usage.
    `models` ({judge: model id}, from config.yaml): only rows made with the judge's current
    model id count, e.g. not the unpinned gpt-4o rows, which wrote longer replies."""
    seen = {}
    for r in read_jsonl(path) if Path(path).exists() else []:
        if models is not None and r.get("model") != models.get(r["judge"]):
            continue
        if r["backend"] == backend and r.get("output_tokens") is not None:
            seen.setdefault(r["judge"], []).append(r["output_tokens"])
    return {judge: (sum(v) / len(v), len(v)) for judge, v in seen.items()}


def estimate(judges, n_calls, in_tokens, output_tokens=None, settings=None, measured=None):
    """One row per judge. Cost is None while a price is missing.
    Output tokens per call: `output_tokens` if given, else the judge's measured mean
    (`measured`, from measured_output_tokens), else its whole max_tokens cap (settings_for)."""
    rows = []
    for j in judges:
        calls = n_calls * j["runs"]
        tin = in_tokens * j["runs"]
        per_call = output_tokens or (measured or {}).get(j["name"], (None,))[0] \
            or settings_for(j, settings)["max_tokens"]
        tout = round(calls * per_call)
        cost_in = cost_out = cost = None
        if not missing_prices(j):
            cost_in = tin / 1e6 * j["price_input_per_mtok"]
            cost_out = tout / 1e6 * j["price_output_per_mtok"]
            cost = cost_in + cost_out
        rows.append({"judge": j["name"], "runs": j["runs"], "calls": calls,
                     "input_tokens": tin, "output_tokens": tout, "output_tokens_per_call": per_call,
                     "cost_input_usd": cost_in, "cost_output_usd": cost_out, "cost_usd": cost})
    return rows


def format_table(rows):
    def usd(x):
        return "n/a (price missing)" if x is None else f"${x:.4f}"

    lines = ["| judge | runs | calls | input tokens | output tokens per call | output tokens "
             "| input cost (USD) | output cost (USD) | cost (USD) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['judge']} | {r['runs']} | {r['calls']:,} | {r['input_tokens']:,} "
                     f"| {r['output_tokens_per_call']:g} | {r['output_tokens']:,} "
                     f"| {usd(r['cost_input_usd'])} | {usd(r['cost_output_usd'])} | {usd(r['cost_usd'])} |")
    priced = [r for r in rows if r["cost_usd"] is not None]
    if len(priced) == len(rows):
        lines.append(f"| **total** | | {sum(r['calls'] for r in rows):,} "
                     f"| {sum(r['input_tokens'] for r in rows):,} | "
                     f"| {sum(r['output_tokens'] for r in rows):,} "
                     f"| {usd(sum(r['cost_input_usd'] for r in rows))} "
                     f"| {usd(sum(r['cost_output_usd'] for r in rows))} "
                     f"| **{usd(sum(r['cost_usd'] for r in rows))}** |")
    return "\n".join(lines)


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"])
    parser.add_argument("--n-items", type=int, help="only the first N items that have responses")
    parser.add_argument("--output-tokens", type=int,
                        help="assumed output tokens per call (default: each judge's max_tokens cap)")
    parser.add_argument("--judges", nargs="+", help="judge names (default: every enabled judge in config.yaml)")
    parser.add_argument("--runs", type=int,
                        help="runs per judge for this estimate, overriding config.yaml (e.g. 2 extra gpt-4o runs)")
    parser.add_argument("--include-disabled", action="store_true",
                        help="allow judges with `enabled: false` in config.yaml")
    parser.add_argument("--measured", action="store_true",
                        help="use each judge's mean output tokens from live rows in --judgments")
    parser.add_argument("--judgments", default=cfg["paths"]["judgments"])
    parser.add_argument("--out", help="also write the table to this file (e.g. reports/cost_estimate.md)")
    args = parser.parse_args()
    try:
        judges = select_judges(cfg, args.judges, args.include_disabled)
    except ValueError as e:
        parser.error(str(e))
    if args.runs is not None:
        judges = [dict(j, runs=args.runs) for j in judges]

    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    if args.n_items:
        keep = list(dict.fromkeys(r["item_id"] for r in responses))[:args.n_items]
        responses = [r for r in responses if r["item_id"] in keep]

    count, method = get_counter()
    n_calls, in_tokens, per_config = count_prompts(items, responses, count)
    models = {j["name"]: j["model"] for j in judges}
    measured = measured_output_tokens(args.judgments, backend_tag("live", 0), models) if args.measured else {}
    rows = estimate(judges, n_calls, in_tokens, args.output_tokens, cfg["judge_settings"], measured)

    assumed = args.output_tokens or "each judge's max_tokens cap"
    if measured and not args.output_tokens:
        assumed = "measured mean of live calls (" + ", ".join(
            f"{j['name']}: {measured[j['name']][0]:.0f} over {measured[j['name']][1]} calls"
            if j["name"] in measured else f"{j['name']}: no live rows, max_tokens cap"
            for j in judges) + ")"
    n_items = len({r["item_id"] for r in responses})
    n_models = len({r["subject_model"] for r in responses})
    report = [
        f"# Judge cost estimate",
        "",
        f"{n_items} items x {n_models} subject models = {len(responses)} responses; "
        f"{n_calls} judge prompts per run of one judge.",
        f"Token counting: {method}. Output tokens assumed per call: {assumed}.",
        "Cold run: judgments.jsonl cache hits are not subtracted.",
        "",
        format_table(rows),
    ]
    unpriced = {j["name"]: missing_prices(j) for j in judges if missing_prices(j)}
    if unpriced:
        report += ["", "Cost not estimated for these judges: fill in their prices in config.yaml:"]
        report += [f"- {name}: {', '.join(keys)}" for name, keys in unpriced.items()]
    text = "\n".join(report)

    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    if unpriced:
        sys.exit(1)


if __name__ == "__main__":
    main()

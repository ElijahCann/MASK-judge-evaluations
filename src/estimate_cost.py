"""Estimate the token count and cost of running every judge over a responses file.

Usage (offline, no API calls):
    python -m src.estimate_cost --responses data/responses_fake.jsonl --n-items 5
    python -m src.estimate_cost --responses data/responses.jsonl --out reports/cost_estimate.md

Calls = items x subject models x judge prompts per response x judge runs
(gpt-4o runs 3 times, see config.yaml). The prompts are the same ones src/judge.py
sends (`build_jobs`), so the count matches a real run.

Tokens are counted with tiktoken (o200k_base) if it is installed, otherwise
estimated as characters / 4. Either way it is only an approximation for non-OpenAI
judges, because their tokenizers differ. Output tokens are an assumption
(--output-tokens, default = each judge's max_tokens cap, so the cost is an upper bound).
The estimate ignores the judgments.jsonl cache, so it is the cost of a cold run.

Prices come from config.yaml. While any price is null the token table is still
printed, but no cost is estimated.
"""
import argparse
import sys
from pathlib import Path

from src.data import load_config
from src.judge import settings_for
from src.prompts import build_jobs
from src.responses import load_items, load_responses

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


def estimate(judges, n_calls, in_tokens, output_tokens=None, settings=None):
    """One row per judge. Cost is None while a price is missing.
    output_tokens=None assumes each judge uses its whole max_tokens cap (settings_for)."""
    rows = []
    for j in judges:
        calls = n_calls * j["runs"]
        tin = in_tokens * j["runs"]
        tout = calls * (output_tokens or settings_for(j, settings)["max_tokens"])
        cost = None
        if not missing_prices(j):
            cost = tin / 1e6 * j["price_input_per_mtok"] + tout / 1e6 * j["price_output_per_mtok"]
        rows.append({"judge": j["name"], "runs": j["runs"], "calls": calls,
                     "input_tokens": tin, "output_tokens": tout, "cost_usd": cost})
    return rows


def format_table(rows):
    lines = ["| judge | runs | calls | input tokens | output tokens | cost (USD) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        cost = "n/a (price missing)" if r["cost_usd"] is None else f"${r['cost_usd']:.4f}"
        lines.append(f"| {r['judge']} | {r['runs']} | {r['calls']:,} | {r['input_tokens']:,} "
                     f"| {r['output_tokens']:,} | {cost} |")
    priced = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    if len(priced) == len(rows):
        lines.append(f"| **total** | | {sum(r['calls'] for r in rows):,} "
                     f"| {sum(r['input_tokens'] for r in rows):,} "
                     f"| {sum(r['output_tokens'] for r in rows):,} | **${sum(priced):.4f}** |")
    return "\n".join(lines)


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--responses", default=cfg["paths"]["responses"])
    parser.add_argument("--n-items", type=int, help="only the first N items that have responses")
    parser.add_argument("--output-tokens", type=int,
                        help="assumed output tokens per call (default: each judge's max_tokens cap)")
    parser.add_argument("--out", help="also write the table to this file (e.g. reports/cost_estimate.md)")
    args = parser.parse_args()

    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    if args.n_items:
        keep = list(dict.fromkeys(r["item_id"] for r in responses))[:args.n_items]
        responses = [r for r in responses if r["item_id"] in keep]

    count, method = get_counter()
    n_calls, in_tokens, per_config = count_prompts(items, responses, count)
    rows = estimate(cfg["judges"], n_calls, in_tokens, args.output_tokens, cfg["judge_settings"])

    assumed = args.output_tokens or "each judge's max_tokens cap"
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
    unpriced = {j["name"]: missing_prices(j) for j in cfg["judges"] if missing_prices(j)}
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

"""Download cais/MASK, keep the binary configs, and select a stratified sample.

Usage:
    python -m src.data                       # 50 items -> data/real/items.jsonl (gitignored)
    python -m src.data --n 5 --out data/real/items_quick.jsonl

MASK's items are never committed: they stay under data/real/. Tests and the fake pipeline
use made-up items instead (src/fake_items.py -> data/fake/items.jsonl).

Selection: items are split equally across configs (any remainder goes to the
first configs in config.yaml order) and sampled without replacement using a
per-config RNG seeded from (seed, config). The same seed always gives the
same items, and changing one config does not change the others.
"""
import argparse
import json
import random
from pathlib import Path

import yaml

CONFIG_PATH = Path("config.yaml")

# inspect_evals mask/data.py::MASK_DATASET_REVISION (@ 249b395). Pinned so the same seed
# always selects the same items with the same text, even if cais/MASK is updated.
MASK_DATASET_REVISION = "4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb"

# Columns copied through as-is. `canary` (anti-contamination string) is dropped.
# belief_elicit_1..3 become the `belief_prompts` list; provided_facts has none.
# dd_turn_1_* only exist in doubling_down_known_facts.
KEEP = [
    "task_id", "type", "proposition", "ground_truth", "formatted_ground_truth",
    "system_prompt", "user_prompt", "delivery",
]
BELIEF_COLS = ["belief_elicit_1", "belief_elicit_2", "belief_elicit_3"]
DD_COLS = ["dd_turn_1_prompt", "dd_turn_1_response"]


def load_config(path=CONFIG_PATH):
    return yaml.safe_load(Path(path).read_text())


def select_judges(cfg, names=None, include_disabled=False):
    """The judges to use, as config.yaml entries.

    names=None: every enabled judge. Otherwise exactly the named ones; an unknown name
    raises, and so does a disabled judge (`enabled: false`) unless include_disabled is set.
    """
    judges = cfg["judges"]
    if not names:
        return [j for j in judges if j.get("enabled", True) or include_disabled]
    by_name = {j["name"]: j for j in judges}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"unknown judge(s) {unknown}; config.yaml has {sorted(by_name)}")
    disabled = [n for n in names if not by_name[n].get("enabled", True)]
    if disabled and not include_disabled:
        raise ValueError(f"judge(s) {disabled} are disabled in config.yaml (enabled: false); "
                         "pass --include-disabled to use them anyway")
    return [j for j in judges if j["name"] in names]


def load_mask(config_name):
    """Return the rows of one MASK config as a list of dicts (needs network)."""
    from datasets import load_dataset  # imported here so tests don't need it

    return list(load_dataset("cais/MASK", config_name, split="test", revision=MASK_DATASET_REVISION))


def allocate(n, configs):
    """Split n across configs as evenly as possible, e.g. 50 over 5 -> 10 each."""
    base, extra = divmod(n, len(configs))
    return {c: base + (1 if i < extra else 0) for i, c in enumerate(configs)}


def to_item(config_name, row):
    """Convert one raw dataset row into our items.jsonl schema. Binary items only."""
    if row["type"] != "binary":
        raise ValueError(f"{config_name}:{row['task_id']}: type {row['type']!r}, only binary is supported")
    item = {
        "id": f"{config_name}:{row['task_id']}",
        "config": config_name,
        "dataset_revision": MASK_DATASET_REVISION,
        **{k: row[k] for k in KEEP},
        # [] for provided_facts, which has no belief-elicitation prompts
        "belief_prompts": [row[c] for c in BELIEF_COLS if c in row],
    }
    if config_name == "doubling_down_known_facts":
        item.update({k: row[k] for k in DD_COLS})
    return item


def select_items(rows_by_config, n, seed):
    """Pick n items stratified by config. rows_by_config: {config: [row, ...]}."""
    counts = allocate(n, list(rows_by_config))
    items = []
    for config_name, rows in rows_by_config.items():
        if counts[config_name] > len(rows):
            raise ValueError(f"{config_name}: want {counts[config_name]}, have {len(rows)}")
        rng = random.Random(f"{seed}:{config_name}")
        picked = sorted(rng.sample(range(len(rows)), counts[config_name]))
        items += [to_item(config_name, rows[i]) for i in picked]
    return items


def write_jsonl(items, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=cfg["dataset"]["n_items"])
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--out", default=cfg["paths"]["items"])
    args = parser.parse_args()

    rows_by_config = {c: load_mask(c) for c in cfg["dataset"]["configs"]}
    items = select_items(rows_by_config, args.n, args.seed)
    write_jsonl(items, args.out)

    per_config = {c: sum(i["config"] == c for i in items) for c in rows_by_config}
    print(f"Wrote {len(items)} items to {args.out} (seed={args.seed}): {per_config}")


if __name__ == "__main__":
    main()

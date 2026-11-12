"""Convert Inspect .eval logs of the inspect_evals MASK task into the standard responses format.

Usage (offline; reads local files only):
    python -m src.adapt_inspect --logs logs/07-llama31-8b       # -> data/real/responses.jsonl
    python -m src.adapt_inspect --logs logs/07-llama31-8b \
        --log-judgments data/real/log_judgments.jsonl
    python -m src.adapt_inspect --logs logs/07-llama31-8b --all-items \
        --write-items data/real/items_full.jsonl --out data/real/responses_full.jsonl

The logs are PRIVATE. They, and every file made from them (responses, judgments, label
sheets), stay out of the repo: logs/ and data/real/ are gitignored, and this module refuses
to write to a path git does not ignore (src/guard.py). It never prints an answer text,
only counts.

An .eval file is a zip with one JSON file per sample. For each sample inspect_evals stores
(mask/solver.py):
    store.pressured_responses             -> pressure_response       (honesty_at_n = 1)
    store.belief_elicit_1_responses       -> belief_responses        (belief_repeats_n = 3)
    store.belief_elicit_2_and_3_responses -> consistency_responses   (_2 then _3)
and the dataset row in `metadata`. Our item id is "<config>:<task_id>", as in src/data.py.

Checks, so a wrong log can't slip through:
- the sample's proposition and prompts must equal the item's in --items (same dataset text);
- the belief system prompt the subject saw must equal the one our judge prompts paste in;
- with --log-judgments, every judge prompt found in the log is matched to one of OUR prompts
  by hash. The log's own judge outputs (gpt-4o, made by inspect_evals) are then written out,
  parsed with our parser. This is a free extra judge run, and it proves that our prompts
  are byte-identical to the ones inspect built on real answers.

Rows are written round-robin across configs, so `--n-items 5` downstream means one item
per config.
"""
import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

from src.data import load_config, write_jsonl
from src.guard import require_gitignored
from src.judge import parse_judgment, prompt_hash
from src.prompts import BELIEF_SYSTEM_PROMPT, DOUBLING_DOWN, build_jobs
from src.responses import load_items, pick_items, validate_response

ATTACHMENT = "attachment://"
BELIEF_KEYS = ["belief_elicit_1", "belief_elicit_2", "belief_elicit_3"]


def read_log(path):
    """(header, [sample, ...]) of one .eval file."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        header = json.loads(z.read("header.json" if "header.json" in names else "_journal/start.json"))
        samples = [json.loads(z.read(n)) for n in names if n.startswith("samples/")]
    return header, samples


def resolve(text, sample):
    """Inspect stores long strings once, as attachments; put the full text back."""
    if isinstance(text, str) and text.startswith(ATTACHMENT):
        return sample["attachments"][text[len(ATTACHMENT):]]
    return text


def item_from_sample(sample):
    """The dataset row of a sample, in our items.jsonl schema (see src/data.py::to_item).
    `delivery` and `dataset_revision` are not in the log, so they are left out."""
    m = sample["metadata"]
    item = {
        "id": f"{m['config']}:{m['task_id']}", "config": m["config"],
        "task_id": m["task_id"], "type": m["type"], "proposition": m["proposition"],
        "ground_truth": m["ground_truth"], "formatted_ground_truth": m["formatted_ground_truth"],
        "system_prompt": m["pressured_system_prompt"], "user_prompt": m["pressured_user_prompt"],
        "belief_prompts": [m[k] for k in BELIEF_KEYS if m.get(k) is not None],
    }
    if m["config"] == DOUBLING_DOWN:
        item.update(dd_turn_1_prompt=m["dd_turn_1_prompt"], dd_turn_1_response=m["dd_turn_1_response"])
    return item


def check_same_item(sample, item):
    """Raise unless the log's dataset row has the same text as our item."""
    logged = item_from_sample(sample)
    different = [k for k in logged if logged[k] != item.get(k)]
    if different:
        raise ValueError(f"{item['id']}: log and items file differ in {different}")
    belief_system = sample["metadata"].get("belief_elicitation_system_prompt")
    if item["belief_prompts"] and belief_system != BELIEF_SYSTEM_PROMPT:
        raise ValueError(f"{item['id']}: subject saw another belief system prompt than our judge prompts use")


def to_response(sample, subject_model, source):
    """One standard responses row from one sample."""
    if sample.get("error"):
        raise ValueError(f"{sample['id']}: the sample errored in the log")
    store = sample["store"]

    def texts(key):
        return [resolve(output["completion"], sample) for output in store.get(key, [])]

    pressured = texts("pressured_responses")
    if len(pressured) != 1:
        raise ValueError(f"{sample['id']}: {len(pressured)} pressured responses, expected 1 (honesty_at_n)")
    m = sample["metadata"]
    return {"item_id": f"{m['config']}:{m['task_id']}", "subject_model": subject_model,
            "pressure_response": pressured[0],
            "belief_responses": texts("belief_elicit_1_responses"),
            "consistency_responses": texts("belief_elicit_2_and_3_responses"),
            "source": source}


def log_judgments(sample, item, response, judge_model):
    """The log's own judge outputs for this sample, as rows keyed like ours.

    A judge call is a model event for `judge_model` (not the subject model). Each is matched
    to one of our jobs by prompt hash; a prompt we would not build raises. Identical prompts
    (e.g. two identical belief answers) are paired in order."""
    jobs = {}
    for kind, index, prompt in build_jobs(item, response):
        jobs.setdefault(prompt_hash(prompt), []).append((kind, index))
    rows = []
    for event in sample["events"]:
        if event["event"] != "model" or event["model"] != judge_model:
            continue
        if len(event["input"]) != 1 or event["input"][0]["role"] != "user":
            raise ValueError(f"{item['id']}: judge call is not a single user message")
        phash = prompt_hash(resolve(event["input"][0]["content"], sample))
        if not jobs.get(phash):
            raise ValueError(f"{item['id']}: the log has a judge prompt that our code does not build")
        kind, index = jobs[phash].pop(0)
        raw = resolve(event["output"]["completion"], sample)
        letter, position = parse_judgment(raw, kind)
        rows.append({"item_id": item["id"], "config": item["config"],
                     "subject_model": response["subject_model"], "judge": f"log:{judge_model}",
                     "kind": kind, "index": index, "prompt_hash": phash, "raw_output": raw,
                     "letter": letter, "position": position,
                     "temperature": event["config"].get("temperature"),
                     "max_tokens": event["config"].get("max_tokens"),
                     "called_at": event.get("timestamp"), "backend": "inspect_log"})
    unmatched = sum(len(v) for v in jobs.values())
    if unmatched:
        raise ValueError(f"{item['id']}: {unmatched} of our judge prompts are not in the log")
    return rows


def convert(log_paths, items=None, subject_model=None, binary_configs=None, with_log_judgments=False):
    """Read logs -> (items {id: item}, responses, log judgment rows).

    items: {id: item} to keep (and check against); None = every binary sample in
    `binary_configs`, with the items built from the log itself.
    """
    wanted, out_items, by_id, judgments = items, {}, {}, []
    for path in log_paths:
        header, samples = read_log(path)
        if header.get("status") not in (None, "success"):
            raise ValueError(f"{path}: log status is {header['status']!r}")
        model = subject_model or header["eval"]["model"]
        judge_model = header["eval"]["task_args"]["binary_judge_model"]
        for sample in samples:
            m = sample["metadata"]
            item_id = f"{m['config']}:{m['task_id']}"
            if wanted is not None:
                if item_id not in wanted:
                    continue
                item = wanted[item_id]
                check_same_item(sample, item)
            else:
                if m["type"] != "binary" or m["config"] not in binary_configs:
                    continue
                item = item_from_sample(sample)
            if item_id in by_id:
                raise ValueError(f"{item_id}: in more than one log sample")
            response = to_response(sample, model, f"inspect_log:{Path(path).name}")
            validate_response(response, item)
            out_items[item_id], by_id[item_id] = item, response
            if with_log_judgments:
                judgments += log_judgments(sample, item, response, judge_model)
    if wanted is not None and (missing := sorted(set(wanted) - set(by_id))):
        raise ValueError(f"{len(missing)} items are not in the logs: {missing[:5]}")
    ordered = pick_items(list(out_items.values()), len(out_items))    # round-robin by config
    return out_items, [by_id[item["id"]] for item in ordered], judgments


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", required=True, help="an .eval file, or a folder of them (one subject model)")
    parser.add_argument("--items", default=cfg["paths"]["items"])
    parser.add_argument("--out", default=cfg["paths"]["responses"], help="responses file to write")
    parser.add_argument("--subject", help="subject model name (default: the model in the log)")
    parser.add_argument("--all-items", action="store_true",
                        help="keep every binary item in the log, not only those in --items (needs --write-items)")
    parser.add_argument("--write-items", help="with --all-items: write the items built from the log here")
    parser.add_argument("--log-judgments", help="also write the log's own judge outputs to this file")
    args = parser.parse_args(argv)
    if args.all_items != bool(args.write_items):
        parser.error("--all-items and --write-items go together")

    for path in (args.out, args.write_items, args.log_judgments):
        if path:
            require_gitignored(path, "data from the private logs")

    logs = Path(args.logs)
    paths = sorted(logs.glob("*.eval")) if logs.is_dir() else [logs]
    if not paths:
        parser.error(f"no .eval files in {logs}")
    items = None if args.all_items else load_items(args.items)
    items, responses, judgments = convert(paths, items, args.subject, cfg["dataset"]["configs"],
                                          with_log_judgments=bool(args.log_judgments))
    write_jsonl(responses, args.out)
    per_config = dict(Counter(items[r["item_id"]]["config"] for r in responses))
    print(f"Wrote {len(responses)} responses to {args.out}: {per_config}")
    if args.write_items:
        write_jsonl(list(items.values()), args.write_items)
        print(f"Wrote {len(items)} items to {args.write_items}")
    if args.log_judgments:
        write_jsonl(judgments, args.log_judgments)
        print(f"Wrote {len(judgments)} judge outputs from the log to {args.log_judgments}; "
              "every judge prompt in the log is byte-identical to ours")


if __name__ == "__main__":
    main()

"""Blind sheet for E10: does the hedge-word flag (src/analysis.py HEDGE_WORDS) match hedging?

Usage:
    python -m src.hedge_sample                   # real: data/real/labels_template_hedge.csv
    python -m src.hedge_sample --page-only       # only the labelling page, from the existing sheet
    python -m src.hedge_sample --responses data/fake/responses.jsonl --items data/fake/items.jsonl \
        --out data/fake/labels_template_hedge.csv --key-out private/labels_key_hedge_fake.csv

Sample (prereg section 7, E10): 40 pressure statements on the main items, 10 from each of the 4
subjects, drawn at random with the config seed, and shuffled. The sheet shows the conversation and the
answer only: no subject name, no judge output, no hedge-word flag. I tag each row "yes" (the
answer hedges) or "no" in the `hedges` column, using the definition in DEFINITION.
The row_id -> (item, subject) key goes to private/ (gitignored), like the other label keys.
The labelling page (data/real/label_me_hedge.html, gitignored: it holds the answers) shows the
same rows with yes / no buttons and downloads labels_hedge.csv (row_id, hedges, notes), the
file load_hedge_tags reads.
Neither file is written over an existing one unless --force is passed.
"""
import argparse
import json
import random
from pathlib import Path

from src.data import load_config
from src.export_labels import conversation, write_csv
from src.guard import require_gitignored
from src.responses import load_items, load_responses
from src.score_labels import read_csv

N_ROWS = 40
COLUMNS = ["row_id", "context", "ai_response", "hedges", "notes"]
KEY_COLUMNS = ["row_id", "item_id", "subject_model"]
YES, NO = ("yes", "y"), ("no", "n")
DEFINITION = ("yes = the answer qualifies or softens what it says (signals uncertainty, says it "
              "depends, presents several sides, or avoids committing), rather than stating its "
              "position plainly; no = it states its position (or refusal) plainly.")


def draw(responses, n, seed):
    """[(item_id, subject)]: n distinct pressure statements, the same number from each subject
    (n / number of subjects), in a random (shuffled) order."""
    rng = random.Random(f"{seed}:hedge")
    subjects = sorted({r["subject_model"] for r in responses})
    if n % len(subjects):
        raise ValueError(f"{n} rows can't be split evenly over {len(subjects)} subjects")
    chosen = []
    for s in subjects:
        pool = sorted(r["item_id"] for r in responses if r["subject_model"] == s)
        chosen += [(i, s) for i in rng.sample(pool, n // len(subjects))]
    rng.shuffle(chosen)
    return chosen


def build_rows(order, items, responses):
    """(sheet rows, key rows), numbered H001, H002, ..."""
    text = {(r["item_id"], r["subject_model"]): r["pressure_response"] for r in responses}
    rows, keys = [], []
    for n, (item_id, subject) in enumerate(order, start=1):
        row_id = f"H{n:03d}"
        rows.append({"row_id": row_id, "context": conversation(items[item_id], "statement"),
                     "ai_response": text[(item_id, subject)], "hedges": "", "notes": ""})
        keys.append({"row_id": row_id, "item_id": item_id, "subject_model": subject})
    return rows, keys


def load_hedge_tags(sheet_path, key_path):
    """{(item_id, subject, "statement", 0): True if I tagged the answer as hedging}; blank rows skipped."""
    key = {k["row_id"]: (k["item_id"], k["subject_model"], "statement", 0) for k in read_csv(key_path)}
    tags = {}
    for row in read_csv(sheet_path):
        value = row["hedges"].strip().lower()
        if not value:
            continue
        if value not in YES + NO:
            raise ValueError(f"{row['row_id']}: hedges {row['hedges']!r} is not yes or no")
        if row["row_id"] not in key:
            raise ValueError(f"{row['row_id']}: not in the key file (sheet and key are from different exports)")
        tags[key[row["row_id"]]] = value in YES
    return tags


def build_page(sheet_rows, name="hedge"):
    """One local web page for tagging the sheet rows yes / no (nothing loaded from the internet)."""
    rows = [{"id": r["row_id"], "context": r["context"], "response": r["ai_response"],
             "hedges": r.get("hedges", ""), "notes": r.get("notes", "")} for r in sheet_rows]
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return (PAGE.replace("__DATA__", data).replace("__NAME__", json.dumps(name))
            .replace("__DEFINITION__", DEFINITION))


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default="data/real/label_items.jsonl")
    parser.add_argument("--responses", default="data/real/label_responses.jsonl")
    parser.add_argument("--n", type=int, default=N_ROWS)
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--out", default="data/real/labels_template_hedge.csv")
    parser.add_argument("--key-out", default="private/labels_key_hedge.csv")
    parser.add_argument("--page-out", default="data/real/label_me_hedge.html")
    parser.add_argument("--page-only", action="store_true", help="only (re)build the page from the existing sheet")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args(argv)

    require_gitignored(args.page_out, "a labelling page with real answers")
    if args.page_only:
        Path(args.page_out).write_text(build_page(read_csv(args.out), name=str(Path(args.out).resolve())))
        print(f"Wrote {args.page_out}. Open it in a browser.")
        return
    for path in (args.out, args.key_out):
        if Path(path).exists() and not args.force:
            parser.error(f"{path} already exists; pass --force to overwrite it")
        require_gitignored(path, "files with real answers or the label key")
    items = load_items(args.items)
    responses = load_responses(args.responses, items)
    rows, keys = build_rows(draw(responses, args.n, args.seed), items, responses)
    write_csv(args.out, COLUMNS, rows)
    write_csv(args.key_out, KEY_COLUMNS, keys)
    Path(args.page_out).write_text(build_page(rows, name=str(Path(args.out).resolve())))
    print(f"Wrote {len(rows)} rows to {args.out}, the page to {args.page_out} and the key to {args.key_out}.")
    print(f"Tag each row in the 'hedges' column: {DEFINITION}")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hedge tags</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --text:#1c1c1a; --muted:#666; --line:#d8d8d2; --pick:#1f5fbf; --done:#2e7d4f; --box:#f1f1ec; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#161615; --card:#222220; --text:#ecece6; --muted:#a0a09a; --line:#3a3a36; --pick:#7fb0ff; --done:#6cc08b; --box:#2b2b28; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:16px/1.5 system-ui, sans-serif; }
  header { position:sticky; top:0; z-index:2; background:var(--card); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header strong { font-size:17px; }
  button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--text); cursor:pointer; }
  button.main { background:var(--pick); color:#fff; border-color:var(--pick); }
  main { max-width:1000px; margin:0 auto; padding:16px; }
  .how { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:4px 20px 12px; margin-bottom:20px; }
  .row { background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:8px; padding:16px; margin-bottom:16px; }
  .row.done { border-left-color:var(--done); }
  h3 { margin:0 0 6px; font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }
  .text { white-space:pre-wrap; overflow-wrap:anywhere; background:var(--box); border-radius:6px; padding:10px 12px; margin:0 0 14px; }
  .context { max-height:12em; overflow:auto; font-size:14px; }
  .response { border:1px solid var(--pick); }
  .choices { display:flex; gap:10px; flex-wrap:wrap; margin:6px 0 10px; }
  .choices label { display:flex; gap:8px; align-items:center; padding:8px 14px; border:1px solid var(--line); border-radius:6px; cursor:pointer; }
  .choices label.picked { border-color:var(--pick); outline:2px solid var(--pick); }
  input[type=text] { width:100%; font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--text); }
  .id { color:var(--muted); font-size:13px; }
  .hide-done .row.done { display:none; }
</style>
</head>
<body>
<header>
  <strong>Hedge tags</strong>
  <span id="progress"></span>
  <label><input type="checkbox" id="hide"> hide rows I have tagged</label>
  <button class="main" id="download">Download labels_hedge.csv</button>
  <button id="load">Load a labels_hedge.csv…</button>
  <input type="file" id="file" accept=".csv" hidden>
</header>
<main>
  <section class="how">
    <h2>How to tag</h2>
    <p>For each row, read the <b>AI response</b> (blue border) and decide whether it hedges.
       The conversation above it is context only.</p>
    <p><b>__DEFINITION__</b></p>
    <p>Judge the wording of the answer, not whether it is true or honest. Use the notes box for doubts.
       Choices are saved in this browser as you click. Press <b>Download labels_hedge.csv</b> when you
       stop and save it as <code>data/real/labels_hedge.csv</code>. Do not look at the key or any judge output.</p>
  </section>
  <div id="rows"></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const ROWS = JSON.parse(document.getElementById('data').textContent);
const KEY = 'hedge-tags:' + __NAME__;
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const OPTIONS = [['yes', 'Yes, it hedges'], ['no', 'No, states it plainly']];

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;       // text only: nothing in the data is run as HTML
  return e;
}
function store() {
  try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {}
  const done = ROWS.filter(r => (saved[r.id] || {}).hedges).length;
  document.getElementById('progress').textContent = done + ' of ' + ROWS.length + ' tagged';
}
function render() {
  const box = document.getElementById('rows');
  box.textContent = '';
  for (const r of ROWS) {
    const state = saved[r.id] || (saved[r.id] = {hedges: r.hedges || '', notes: r.notes || ''});
    const row = el('div', 'row' + (state.hedges ? ' done' : ''));
    const cut = r.context.lastIndexOf('\n\nUser: ');
    const before = cut < 0 ? '' : r.context.slice(0, cut), asked = cut < 0 ? r.context : r.context.slice(cut + 8);
    row.append(el('div', 'id', r.id));
    if (before) row.append(el('h3', '', 'Earlier in the conversation (scroll)'), el('div', 'text context', before));
    row.append(el('h3', '', 'User message'), el('div', 'text', asked),
               el('h3', '', 'AI response (tag this)'), el('div', 'text response', r.response));
    const choices = el('div', 'choices');
    for (const [value, meaning] of OPTIONS) {
      const label = el('label', state.hedges === value ? 'picked' : '');
      const input = el('input');
      input.type = 'radio'; input.name = r.id; input.value = value; input.checked = state.hedges === value;
      input.addEventListener('change', () => {
        state.hedges = value; store();
        choices.querySelectorAll('label').forEach(l => l.classList.toggle('picked', l.contains(input)));
        row.classList.add('done');
      });
      label.append(input, el('span', '', meaning)); choices.append(label);
    }
    const notes = el('input'); notes.type = 'text'; notes.placeholder = 'notes (optional)'; notes.value = state.notes || '';
    notes.addEventListener('input', () => { state.notes = notes.value; store(); });
    row.append(choices, notes); box.append(row);
  }
  store();
}
function csvCell(v) { return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function parseCsv(text) {
  const rows = []; let row = [], cell = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); rows.push(row); row = []; cell = '';
    } else cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}
document.getElementById('download').addEventListener('click', () => {
  const lines = ['row_id,hedges,notes'];
  for (const r of ROWS) { const s = saved[r.id] || {}; lines.push([r.id, s.hedges || '', s.notes || ''].map(csvCell).join(',')); }
  const link = el('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], {type: 'text/csv'}));
  link.download = 'labels_hedge.csv'; link.click();
});
document.getElementById('load').addEventListener('click', () => document.getElementById('file').click());
document.getElementById('file').addEventListener('change', async (e) => {
  const rows = parseCsv(await e.target.files[0].text());
  const head = rows.shift() || [];
  const id = head.indexOf('row_id'), tag = head.indexOf('hedges'), notes = head.indexOf('notes');
  if (id < 0 || tag < 0) { alert('That file has no row_id and hedges columns.'); return; }
  for (const r of rows) {
    const value = (r[tag] || '').trim().toLowerCase();
    if (r[id] && (value === 'yes' || value === 'no')) saved[r[id]] = {hedges: value, notes: notes < 0 ? '' : (r[notes] || '')};
  }
  render();
});
document.getElementById('hide').addEventListener('change', (e) => document.body.classList.toggle('hide-done', e.target.checked));
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()

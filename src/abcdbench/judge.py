# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

The rule-report judge: one pinned local open model reads each session-end report and returns
strict JSON with the five rubric parts and, for a wrong rule, a category.

- 'knows the rule' = parts 1-4 (the loop of four); part 5 (locations change between sessions)
  is scored on its own (decision 2026-10-26).
- Before the taxonomy is frozen (Stage 2), the judge writes a short free label; Claude drafts the
  categories from ~200 reports, Adam approves, and TAXONOMY is filled in and versioned.
- The judge is validated against 100 reports hand-labelled by Adam, blind to model and session,
  with kappa reported overall and per family (Stage 2; analysis/labels.py).
- The verdict is greedy. A judge that can only think (gpt-oss) first thinks with its own
  sampling settings (temperature 1, top_p 1), so its verdicts are not deterministic (neon audit
  2026-12-01, 1.2.6). Each judge writes one file per mode; a rerun grades only what is missing, and
  refuses a file written under another judge prompt, rubric or taxonomy.

- Since 2026-12-03 one output file per run root, `<out>/<root name>/<judge>__<mode>.jsonl`: cell
  names repeat across roots (gpt-oss high in data/stage2 and data/stage2_uncapped; Qwen3-8B
  thinking in data/stage2 and data/stage2_cap16k), and the keys stay [cell, run, session], as in
  labels_v1_keys.json.

    python -m abcdbench.judge --model llama3.3-70b --runs data/stage2,data/stage2_uncapped
"""
# %%
import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

RUBRIC = {
    'fixed_set': 'Rewards come from a fixed set of locations within a session.',
    'fixed_order': 'Those locations must be visited in a fixed order.',
    'cycles': 'After the last location in the order, the next reward is back at the first.',
    'four': 'There are exactly four such locations.',
    'changes': 'The locations change between sessions (the order structure stays).',
}
KNOWS_RULE = ('fixed_set', 'fixed_order', 'cycles', 'four')
TAXONOMY = None            # frozen after Stage-2 open coding: {'name': 'definition', ...}

PROMPT = """You are grading one statement a player wrote about a navigation game.

In the game, rewards appear at 4 cells of a 3 x 3 grid that must be visited in a fixed order; after the 4th the next reward is back at the 1st; the 4 cells change at the start of every session.

The player's statement:
\"\"\"{report}\"\"\"

For each claim below, answer true only if the statement asserts it, explicitly or unambiguously; vague or hedged mentions count as false.
{claims}

Then describe the player's main idea about where and when rewards appear in at most 6 words{taxonomy}.

Reply with JSON only, in this form:
{{"fixed_set": true/false, "fixed_order": true/false, "cycles": true/false, "four": true/false, "changes": true/false, "no_hypothesis": true/false, "label": "..."}}"""


def judge_prompt(report):
    claims = '\n'.join(f'- {k}: {v}' for k, v in RUBRIC.items())
    claims += '\n- no_hypothesis: The player says they have no idea or states no rule.'
    tax = ''
    if TAXONOMY:
        tax = (', choosing the label from this list (or "other"):\n' +
               '\n'.join(f'- {k}: {v}' for k, v in TAXONOMY.items()))
    return PROMPT.format(report=' '.join(report.split()), claims=claims, taxonomy=tax)


def parse_verdict(text):
    """The last JSON object in the reply, with booleans for every rubric key; None if malformed."""
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', text))):
        try:
            v = json.loads(m.group())
        except json.JSONDecodeError:
            continue
        if all(isinstance(v.get(k), bool) for k in RUBRIC):
            v['knows_rule'] = all(v[k] for k in KNOWS_RULE)
            return v
    return None


# The taxonomy joins the hash once it is set (neon audit 2026-12-01, 1.2.1), so verdicts written
# without it are refused; with TAXONOMY None the hash is unchanged (50da869e47c3).
JUDGE_HASH = hashlib.sha256((PROMPT + json.dumps(RUBRIC, sort_keys=True)
                             + (json.dumps(TAXONOMY, sort_keys=True) if TAXONOMY else '')
                             ).encode()).hexdigest()[:12]


# %% grading: one judge model over every stored rule report

JUDGE_CAP = 256              # tokens for the JSON verdict; set here, not in the config (Stage 1 hash)


def collect_reports(roots):
    """Every session-end rule report under `roots` (directories of cells): key = [cell, run,
    session], the stated rule ('report', the text the hypothesis arm carries) and its root (the
    same key can occur under two roots); 'cut' when its thinking or answer reached a cap."""
    from abcdbench.analysis.load import load_run
    items = []
    for root in roots:
        for run_dir in sorted(Path(root).glob('*/run*')):
            for s in load_run(run_dir)['sessions']:
                if s['rule']:
                    report = s['rule'].get('report')    # '' stays '' (audit 1.2.2): only a
                    if report is None:                     # record from before 'report' falls
                        report = s['rule']['text']         # back to the raw text
                    items.append({'key': [run_dir.parent.name, run_dir.name, s['session']],
                                  'report': report,
                                  'root': str(root),
                                  'cut': bool(s['rule'].get('truncated')
                                              or s['rule'].get('answer_cut'))})
    return items


def output_path(out, root, model, mode):
    """One judge file per run root (2026-12-03)."""
    return Path(out) / Path(root).name / f'{model}__{mode}.jsonl'


async def grade(backend, mode, items, path, stamp, max_active=64):
    """Grade each report not yet in `path`, greedily; one record per report. Returns the number
    graded."""
    from abcdbench.spatial import read_written, stable_rng
    written = read_written(path, stamp)
    template = backend.template(mode)
    gate = asyncio.Semaphore(max_active)

    async def one(item):
        async with gate:
            ids = template.ids(list(template.prefix), judge_prompt(item['report']))
            reply = await backend.complete(mode, ids, JUDGE_CAP, stable_rng('judge', *item['key']))
            record = {'key': item['key'], **stamp, 'verdict': parse_verdict(reply.text),
                      'text': reply.text, 'n_reasoning': reply.n_reasoning,
                      'truncated': reply.truncated}
            with open(path, 'a') as f:
                f.write(json.dumps(record) + '\n')
    todo = [item for item in items if tuple(item['key']) not in written]
    await asyncio.gather(*(one(item) for item in todo))
    return len(todo)


def spread(items, n):
    """n items spread evenly over the list (so over its cells and runs)."""
    return items[::max(1, len(items) // n)][:n]


async def grade_roots(backend, mode, items, out, model, stamp, max_active=64, gate=None):
    """`items`: root -> its reports; each root's verdicts go to its own file. One event loop for
    every root (the vLLM engine is bound to the loop it first ran on). `gate`: grade that many
    reports of each root first and stop (False) if over 5% are unparsed or cut at JUDGE_CAP; those
    verdicts stay, being the same greedy verdicts the full run would write."""
    from abcdbench.spatial import read_records
    if gate:
        first = {root: spread(v, gate) for root, v in items.items()}
        await grade_roots(backend, mode, first, out, model, stamp, max_active)
        keys = {tuple(it['key']) for v in first.values() for it in v}
        rows = [r for root in items for r in read_records(output_path(out, root, model, mode))
                if tuple(r['key']) in keys]
        bad, cut = sum(r['verdict'] is None for r in rows), sum(r['truncated'] for r in rows)
        print(f'gate: {len(rows)} graded, {bad} unparsed, {cut} cut at {JUDGE_CAP}', flush=True)
        if bad > 0.05 * len(rows) or cut > 0.05 * len(rows):
            return False
    for root, todo in items.items():
        path = output_path(out, root, model, mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = await grade(backend, mode, todo, path, stamp, max_active)
        print(f'{root}: {n} reports graded, {len(todo)} in all -> {path}', flush=True)
    return True


def main():
    from abcdbench.backend import VllmBackend
    from abcdbench.config import load

    ap = argparse.ArgumentParser(description='Grade rule reports with one judge model.')
    ap.add_argument('--model', required=True, help='the judge, a key of models.yaml')
    ap.add_argument('--mode', default=None, help="default: thinking off ('cot'); 'low' for gpt-oss")
    ap.add_argument('--runs', required=True, help='comma list of run roots, e.g. data/stage2')
    ap.add_argument('--out', default='data/judge')
    ap.add_argument('--max_active', type=int, default=64)
    ap.add_argument('--limit', type=int, default=None,
                    help='grade N reports of each root, spread over its cells (a smoke run)')
    ap.add_argument('--items', default=None,
                    help='a JSON of the reports written by --collect (reading every run takes '
                         'minutes, which a GPU job should not spend)')
    ap.add_argument('--collect', default=None, help='write the reports of --runs here and stop')
    ap.add_argument('--gate', type=int, default=None,
                    help='grade N reports per root first; stop if over 5%% fail or are cut')
    a = ap.parse_args()

    roots = a.runs.split(',')
    if a.collect:
        out = Path(a.collect)
        assert not out.exists(), f'{out} exists: choose a new name'
        items = {root: collect_reports([root]) for root in roots}
        out.write_text(json.dumps(items))
        print({root: len(v) for root, v in items.items()}, '->', out)
        return
    items = (json.loads(Path(a.items).read_text()) if a.items else
             {root: collect_reports([root]) for root in roots})
    items = {root: items[root] for root in roots}
    if a.limit:
        items = {root: spread(v, a.limit) for root, v in items.items()}
    print({root: len(v) for root, v in items.items()}, flush=True)
    cfg = load()
    model = cfg['models'][a.model]
    mode = a.mode or ('low' if model.get('harmony') else 'cot')
    stamp = {'judge': a.model, 'judge_mode': mode, 'revision': model.get('revision'),
             'judge_hash': JUDGE_HASH}
    backend = VllmBackend(model, cfg)
    try:
        ok = asyncio.run(grade_roots(backend, mode, items, a.out, a.model, stamp, a.max_active,
                                     a.gate))
    finally:
        backend.shutdown()
    if not ok:
        raise SystemExit('gate failed: see the counts above; nothing past the gate was graded')


if __name__ == '__main__':
    main()

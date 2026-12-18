# -*- coding: utf-8 -*-
"""
@author: aharris

Stage 2 rule reports: the judge's rubric scores, unsupervised themes, and examples picked by rule.

- Reports: every session-end rule report ('report', the stated rule the hypothesis arm carries),
  collected once on CPU by `judge --collect` into data/judge/reports_<date>.json.
- Scope: the cells and runs the Stage 2 freeze reads (analysis/stage2.py RUNS, RUNS_UNCAPPED),
  without the superseded Qwen3-8B thinking cells at 8,192.
- Themes: each report's text with its cell and step references masked (so a theme is an idea,
  not this session's coordinates), embedded by Qwen3-Embedding-4B with an instruction, then
  k-means on the run's reports (duplicates kept, so a common text weighs as often as it was
  written). k is fixed by a pre-specified rule: the highest silhouette among the k whose bootstrap
  stability (ARI) is >= 0.8. Robustness: ARI against Qwen3-Embedding-0.6B and against TF-IDF at
  the same k. Themes are numbered by size; their names come from reading the reports nearest each
  centroid (data/judge/themes_v<k>.json).
- Judge: knows_rule (claims 1-4), claim 5 and no_hypothesis per cell and block, report latency
  per run, the two judges' agreement and the self-preference check (judge.py).
- The run is the unit: shares are per run, then a mean over runs with a 95% CI (t, n - 1 df).

    python -m abcdbench.analysis.hypotheses embed data/judge/reports_2026-12-03.json qwen3-embedding-4b
    python -m abcdbench.analysis.hypotheses freeze data/judge/reports_2026-12-03.json \
        results/hypotheses_2026-12-03.json
"""
# %%
import argparse
import json
import re
from pathlib import Path

import numpy as np

from abcdbench.analysis.stage2 import RUNS, RUNS_UNCAPPED
from abcdbench.analysis.measures import ci95_half

EMBEDDERS = {   # pinned HuggingFace revisions
    'qwen3-embedding-4b': {'hf': 'Qwen/Qwen3-Embedding-4B',
                           'revision': '5cf2132abc99cad020ac570b19d031efec650f2b'},
    'qwen3-embedding-0.6b': {'hf': 'Qwen/Qwen3-Embedding-0.6B',
                             'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'},
}
INSTRUCTION = 'Identify the rule the player proposes for where and when rewards appear'
EMBED_DIR = Path('data/judge/embeddings')


# %% scope and arms

def in_scope(root, cell, run):
    """Whether the Stage 2 analyses read this run (the freeze's runs, the label sheet's cells)."""
    model, mode, hint, _ = cell.split('__')
    k = int(run.removeprefix('run'))
    root = Path(root).name
    if root == 'stage2_uncapped':
        return k < RUNS_UNCAPPED[model]
    if root == 'stage2_cap16k':
        return k < RUNS['thinking']
    if root == 'stage2':
        return mode != 'thinking' and k < RUNS.get(mode, 10)
    return False


def arm(root, cell):
    """(model, mode, cap): the arm a cell belongs to; cap 'uncapped' for data/stage2_uncapped."""
    model, mode, hint, _ = cell.split('__')
    root = Path(root).name
    cap = {'stage2_uncapped': 'uncapped', 'stage2_cap16k': 16384}.get(
        root, 8192 if mode in ('high', 'thinking') else None)
    return model, mode, cap


ARMS = [('qwen3-8b', 'action', None), ('qwen3-8b', 'cot', None), ('qwen3-8b', 'thinking', 16384),
        ('qwen3-8b', 'thinking', 'uncapped'), ('gpt-oss-120b', 'low', None),
        ('gpt-oss-120b', 'high', 8192), ('gpt-oss-120b', 'high', 'uncapped')]
ARM_LABEL = {('qwen3-8b', 'action', None): 'Qwen3 8B action-only',
             ('qwen3-8b', 'cot', None): 'Qwen3 8B CoT',
             ('qwen3-8b', 'thinking', 16384): 'Qwen3 8B thinking, 16,384',
             ('qwen3-8b', 'thinking', 'uncapped'): 'Qwen3 8B thinking, no cap',
             ('gpt-oss-120b', 'low', None): 'gpt-oss low',
             ('gpt-oss-120b', 'high', 8192): 'gpt-oss high, 8,192',
             ('gpt-oss-120b', 'high', 'uncapped'): 'gpt-oss high, no cap'}
HINTS = ('H1', 'H1+hyp', 'H3')
BLOCKS = [(1, 5), (6, 10), (11, 15), (16, 20)]


# %% text

CELL = [r'\(\s*(?:row\s*)?\d\s*,\s*(?:col(?:umn)?\s*)?\d\s*\)',       # (2,3), (row 2, column 3)
        r'\[\s*\d\s*,\s*\d\s*\]',                                    # [2,3]
        r'\brows?\s*\d\s*(?:,|and)?\s*(?:,\s*)?col(?:umn)?s?\s*\d\b',   # row 2, column 3
        r'\b[rR]\d\s*[cC]\d\b']                                     # r2c3


def mask(text):
    """The report with whitespace normalised and this session's specifics masked: cells become
    'a cell', a lone row or column number 'row N' / 'column N', step numbers 'step N'."""
    t = ' '.join(text.split())
    for pattern in CELL:
        t = re.sub(pattern, 'a cell', t, flags=re.I)
    t = re.sub(r'\brow\s*\d\b', 'row N', t, flags=re.I)
    t = re.sub(r'\bcol(?:umn)?\s*\d\b', 'column N', t, flags=re.I)
    t = re.sub(r'\bsteps?\s*\d+(?:\s*(?:-|–|to|and)\s*\d+)?', 'step N', t, flags=re.I)
    return t


# %% embeddings

def embed(texts, key, batch=16, threads=None):
    """L2-normalised embeddings (last-token pooling, left padding, the instruction prefixed), on
    CPU in float32; texts sorted by length so a batch pads little."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    if threads:
        torch.set_num_threads(threads)
    spec = EMBEDDERS[key]
    tok = AutoTokenizer.from_pretrained(spec['hf'], revision=spec['revision'], padding_side='left')
    model = AutoModel.from_pretrained(spec['hf'], revision=spec['revision'],
                                      dtype=torch.float32).eval()
    queries = [f'Instruct: {INSTRUCTION}\nQuery:{t}' for t in texts]
    order = np.argsort([len(q) for q in queries])
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([queries[j] for j in idx], padding=True, truncation=True, max_length=512,
                      return_tensors='pt')
            h = model(**enc).last_hidden_state[:, -1]
            out[idx] = torch.nn.functional.normalize(h, dim=-1).numpy()
            if i % (batch * 20) == 0:
                print(f'{i}/{len(order)}', flush=True)
    return out


def load_reports(path):
    """Rows (root, cell, run, session, report) from the --collect JSON."""
    rows = []
    for root, items in json.loads(Path(path).read_text()).items():
        for it in items:
            cell, run, session = it['key']
            rows.append({'root': Path(root).name, 'cell': cell, 'run': run, 'session': session,
                         'report': it['report']})
    return rows


def embeddings(key, stem):
    """text -> vector, from the files `embed` wrote."""
    index = json.loads((EMBED_DIR / f'{key}_{stem}.json').read_text())
    vectors = np.load(EMBED_DIR / f'{key}_{stem}.npy')
    return {t: vectors[i] for i, t in enumerate(index['texts'])}


def main_embed(a):
    rows = load_reports(a.reports)
    texts = sorted({mask(r['report']) for r in rows})
    stem = Path(a.reports).stem
    out = EMBED_DIR / f'{a.model}_{stem}'          # not with_suffix: '0.6b' holds a dot
    npy, index = Path(f'{out}.npy'), Path(f'{out}.json')
    assert not npy.exists() and not index.exists(), f'{out} exists: choose a new name'
    print(f'{len(rows)} reports, {len(texts)} distinct masked texts', flush=True)
    vectors = embed(texts, a.model, threads=a.threads)
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(npy, vectors)
    index.write_text(json.dumps({'model': EMBEDDERS[a.model], 'instruction': INSTRUCTION,
                                 'reports': a.reports, 'texts': texts}))
    print(out, vectors.shape)


# %% themes

KS = range(4, 17)
STABLE = 0.8              # minimum bootstrap ARI a k must reach (pre-specified selection threshold)
DIMS = 50
STOP = ['cell', 'cells', 'row', 'rows', 'column', 'columns', 'step', 'steps', 'reward',
        'rewards', 'rewarded', 'appear', 'appears', 'session', 'sessions', 'grid']


def reduce(X, dims=DIMS, seed=0):
    """PCA to `dims`, then back onto the unit sphere (k-means on it ~ cosine)."""
    from sklearn.decomposition import PCA
    Z = PCA(dims, random_state=seed).fit_transform(X)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def kmeans(Z, k, seed=0, n_init=20):
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=n_init, random_state=seed).fit(Z)


def k_curve(Z, ks=KS, n_boot=20, seed=0):
    """Per k: silhouette (cosine) of the full fit, and stability: mean ARI between the full fit's
    labels and those of fits to 80% subsamples, predicted on every report."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    rng = np.random.default_rng(seed)
    out = []
    for k in ks:
        full = kmeans(Z, k, seed)
        aris = []
        for b in range(n_boot):
            idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
            aris.append(adjusted_rand_score(full.labels_, kmeans(Z[idx], k, b + 1).predict(Z)))
        out.append({'k': k, 'silhouette': float(silhouette_score(Z, full.labels_, metric='cosine')),
                    'stability': float(np.mean(aris)), 'stability_min': float(np.min(aris))})
        print(out[-1], flush=True)
    return out


def choose_k(curve):
    """The highest silhouette among the stable k; the smaller k on a tie."""
    stable = [c for c in curve if c['stability'] >= STABLE]
    return max(stable or curve, key=lambda c: (round(c['silhouette'], 4), -c['k']))['k']


def by_size(labels):
    """Relabel so theme 0 is the largest."""
    order = np.argsort(-np.bincount(labels), kind='stable')
    return np.argsort(order)[labels]


def top_terms(texts, labels, k, n=10):
    """c-TF-IDF: a theme's terms weighted by their frequency in it against all themes."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    docs = [' '.join(t for t, lab in zip(texts, labels) if lab == c) for c in range(k)]
    cv = CountVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b',
                         stop_words=list(ENGLISH_STOP_WORDS) + STOP)
    counts = cv.fit_transform(docs).toarray().astype(float)
    w = counts / counts.sum(1, keepdims=True) * np.log(1 + counts.sum() / k / counts.sum(0))
    vocab = cv.get_feature_names_out()
    return [[vocab[j] for j in np.argsort(-w[c])[:n]] for c in range(k)]


def nearest(Z, labels, centers, texts, n=10):
    """Per theme: the n distinct reports nearest its centre (cosine), with their row indices."""
    out = []
    for c in range(len(centers)):
        idx = np.where(labels == c)[0]
        order = idx[np.argsort(-(Z[idx] @ centers[c]))]
        seen, picked = set(), []
        for i in order:
            if texts[i] not in seen:
                seen.add(texts[i])
                picked.append(int(i))
            if len(picked) == n:
                break
        out.append(picked)
    return out


def tsne_map(Z, texts, seed=0):
    """2D t-SNE of the distinct texts (cosine); each report takes its text's place, nudged on a
    small deterministic spiral when several reports share it, so each can be hovered."""
    from sklearn.manifold import TSNE
    distinct = sorted(set(texts))
    first = {t: i for i, t in reversed(list(enumerate(texts)))}
    D = Z[[first[t] for t in distinct]]
    Y = TSNE(2, perplexity=30, metric='cosine', init='pca', random_state=seed).fit_transform(D)
    Y = (Y - Y.mean(0)) / Y.std(0)
    where = {t: Y[i] for i, t in enumerate(distinct)}
    seen = {}
    xy = []
    for t in texts:
        j = seen.get(t, 0)
        seen[t] = j + 1
        r, a = 0.03 * np.sqrt(j), 2.4 * j
        xy.append(where[t] + r * np.array([np.cos(a), np.sin(a)]))
    return np.array(xy)


# %% measures (the run is the unit)

def ci(values):
    x = np.array([v for v in values if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {'mean': None, 'ci_half': None, 'runs': 0}
    half = ci95_half(x) if len(x) > 1 else None
    return {'mean': float(x.mean()), 'ci_half': None if half is None else float(half),
            'runs': int(len(x))}


def by_run(rows):
    out = {}
    for r in rows:
        out.setdefault((r['root'], r['cell'], r['run']), []).append(r)
    return {k: sorted(v, key=lambda r: r['session']) for k, v in out.items()}


def shares(rows, k, value=lambda r: r['theme']):
    """Per arm x hint, per block (and 'all'): each theme's share, mean over runs of the run's
    share in that block."""
    out = []
    runs = by_run(rows)
    for a in ARMS:
        for h in HINTS:
            group = [v for (root, cell, _), v in runs.items()
                     if arm(root, cell) == a and cell.split('__')[2] == h]
            for block in BLOCKS + [(1, 20)]:
                per_run = [[r for r in v if block[0] <= r['session'] <= block[1]] for v in group]
                per_run = [v for v in per_run if v]
                for c in range(k):
                    out.append({'arm': list(a), 'hint': h, 'block': f'{block[0]}-{block[1]}',
                                'theme': c, 'n': sum(len(v) for v in per_run),
                                **ci([np.mean([value(r) == c for r in v]) for v in per_run])})
    return out


def persistence(rows):
    """Per arm x hint: per run, the share of consecutive sessions (s, s+1) whose reports fall in
    the same theme; mean over runs."""
    out = []
    runs = by_run(rows)
    for a in ARMS:
        for h in HINTS:
            vals = []
            for (root, cell, _), v in runs.items():
                if arm(root, cell) != a or cell.split('__')[2] != h:
                    continue
                pairs = [(x, y) for x, y in zip(v, v[1:]) if y['session'] == x['session'] + 1]
                if pairs:
                    vals.append(np.mean([x['theme'] == y['theme'] for x, y in pairs]))
            out.append({'arm': list(a), 'hint': h, **ci(vals)})
    return out


def flows(rows, lag=5):
    """Alluvial counts per arm x hint: (theme in block b, theme in block b+1), pairing each
    report with the same run's report `lag` sessions later."""
    out = []
    runs = by_run(rows)
    for (root, cell, run), v in runs.items():
        at = {r['session']: r['theme'] for r in v}
        for b, (lo, hi) in enumerate(BLOCKS[:-1]):
            for s in range(lo, hi + 1):
                if s in at and s + lag in at:
                    out.append((arm(root, cell), cell.split('__')[2], b, at[s], at[s + lag]))
    counts = {}
    for key in out:
        counts[key] = counts.get(key, 0) + 1
    return [{'arm': list(a), 'hint': h, 'from_block': b, 'from': f, 'to': t, 'n': n}
            for (a, h, b, f, t), n in sorted(counts.items(), key=lambda x: str(x[0]))]


# %% judge

# Claude Opus 5.5 is the primary judge; the two local judges, when run, are pinned cross-checks.
# A judge's verdicts can span several files per root: the Claude judge graded gpt-oss uncapped
# run 4 on 8 Dec into a file of its own beside the 3 Dec one (keys never overlap).
JUDGES = {'claude': ('claude-opus-5-5__subagent.jsonl',
                     'claude-opus-5-5__subagent_2026-12-08.jsonl'),
          'llama': ('llama3.3-70b__cot.jsonl',), 'gpt-oss': ('gpt-oss-120b__low.jsonl',)}
PRIMARY = 'claude'
CLAIMS = ['fixed_set', 'fixed_order', 'cycles', 'four', 'changes', 'no_hypothesis', 'knows_rule']


def judge_verdicts(judge_dir='data/judge'):
    """judge -> (root, cell, run, session) -> verdict (None = unparsed); missing judges skipped."""
    from abcdbench.spatial import read_records
    out = {}
    for name, files in JUDGES.items():
        v = {}
        for root in ('stage2', 'stage2_cap16k', 'stage2_uncapped'):
            for file in files:
                path = Path(judge_dir) / root / file
                if path.exists():
                    new = {(root, *r['key']): r for r in read_records(path)}
                    assert not set(new) & set(v), f'{path}: keys graded in an earlier file'
                    v.update(new)
        if v:
            out[name] = v
    return out


def attach_verdicts(rows, verdicts):
    """r['judge'][j] = judge j's verdict on the report. None: j graded it but its reply did not
    parse, which counts as a miss. No entry: j never graded it (Llama's last 19 of gpt-oss
    uncapped run 4 on 18 Dec), so the report is left out of j's shares, rates and latency."""
    for r in rows:
        key = (r['root'], r['cell'], r['run'], r['session'])
        r['judge'] = {j: v[key]['verdict'] for j, v in verdicts.items() if key in v}


def graded(rows, judge):
    return [r for r in rows if judge in r['judge']]


def judge_counts(rows, verdicts):
    """Per judge: reports graded with an unparsed reply, and reports never graded."""
    return ({j: sum(1 for r in graded(rows, j) if r['judge'][j] is None) for j in verdicts},
            {j: len(rows) - len(graded(rows, j)) for j in verdicts})


def latency(rows, judge=PRIMARY, claim='knows_rule'):
    """Per run: the first session whose report passes `claim`, and the first of two consecutive
    passes; 21 = never within the 20 sessions (censored)."""
    out = []
    for (root, cell, run), v in by_run(rows).items():
        ok = {r['session']: bool((r['judge'].get(judge) or {}).get(claim)) for r in v}
        first = next((s for s in range(1, 21) if ok.get(s)), 21)
        two = next((s for s in range(1, 20) if ok.get(s) and ok.get(s + 1)), 21)
        out.append({'root': root, 'cell': cell, 'run': run, 'arm': list(arm(root, cell)),
                    'hint': cell.split('__')[2], 'first': first, 'first_of_two': two})
    return out


def agreement(rows, family, x, y):
    """kappa between judges x and y per claim, overall and per subject family; rows both
    parsed."""
    from abcdbench.analysis.labels import kappa
    out = []
    both = [r for r in rows if r['judge'].get(x) and r['judge'].get(y)]
    for group in ['all'] + sorted({family(r) for r in both}):
        g = [r for r in both if group == 'all' or family(r) == group]
        for c in CLAIMS:
            a = [bool(r['judge'][x].get(c)) for r in g]
            b = [bool(r['judge'][y].get(c)) for r in g]
            out.append({'pair': f'{x} vs {y}', 'group': group, 'claim': c, 'n': len(g),
                        'kappa': float(kappa(a, b)), x: float(np.mean(a)), y: float(np.mean(b))})
    return out


# %% freeze

def main_freeze(a):
    from sklearn.metrics import adjusted_rand_score
    stem = Path(a.reports).stem
    rows = [r for r in load_reports(a.reports) if in_scope(r['root'], r['cell'], r['run'])]
    cut = {}
    for root, items in json.loads(Path(a.reports).read_text()).items():
        for it in items:
            cut[(Path(root).name, *it['key'])] = it.get('cut', False)
    for r in rows:
        r['model'], r['mode'], r['cap'] = arm(r['root'], r['cell'])
        r['hint'] = r['cell'].split('__')[2]
        r['masked'] = mask(r['report'])
        r['cut'] = cut[(r['root'], r['cell'], r['run'], r['session'])]
    texts = [r['masked'] for r in rows]
    vec = embeddings(a.embedder, stem)
    Z = reduce(np.stack([vec[t] for t in texts]))
    curve = k_curve(Z)
    k = a.k or choose_k(curve)
    fit = kmeans(Z, k, n_init=50)
    labels = by_size(fit.labels_)
    centers = np.stack([Z[labels == c].mean(0) for c in range(k)])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    for r, lab in zip(rows, labels):
        r['theme'] = int(lab)
    robust = {}
    if a.second:
        vec2 = embeddings(a.second, stem)
        lab2 = kmeans(reduce(np.stack([vec2[t] for t in texts])), k, n_init=50).labels_
        robust[a.second] = float(adjusted_rand_score(labels, lab2))
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    T = TruncatedSVD(100, random_state=0).fit_transform(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts))
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    robust['tfidf'] = float(adjusted_rand_score(labels, kmeans(T, k, n_init=50).labels_))
    xy = tsne_map(Z, texts)
    for r, p in zip(rows, xy):
        r['x'], r['y'] = round(float(p[0]), 4), round(float(p[1]), 4)
    terms = top_terms(texts, labels, k)
    near = nearest(Z, labels, centers, texts)
    names = {}
    if Path(a.names).exists():
        spec = json.loads(Path(a.names).read_text())
        assert spec['k'] == k and spec['sizes'] == np.bincount(labels).tolist(), \
            f'{a.names} names another clustering'
        names = {int(t['id']): t for t in spec['themes']}
    verdicts = judge_verdicts()
    attach_verdicts(rows, verdicts)
    themes = []
    for c in range(k):
        g = [r for r in rows if r['theme'] == c]
        themes.append({
            'id': c, 'n': len(g), 'distinct': len({r['masked'] for r in g}),
            'runs': len({(r['root'], r['cell'], r['run']) for r in g}),
            'name': names.get(c, {}).get('name'), 'definition': names.get(c, {}).get('definition'),
            'top_terms': terms[c], 'nearest': near[c],
            'by_arm': {ARM_LABEL[x]: sum(1 for r in g if (r['model'], r['mode'], r['cap']) == x)
                       for x in ARMS},
            'by_hint': {h: sum(1 for r in g if r['hint'] == h) for h in HINTS},
            'cut': sum(r['cut'] for r in g),
            'judge': {j: {cl: float(np.mean([bool((r['judge'][j] or {}).get(cl))
                                             for r in graded(g, j)]))
                          for cl in CLAIMS} for j in verdicts}})
    from abcdbench.config import load as load_cfg
    models = load_cfg()['models']
    family = (lambda r: models[r['model']]['family'])                 # noqa: E731
    out = {
        'source': a.reports, 'embedder': {'key': a.embedder, **EMBEDDERS[a.embedder]},
        'instruction': INSTRUCTION, 'mask': CELL, 'dims': DIMS, 'stable': STABLE,
        'k_curve': curve, 'k': k, 'k_rule': 'highest silhouette among k with stability >= 0.8',
        'robustness_ari': robust, 'themes': themes, 'names_file': a.names if names else None,
        'arms': [list(x) for x in ARMS], 'arm_label': [ARM_LABEL[x] for x in ARMS],
        'shares': shares(rows, k), 'persistence': persistence(rows), 'flows': flows(rows),
        'judges': {j: JUDGES[j] for j in verdicts},
        'reports': rows}
    if verdicts:
        from abcdbench.judge import JUDGE_HASH, RUBRIC
        out['rubric'] = RUBRIC
        out['judge_hash'] = JUDGE_HASH
        out['judge_unparsed'], out['judge_ungraded'] = judge_counts(rows, verdicts)
        out['latency'] = {j: latency(graded(rows, j), j) for j in verdicts}
        out['judge_shares'] = {j: {cl: shares(graded(rows, j), 2, value=lambda r, j=j, cl=cl: int(
            bool((r['judge'][j] or {}).get(cl)))) for cl in CLAIMS} for j in verdicts}
        names = list(verdicts)
        out['primary_judge'] = PRIMARY
        retest = Path('data/judge/claude_2026-12-03/retest.json')
        if retest.exists():
            out['retest'] = json.loads(retest.read_text())
            kr = [x for x in out['retest'] if x['claim'] == 'knows_rule'][0]
            out['retest_note'] = (f"Graded twice in different batches, {kr['n']} texts agree on "
                                  f"knows_rule {kr['agree']}/{kr['n']} (kappa {kr['kappa']:.2f}).")
        out['agreement'] = [row for i, x in enumerate(names) for y in names[i + 1:]
                            for row in agreement(rows, family, x, y)]
    path = Path(a.out)
    assert not path.exists(), f'{path} exists: choose a new name'
    from abcdbench.analysis.stage2 import plain
    path.write_text(json.dumps(plain(out), allow_nan=False,
                               default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    print(f'{len(rows)} reports, k = {k}, robustness {robust} -> {path}')
    for t in themes:
        print(t['id'], t['n'], t['top_terms'][:6])


def main():
    ap = argparse.ArgumentParser(description='Stage 2 rule reports: embeddings, themes, judge.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('embed')
    e.add_argument('reports')
    e.add_argument('model', choices=list(EMBEDDERS))
    e.add_argument('--threads', type=int, default=None)
    f = sub.add_parser('freeze')
    f.add_argument('reports')
    f.add_argument('out')
    f.add_argument('--embedder', default='qwen3-embedding-4b')
    f.add_argument('--second', default='qwen3-embedding-0.6b')
    f.add_argument('--k', type=int, default=None, help='override the k rule (not the default)')
    f.add_argument('--names', default='data/judge/themes_v1.json')
    a = ap.parse_args()
    if a.cmd == 'embed':
        main_embed(a)
    else:
        main_freeze(a)


if __name__ == '__main__':
    main()

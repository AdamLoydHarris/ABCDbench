"""Page parts generated from the hypotheses freeze (LOG 2026-12-03): the interactive map's data
(parts/theme_map.json), the theme cards (parts/theme_cards.html) and the judge agreement table
(parts/judge_table.html). Writes new files only (refuses to overwrite).

    PYTHONPATH=src python docs/progress/2026-12-03/make_parts.py results/hypotheses_2026-12-03.json \
        [out dir, default parts/; a scratch dir for test builds]
"""
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent / 'parts'
THEME = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
THEME_DARK = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef',
              '#eb6263']
LIGHT_TEXT = {1, 2, 3, 4}           # orange, aqua, yellow, magenta (and >8 grey): ink text
OTHER = '#c3c2b7'
ARM_SHORT = ['Qwen action', 'Qwen CoT', 'Qwen think 16k', 'Qwen think, no cap', 'gpt-oss low',
             'gpt-oss high 8k', 'gpt-oss high, no cap']
ARM_COLOR = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b', '#a3a29b', '#66655f', '#0b0b0b']
HINTS = ['H1', 'H1+hyp', 'H3']


OUT = HERE


def write(name, text):
    path = OUT / name
    assert not path.exists(), f'{path} exists: choose a new name'
    path.write_text(text)
    print(path, len(text))


def clip(t, n):
    t = ' '.join(t.split())
    return t if len(t) <= n else t[:n].rsplit(' ', 1)[0] + ' …'


def main(source):
    f = json.loads(Path(source).read_text())
    arms = [tuple(a) for a in f['arms']]
    k = f['k']
    rows = f['reports']
    texts, index = [], {}
    pts = []
    for r in rows:
        t = clip(r['report'], 600)
        if t not in index:
            index[t] = len(texts)
            texts.append(t)
        a = arms.index((r['model'], r['mode'], r['cap']))
        v = (r.get('judge') or {}).get(f.get('primary_judge', 'claude'))
        knows = None if v is None else int(bool(v.get('knows_rule')))
        pts.append([r['x'], r['y'], r['theme'], a, HINTS.index(r['hint']),
                    int(r['run'].removeprefix('run')), r['session'], knows, index[t]])
    themes = []
    for t in range(k):
        g = [p for p in pts if p[2] == t]
        xs, ys = sorted(p[0] for p in g), sorted(p[1] for p in g)
        th = f['themes'][t]
        themes.append({'name': th['name'] or f'theme {t + 1}', 'n': th['n'],
                       'x': xs[len(xs) // 2], 'y': ys[len(ys) // 2],
                       'color': THEME[t] if t < 8 else OTHER,
                       'color_dark': THEME_DARK[t] if t < 8 else OTHER,
                       'light_text': t in LIGHT_TEXT or t >= 8})
    data = {'arms': ARM_SHORT, 'hints': ['H1', 'H1 + hyp.', 'H3'],
            'family': ['qwen'] * 4 + ['oss'] * 3, 'themes': themes, 'points': pts,
            'texts': texts}
    write('theme_map.json', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))

    cards = []
    for t in range(k):
        th = f['themes'][t]
        total = sum(th['by_arm'].values())
        bar = ''.join(
            f'<span style="flex:{n};background:{c}" title="{html.escape(lab)}: {n}"></span>'
            for lab, c, n in zip(ARM_SHORT, ARM_COLOR, th['by_arm'].values()) if n)
        quotes = ''.join(f'<blockquote>{html.escape(clip(rows[i]["report"], 230))}'
                         f'<cite>{ARM_SHORT[arms.index((rows[i]["model"], rows[i]["mode"], rows[i]["cap"]))]}'
                         f' · {rows[i]["hint"]} · session {rows[i]["session"]}</cite></blockquote>'
                         for i in th['nearest'][:2])
        knows = th['judge'].get(f.get('primary_judge', 'claude'), {}).get('knows_rule')
        knows = '' if knows is None else f' · states the loop: {knows:.0%}'
        colour = THEME[t] if t < 8 else OTHER
        cards.append(
            f'<article class="tcard"><header><span class="tm-badge{" lt" if t in LIGHT_TEXT or t >= 8 else ""}" '
            f'style="background:{colour}">{t + 1}</span><h4>{html.escape(th["name"] or "")}</h4></header>'
            f'<p class="def">{html.escape(th.get("definition") or "")}</p>'
            f'<p class="stat">{th["n"]:,} reports · {th["runs"]} runs{knows}</p>'
            f'<div class="armbar" role="img" aria-label="reports by arm">{bar}</div>{quotes}</article>')
    legend = ''.join(f'<span><i style="background:{c}"></i>{html.escape(lab)}</span>'
                     for lab, c in zip(ARM_SHORT, ARM_COLOR))
    write('theme_cards.html', '<div class="tcards wide">' + ''.join(cards) +
          f'</div><p class="armlegend wide">{legend}</p>')

    if f.get('agreement'):
        name = {'claude': 'Claude', 'llama': 'Llama', 'gpt-oss': 'gpt-oss'}
        ag = [x for x in f['agreement'] if x['group'] == 'all']
        body = ''
        for x in ag:
            a, b = x['pair'].split(' vs ')
            body += (f'<tr><td>{name[a]} vs {name[b]}</td><td class="mono">{x["claim"]}</td>'
                     f'<td class="num">{x[a]:.2f}</td><td class="num">{x[b]:.2f}</td>'
                     f'<td class="num">{x["kappa"]:.2f}</td><td class="num">{x["n"]:,}</td></tr>')
        write('judge_table.html', '<div class="scroll"><table><thead><tr><th>Judges</th>'
              '<th>Claim</th><th class="num">first passes</th><th class="num">second passes</th>'
              '<th class="num">κ</th><th class="num">n</th></tr></thead><tbody>' + body +
              '</tbody></table></div>')


if __name__ == '__main__':
    if len(sys.argv) > 2:
        OUT = Path(sys.argv[2])
        OUT.mkdir(parents=True, exist_ok=True)
    main(sys.argv[1])

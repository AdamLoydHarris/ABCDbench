"""Themes recomputed with gpt-oss uncapped run 4 (Adam, 18 Dec: "Themes: recompute"): the
material for naming them, from the unnamed freeze of the 12-08 reports.

- Per new theme: n, distinct texts, runs, cut, top terms, make-up by arm and hint, the Claude
  judge's claim shares, and the 10 reports nearest its centre (as data/diag/themes_exemplars_
  2026-12-03.md, which a snippet wrote on 3 Dec).
- Crosswalk to the 3 Dec themes (results/hypotheses_2026-12-04.json, named by data/judge/
  themes_v1.json) on the 2,820 reports both freezes hold: ARI, and per new theme the share of
  its reports from each old theme and the share of that old theme it takes.
- Where run 4's 60 reports fall, by hint.

    python data/diag/themes_recompute_2026-12-18.py data/diag/hypotheses_unnamed_2026-12-18.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import adjusted_rand_score

NEW = sys.argv[1]
OLD = 'results/hypotheses_2026-12-04.json'
OUT_MD = Path('data/diag/themes_exemplars_2026-12-18.md')
OUT_JSON = Path('data/diag/themes_crosswalk_2026-12-18.json')
new, old = json.load(open(NEW)), json.load(open(OLD))
key = lambda r: (r['root'], r['cell'], r['run'], r['session'])      # noqa: E731
old_theme = {key(r): r['theme'] for r in old['reports']}
old_name = {t['id']: t['name'] for t in old['themes']}
shared = [r for r in new['reports'] if key(r) in old_theme]
added = [r for r in new['reports'] if key(r) not in old_theme]
assert len(shared) == len(old['reports']), (len(shared), len(old['reports']))
ari = adjusted_rand_score([old_theme[key(r)] for r in shared], [r['theme'] for r in shared])
old_n = Counter(old_theme.values())
lines = [f"# Themes recomputed 18 Dec, k = {new['k']} (rule: {new['k_rule']})", '',
         f"Source {new['source']}; {len(new['reports'])} reports ({len(added)} not in the 3 Dec "
         f"freeze); robustness {new['robustness_ari']}.", '',
         f"k curve: " + ', '.join(f"k {c['k']} sil {c['silhouette']:.3f} stab {c['stability']:.2f}"
                                  for c in new['k_curve']), '',
         f'ARI against the 3 Dec themes on the {len(shared)} shared reports: {ari:.3f}', '']
cross = []
for t in new['themes']:
    g = [r for r in shared if r['theme'] == t['id']]
    c = Counter(old_theme[key(r)] for r in g)
    rows = [{'old': o, 'old_name': old_name[o], 'n': n, 'share_of_new': n / len(g),
             'share_of_old': n / old_n[o]} for o, n in c.most_common()]
    r4 = Counter(r['hint'] for r in added if r['theme'] == t['id'])
    cross.append({'new': t['id'], 'n': t['n'], 'from_old': rows, 'run4_by_hint': dict(r4)})
    j = {k: round(v, 2) for k, v in t['judge'].get('claude', {}).items()}
    lines += [f"## New theme {t['id'] + 1}: n {t['n']}, {t['distinct']} distinct, {t['runs']} runs, "
              f"cut {t['cut']}",
              'from 3 Dec: ' + '; '.join(f"{x['old'] + 1} {x['old_name']!r} {x['n']} "
                                         f"({x['share_of_new']:.0%} of this, {x['share_of_old']:.0%} of that)"
                                         for x in rows[:4]),
              f"run 4 reports here: {dict(r4) or 'none'}",
              f"terms: {', '.join(t['top_terms'])}",
              f"by arm: {t['by_arm']}", f"by hint: {t['by_hint']}", f"judge claude: {j}"]
    for i in t['nearest']:
        r = new['reports'][i]
        lines.append(f"- [{r['model']} {r['mode']} {r['cap']} {r['hint']} {r['run']} s{r['session']}] "
                     f"{' '.join(r['report'].split())[:300]}")
    lines.append('')
lines += ['## Run 4 reports by new theme and hint', '']
for h in ('H1', 'H1+hyp', 'H3'):
    lines.append(f"- {h}: {dict(Counter(r['theme'] + 1 for r in added if r['hint'] == h))}")
assert not OUT_MD.exists() and not OUT_JSON.exists()
OUT_MD.write_text('\n'.join(lines) + '\n')
OUT_JSON.write_text(json.dumps({'source': NEW, 'old': OLD, 'ari_shared': ari,
                                'n_shared': len(shared), 'n_added': len(added),
                                'crosswalk': cross}, indent=1))
print(f'ARI vs 3 Dec on {len(shared)} shared reports: {ari:.3f}; k {new["k"]} (3 Dec {old["k"]})')
for x in cross:
    top = x['from_old'][0]
    print(f"new {x['new'] + 1:2d} n {x['n']:4d} <- old {top['old'] + 1:2d} {top['old_name'][:42]:42s} "
          f"{top['share_of_new']:.0%} of new, {top['share_of_old']:.0%} of old; run4 {x['run4_by_hint']}")
print('->', OUT_MD, OUT_JSON)

"""The 12-08 collect of rule reports (after gpt-oss high uncapped run 4 finished) against the 12-03
one: every report of 12-03 must be unchanged (text and cut flag); the only additions should be
run04 of the three gpt-oss uncapped cells (60 in all there, 41 of them already in the 12-03
collect, written while the run was going).

    python data/diag/judge_collect_compare_2026-12-08.py
"""
import json
from pathlib import Path

OLD, NEW = 'data/judge/reports_2026-12-03.json', 'data/judge/reports_2026-12-08.json'


def flat(path):
    out = {}
    for root, items in json.loads(Path(path).read_text()).items():
        for it in items:
            out[(Path(root).name, *it['key'])] = (it['report'], it.get('cut'))
    return out


old, new = flat(OLD), flat(NEW)
print({p: len(v) for p, v in ((OLD, old), (NEW, new))})
missing = sorted(set(old) - set(new))
changed = sorted(k for k in set(old) & set(new) if old[k] != new[k])
added = sorted(set(new) - set(old))
print('12-03 reports missing from 12-08:', len(missing), missing[:5])
print('12-03 reports changed:', len(changed), changed[:5])
print('added:', len(added), 'by (root, cell, run):',
      sorted({(k[0], k[1], k[2]): sum(a[:3] == k[:3] for a in added) for k in added}.items()))
run4 = [k for k in new if k[0] == 'stage2_uncapped' and k[2] == 'run04']
print('run04 reports in 12-08:', len(run4), '; in 12-03:',
      sum(k[0] == 'stage2_uncapped' and k[2] == 'run04' for k in old),
      '; cut:', sum(bool(new[k][1]) for k in run4))

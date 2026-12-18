"""ABCDbench GPU-hours from sacct (every attempt, --duplicates), since 26 Oct 2026, for the pages
(LOG 2026-12-03; rerun 18 Dec for the run-4 pages). A job is ABCDbench's when its working directory is this repo or its name starts
with abcd_. GPU-h = elapsed x GPUs allocated (AllocTRES gres/gpu).

    python data/diag/gpu_hours_2026-12-18.py
"""
import subprocess
from collections import defaultdict

REPO = '/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench'
UNCAPPED = {'3995143', '3995144', '3995145', '3995146', '4032174', '4032175'}
out = subprocess.run(['sacct', '-u', 'aharris', '-S', '2026-10-26', '-E', 'now', '--duplicates',
                      '-X', '-P', '-n', '-o', 'JobID,JobName,WorkDir,ElapsedRaw,AllocTRES,Start,State'],
                     capture_output=True, text=True).stdout
total, since, groups = 0.0, 0.0, defaultdict(float)
for line in out.splitlines():
    jid, name, wd, el, tres, start, state = line.split('|')
    if not (wd.startswith(REPO) or name.startswith('abcd')):
        continue
    gpus = 0
    for part in tres.split(','):
        if part.startswith('gres/gpu='):
            gpus = int(part.split('=')[1])
    h = int(el or 0) / 3600 * gpus
    if not h:
        continue
    total += h
    base = jid.split('_')[0]
    if start >= '2026-11-08T16':
        since += h
        key = ('uncapped runs' if base in UNCAPPED else
               'judge' if name.startswith('abcd_judge') else 'diagnostics, smoke, nav checks')
        groups[key] += h
print(f'total since 26 Oct: {total:.1f} GPU-h')
print(f'since 8 Nov 16:00: {since:.1f}')
for k, v in sorted(groups.items()):
    print(f'  {k}: {v:.1f}')

# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

GPU-hour ledger (courtesy rule): every abcd_* job since a date, with its GPUs, elapsed time and
GPU-hours, from sacct. Paste the table into docs/LOG.md.

    python -m abcdbench.analysis.ledger 2026-10-26
"""
# %%
import re
import subprocess
import sys


def seconds(elapsed):
    days, _, hms = elapsed.rpartition('-')
    h, m, s = (int(x) for x in hms.split(':'))
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + s


def ledger(since):
    out = subprocess.run(['sacct', '-u', subprocess.getoutput('whoami'), '-S', since, '-X', '-n',
                          '-P', '-o', 'JobID,JobName,Partition,State,Elapsed,AllocTRES'],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        job, name, part, state, elapsed, tres = line.split('|')
        if not name.startswith('abcd'):
            continue
        gpus = int(m[1]) if (m := re.search(r'gres/gpu=(\d+)', tres)) else 0
        rows.append((job, name, part, state, elapsed, gpus, gpus * seconds(elapsed) / 3600))
    return rows


def main():
    rows = ledger(sys.argv[1] if len(sys.argv) > 1 else '2026-10-26')
    print('| job | name | partition | state | elapsed | GPUs | GPU-h |\n|---|---|---|---|---|---|---|')
    for r in rows:
        print('| ' + ' | '.join(str(x) for x in r[:6]) + f' | {r[6]:.2f} |')
    print(f'\nTotal GPU-hours: {sum(r[6] for r in rows):.2f}')


if __name__ == '__main__':
    main()

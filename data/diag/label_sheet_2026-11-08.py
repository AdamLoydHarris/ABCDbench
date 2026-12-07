"""Draw Adam's 100-report blind label sheet from the Stage 2 cells that are read (LOG 2026-11-08).

`labels sample data/stage2,data/stage2_cap16k` would also take the superseded Qwen3 8B thinking
cells at the 8,192 cap from data/stage2, whose cell names equal the 16,384 cells' names, so the
keys file could not tell them apart, and gpt-oss high H1 + hypotheses runs 5-7, which finished but
are not read (analyses use runs 0-4). This drops both and otherwise calls labels.sample and
labels.write_sheet unchanged (seed 0).

    PYTHONPATH=src python data/diag/label_sheet_2026-11-08.py data/judge/labels_v1.csv
"""
import sys
from collections import Counter

from abcdbench.analysis.labels import sample, write_sheet
from abcdbench.judge import collect_reports


def main():
    sheet = sys.argv[1]
    items = [it for it in collect_reports(['data/stage2'])
             if not it['key'][0].startswith('qwen3-8b__thinking__')
             and not (it['key'][0].startswith('gpt-oss-120b__high__')
                      and int(it['key'][1].removeprefix('run')) > 4)]
    items += collect_reports(['data/stage2_cap16k'])
    distinct = len({' '.join(it['report'].lower().split()) for it in items})
    print(f'{len(items)} reports, {distinct} distinct texts, '
          f'{len({it["key"][0] for it in items})} cells')
    chosen = sample(items, 100)
    write_sheet(chosen, sheet)
    print(f'{len(chosen)} reports in {sheet}')
    print('\n| cell | n |\n|---|---|')
    for cell, n in sorted(Counter(it['key'][0] for it in chosen).items()):
        print(f'| {cell} | {n} |')
    quarters = Counter((it['key'][2] - 1) // 5 + 1 for it in chosen)
    print('\nsession quarter:', dict(sorted(quarters.items())))
    runs = Counter(it['key'][0] for it in items if it['key'][0].startswith('gpt-oss-120b__high'))
    print('gpt-oss high reports by cell:', dict(runs),
          'runs:', sorted({it['key'][1] for it in items if it['key'][0].startswith('gpt-oss-120b__high')}))


if __name__ == '__main__':
    main()

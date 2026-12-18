"""Embeddings for the 12-08 reports collect (gpt-oss uncapped run 4 complete), for the themes
recompute (Adam, 18 Dec: "Themes: recompute"). The 12-08 collect holds the 12-03 reports
unchanged plus 19 (data/diag/judge_collect_compare_2026-12-08.txt), so the vectors of every
masked text already embedded on 3 Dec are reused and only the new texts are embedded, with the
same model, revision, instruction and code (hypotheses.embed). Check: 8 old texts (seed 0) are
embedded again here and compared with their stored vectors.

Writes data/judge/embeddings/<model>_reports_2026-12-08.{npy,json} in the layout `embed` writes,
so `hypotheses freeze data/judge/reports_2026-12-08.json ...` reads them.

    PYTHONPATH=src python data/diag/embed_extend_2026-12-18.py
"""
import json
from pathlib import Path

import numpy as np

from abcdbench.analysis.hypotheses import (EMBED_DIR, EMBEDDERS, INSTRUCTION, embed,
                                           load_reports, mask)

OLD, NEW = 'data/judge/reports_2026-12-03.json', 'data/judge/reports_2026-12-08.json'
texts = sorted({mask(r['report']) for r in load_reports(NEW)})
for key in ('qwen3-embedding-4b', 'qwen3-embedding-0.6b'):
    out = EMBED_DIR / f'{key}_{Path(NEW).stem}'
    npy, index = Path(f'{out}.npy'), Path(f'{out}.json')
    assert not npy.exists() and not index.exists(), f'{out} exists'
    old_index = json.loads((EMBED_DIR / f'{key}_{Path(OLD).stem}.json').read_text())
    assert old_index['model'] == EMBEDDERS[key] and old_index['instruction'] == INSTRUCTION
    old_vec = np.load(EMBED_DIR / f'{key}_{Path(OLD).stem}.npy')
    old = {t: old_vec[i] for i, t in enumerate(old_index['texts'])}
    assert set(old) <= set(texts), 'a 12-03 text is missing from 12-08'
    new = [t for t in texts if t not in old]
    rng = np.random.default_rng(0)
    check = [old_index['texts'][i] for i in rng.choice(len(old_index['texts']), 8, replace=False)]
    print(f'{key}: {len(texts)} distinct masked texts, {len(old)} from 12-03, {len(new)} new',
          flush=True)
    got = embed(new + check, key, threads=8)
    again = got[len(new):]
    stored = np.stack([old[t] for t in check])
    diff = float(np.abs(again - stored).max())
    cos = float((again * stored).sum(1).min())
    print(f'  check on 8 old texts: max |diff| {diff:.2e}, min cosine {cos:.7f}', flush=True)
    assert cos > 0.9999, 'stored vectors not reproduced'
    vec = {**old, **dict(zip(new, got[:len(new)]))}
    np.save(npy, np.stack([vec[t] for t in texts]).astype(np.float32))
    index.write_text(json.dumps({'model': EMBEDDERS[key], 'instruction': INSTRUCTION,
                                 'reports': NEW, 'texts': texts,
                                 'extended_from': f'{key}_{Path(OLD).stem}',
                                 'embedded_here': len(new),
                                 'check': {'n': len(check), 'max_abs_diff': diff,
                                           'min_cosine': cos}}))
    print(f'  -> {out}', flush=True)

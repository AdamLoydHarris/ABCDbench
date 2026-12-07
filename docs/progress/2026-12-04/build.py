"""Assemble the two progress pages (LOG 2026-11-04) from parts/: each {{name}} in a page template is
replaced by parts/name. Writes lab.html and record.html beside this script, or *_v<k>.html when
those exist (never overwrites).

    python docs/progress/2026-11-04/build.py [lab] [record]   (both when none is named)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
for page in sys.argv[1:] or ('lab', 'record'):
    text = (HERE / 'parts' / f'{page}.html').read_text()
    for _ in range(4):          # parts may include parts (3 Dec: section parts hold figures)
        text = re.sub(r'\{\{([\w.]+)\}\}', lambda m: (HERE / 'parts' / m[1]).read_text(), text)
    assert not re.search(r'\{\{[\w.]+\}\}', text), page
    out, k = HERE / f'{page}.html', 1
    while out.exists():
        k += 1
        out = HERE / f'{page}_v{k}.html'
    out.write_text(text)
    print(out, len(text))

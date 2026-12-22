# -*- coding: utf-8 -*-
"""
@author: aharris

Weights for the four models the 2026-12-21 survey missed (Adam, widget 2026-12-22; LOG 2026-12-21
19:26 and 2026-12-22): revisions pinned on 2026-12-22, into HF_HOME on /ceph.

As for download_candidates_2026-12-21.py, plus README.md (cards, read for settings) and, for
Qwen4, its tokenizer .py files and tiktoken.model: these are fetched to be READ, never run as they
are; the repo also ships a plain Hugging Face tokenizer in tokenizer-compat/, which is preferred if it
renders the same ids. Qwen3.8-Flash-Next is fetched in Qwen's own FP8 release (185.5 GB, 2 H200), as
offered to Adam; its BF16 release is 360 GB. NemoChonk-Nano ships Mistral format only
(consolidated.safetensors, params.json, tekken.json), MXFP4.

    python sbatch/download_candidates_2026-12-22.py                 # all four
    python sbatch/download_candidates_2026-12-22.py qwen3.8-27b     # some
"""
# %%
import sys
import time

from huggingface_hub import snapshot_download

PINS = {   # key: (repo, revision, safetensors GB at that revision)
    'qwen3.8-27b':            ('Qwen/Qwen3.8-27B',                         '37561816e66b5b9153b1b64c10968c18c1e6f4a0', 55.6),
    'qwen4-35b-a3b':          ('Qwen/Qwen4-35B-A3B',                       'c93e56b88723044caa5fb44d752795e41f7a0cc8', 113.6),
    'qwen3.8-flash-next-fp8': ('Qwen/Qwen3.8-Flash-Next-FP8',              '7fb48d708ca6cd8eeed8f4db0433be18af96984f', 185.5),
    'nemochonk-nano':         ('mistralai/NemoChonk-Nano-95B-A7B-Preview', '001e8a39c5a0559a4da5683056bcc5547f0a2a18', 63.3),
}
PATTERNS = ['*.safetensors', '*.json', '*.model', '*.txt', '*.jinja', '*.md', '*.py']
IGNORE = ['original/*', 'inference/*', 'images/*', 'assets/*', '.eval_results/*']

if __name__ == '__main__':
    keys = sys.argv[1:] or list(PINS)
    for key in keys:
        repo, revision, gb = PINS[key]
        t0 = time.time()
        path = snapshot_download(repo, revision=revision, allow_patterns=PATTERNS,
                                 ignore_patterns=IGNORE, max_workers=8)
        print(f'{key}: {path} ({gb} GB of safetensors) in {time.time() - t0:.0f} s', flush=True)

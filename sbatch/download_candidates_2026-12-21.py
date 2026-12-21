# -*- coding: utf-8 -*-
"""
@author: aharris

Weights for the new-model ceiling arm (Adam, 2026-12-21; LOG 2026-12-21): six candidates at revisions
pinned on 2026-12-21, into HF_HOME on /ceph. They join configs/models.yaml with their backend code
(plan step 2); until then the pins live here and in the LOG.

Safetensors, configs, tokenizer files and chat templates. Mistral Small 4 ships its weights twice,
Hugging Face format (model-*) and Mistral format (consolidated-*); both are fetched, since which one
vLLM 0.32.0 loads for this model is checked on GPU in step 3. DeepSeek ships no Jinja template; its
encoding/ test inputs and outputs are kept as fixtures for our port of its prompt format (no .py
files are fetched). A finished model is skipped by snapshot_download itself, so the job can simply
be resubmitted.

    python sbatch/download_candidates_2026-12-21.py                 # all six
    python sbatch/download_candidates_2026-12-21.py qwen3.6-27b     # some
"""
# %%
import sys
import time

from huggingface_hub import snapshot_download

PINS = {   # key: (repo, revision, safetensors GB at that revision)
    'mistral-small-4':    ('mistralai/Mistral-Small-4-119B-2603', '7ecb947bde3885a67436a956c76681660eb32456', 241.9),
    'qwen3.6-35b-a3b':    ('Qwen/Qwen3.6-35B-A3B',                '345d467b117d1fd5eda9b879a5988de9ae5f47a7', 71.9),
    'qwen3.6-27b':        ('Qwen/Qwen3.6-27B',                    '1cda14dd71a3f47115850eb790f416f165da1cb5', 55.6),
    'gemma4-26b-a4b':     ('google/gemma-4-26B-A4B-it',           '4d7ae4984b7db7de8f8457170b3f1a419ee76d52', 51.6),
    'gemma4-31b':         ('google/gemma-4-31B-it',               '842da3794eaa0b77d5f08bae87a17459d91ff475', 62.5),
    'deepseek-v4-flash':  ('deepseek-ai/DeepSeek-V4-Flash-0731',  '7872f01b1d1fe23eabc4c98b48bffcef5a386062', 166.9),
}
PATTERNS = ['*.safetensors', '*.json', '*.model', '*.txt', '*.jinja']
IGNORE = ['original/*', 'inference/*', 'images/*', 'assets/*', '.eval_results/*']

if __name__ == '__main__':
    keys = sys.argv[1:] or list(PINS)
    for key in keys:
        repo, revision, gb = PINS[key]
        t0 = time.time()
        path = snapshot_download(repo, revision=revision, allow_patterns=PATTERNS,
                                 ignore_patterns=IGNORE, max_workers=8)
        print(f'{key}: {path} ({gb} GB of safetensors) in {time.time() - t0:.0f} s', flush=True)

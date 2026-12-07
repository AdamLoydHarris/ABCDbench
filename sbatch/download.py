# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Stage 1 weights: every model in configs/models.yaml at its pinned revision, into HF_HOME on /ceph.
Safetensors, configs and tokenizer files only; the repos' `original/` copies are skipped.
A finished model is skipped by snapshot_download itself, so the job can simply be resubmitted.

    python sbatch/download.py qwen3-0.6b qwen3-1.7b ...
"""
# %%
import sys
import time

from huggingface_hub import snapshot_download

from abcdbench.config import load

PATTERNS = ['*.safetensors', '*.json', '*.model', '*.txt', '*.jinja']

if __name__ == '__main__':
    models = load()['models']
    for key in sys.argv[1:]:
        t0 = time.time()
        path = snapshot_download(models[key]['hf'], revision=models[key]['revision'],
                                 allow_patterns=PATTERNS, ignore_patterns=['original/*'],
                                 max_workers=8)
        print(f'{key}: {path} in {time.time() - t0:.0f} s', flush=True)

# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Loads configs/abcdbench.yaml and configs/models.yaml; the hash of both is stamped into every output.
Resume checks use `settings_hash` of the parsed settings an output depends on instead, so an edit
elsewhere in the files (a comment, another model's entry) does not stop runs it cannot change.
"""
# %%
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(config='configs/abcdbench.yaml', models='configs/models.yaml'):
    texts = [(ROOT / p).read_text() for p in (config, models)]
    cfg = yaml.safe_load(texts[0])
    cfg['models'] = yaml.safe_load(texts[1])['models']
    for key, m in cfg['models'].items():
        m['key'] = key
    cfg['hash'] = hashlib.sha256(''.join(texts).encode()).hexdigest()[:12]
    from abcdbench.taskset import load as load_taskset
    cfg['taskset'] = load_taskset()                      # None until configs/taskset_v1.json exists
    return cfg


SERVED = ('hf', 'revision', 'sampling', 'window', 'max_model_len', 'harmony')


def served(model):
    """The entries of a model's config that change what it generates."""
    return {k: model.get(k) for k in SERVED}


def settings_hash(*parts):
    """Hash of parsed settings (canonical JSON). Smoke v4's 8B job, preempted on 2026-10-27,
    refused to resume because the whole-file hash had changed with an edit to Llama 3.3-70B's
    entry, which cannot affect a Qwen run."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]

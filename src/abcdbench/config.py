# -*- coding: utf-8 -*-
"""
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
    """The entries of a model's config that change what it generates. engine_args (e.g. an FP8
    KV cache) counts only where set, so models without it keep their earlier hashes."""
    out = {k: model.get(k) for k in SERVED}
    if 'engine_args' in model:
        out['engine_args'] = model['engine_args']
    return out


def settings_hash(*parts):
    """Hash of parsed settings (canonical JSON), so unrelated edits in config files (e.g. to
    another model's entry) do not prevent a preempted run from resuming."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]

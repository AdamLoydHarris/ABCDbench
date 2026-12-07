# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Static checks on backend.py, which the CPU tests never exercise on the vLLM side: one definition
per class, the expected VllmBackend methods, and no undefined module-level names. A bad splice on
2026-10-26 left two VllmBackend classes, and the stale one crashed smoke v3 with a NameError.
"""
import ast
import builtins
from pathlib import Path

import abcdbench.backend as backend

SOURCE = Path(backend.__file__).read_text()
TREE = ast.parse(SOURCE)


def test_each_class_defined_once():
    names = [n.name for n in TREE.body if isinstance(n, ast.ClassDef)]
    assert len(names) == len(set(names)), names


def test_vllm_backend_has_its_methods():
    cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'VllmBackend')
    methods = {f.name: [a.arg for a in f.args.args] for f in cls.body
               if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in ('template', 'think', 'read_letters', 'answer', 'act', 'ask',
                 'kv_capacity_tokens', 'shutdown'):
        assert name in methods, name
    assert methods['read_letters'] == ['self', 'ids']
    assert methods['ask'] == ['self', 'mode', 'ids', 'kind', 'rng']


def test_no_undefined_global_names():
    defined = set(dir(builtins)) | set(vars(backend))
    used = {n.id for n in ast.walk(TREE) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    local = {a.arg for n in ast.walk(TREE) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
             for a in n.args.args + n.args.kwonlyargs + [n.args.vararg, n.args.kwarg] if a}
    local |= {n.id for n in ast.walk(TREE) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    local |= {a.name.split('.')[0] if a.asname is None else a.asname
              for n in ast.walk(TREE) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    local |= {n.name for n in ast.walk(TREE) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert used - defined - local == set()

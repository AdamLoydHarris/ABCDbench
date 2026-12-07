# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Pins the validated figure tokens: changing any of them needs a fresh run of the dataviz skill's
validate_palette script (see plotting/style.py), and an update here.
"""
import matplotlib

matplotlib.use('Agg')

from abcdbench.plotting import style  # noqa: E402


def test_palette_is_the_validated_one():
    assert style.FAMILY == {'qwen3': '#2a78d6', 'gemma3': '#eb6834', 'llama3': '#1baf7a'}
    assert style.REFERENCE == style.INK
    assert [style.BLUE[s] for s in (250, 400, 550, 700)] == ['#86b6ef', '#3987e5', '#1c5cab',
                                                             '#0d366b']


def test_save_never_overwrites(tmp_path):
    import matplotlib.pyplot as plt
    style.setup()
    bases = []
    for _ in range(2):
        fig, ax = plt.subplots(figsize=(style.HALF, 2))
        ax.plot([0, 1], [0, 1], color=style.FAMILY['qwen3'])
        bases.append(style.save(fig, 'test', caption='n = 1', root=tmp_path))
    assert bases[0] != bases[1]
    assert all((tmp_path / f'{b.name}.{ext}').exists() for b in bases for ext in ('pdf', 'png'))

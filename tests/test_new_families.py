# -*- coding: utf-8 -*-
"""
@author: aharris

The new-model arm's families (2026-12-21): Qwen3.6, Gemma 4, Mistral Small 4 and DeepSeek V4. Real
tokenizers, no GPU (skipped when not cached). Each family's render ends where the model starts
thinking, its end-of-thinking marker is one special token, Mistral's prompt carries a fixed date,
and DeepSeek's port agrees with the maker's own encoder fixture. tests/test_templates.py covers
the template split, tokenisation and window fit for every model, these included.
"""
import pytest

transformers = pytest.importorskip('transformers')

from abcdbench.backend import (DS_ASSISTANT, DS_BOS, DS_EFFORT, DS_USER, make_render,  # noqa: E402
                               mode_thinks, think_markers)
from abcdbench.config import load, served                            # noqa: E402

CFG = load()
NEW = ['qwen3.6-35b-a3b', 'qwen3.6-27b', 'gemma4-26b-a4b', 'gemma4-31b', 'mistral-small-4',
       'deepseek-v4-flash']
END = {'qwen3.6': '</think>', 'gemma4': '<channel|>', 'mistral4': '[/THINK]', 'deepseek4': '</think>'}


def tokenizer_or_skip(model):
    try:
        return transformers.AutoTokenizer.from_pretrained(model['hf'], revision=model['revision'],
                                                          local_files_only=True)
    except Exception:
        pytest.skip(f"tokenizer of {model['hf']} not cached")


def rendered(tok, model, mode, content='x'):
    ids = make_render(tok, model, mode, CFG['generation'])(content)
    return ids, tok.decode(ids)


@pytest.mark.parametrize('key', NEW)
def test_the_render_opens_thinking_and_one_token_closes_it(key):
    model = CFG['models'][key]
    tok = tokenizer_or_skip(model)
    encode = lambda text: tok.encode(text, add_special_tokens=False)   # noqa: E731
    stop, close = think_markers(tok, model, encode)
    assert len(stop) == 1 and close[0] == stop[0]
    assert tok.convert_ids_to_tokens(stop[0]) == END[model['family']], key
    for mode in model['modes']:
        assert mode_thinks(model, mode), (key, mode)
        ids, text = rendered(tok, model, mode)
        assert ids.count(stop[0]) == 0, 'the prompt must not close a thought'
        ending = {'qwen3.6': '<|im_start|>assistant\n<think>\n', 'gemma4': '<|turn>model\n',
                  'mistral4': '[/INST]', 'deepseek4': DS_ASSISTANT + '<think>'}[model['family']]
        assert text.endswith(ending), (key, mode, text[-60:])
    if model['family'] == 'qwen3.6':
        assert tok.decode(close) == '</think>\n\n'
    if model['family'] == 'gemma4':
        assert '<|turn>system\n<|think|>' in rendered(tok, model, 'thinking')[1]


def test_mistral_thinks_at_high_effort_with_a_fixed_date_and_matches_its_jinja_template():
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    from abcdbench.backend import mistral_system
    model = CFG['models']['mistral-small-4']
    tok = tokenizer_or_skip(model)
    ids, text = rendered(tok, model, 'thinking')
    assert '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]' in text
    assert 'The current date is 2026-10-26.' in text and '"yesterday" is 2026-10-25' in text
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id
    # the Jinja template (no BOS in a bare fast tokenizer) with the same system message, any day
    path = lambda f: hf_hub_download(model['hf'], f, revision=model['revision'])   # noqa: E731
    fast = PreTrainedTokenizerFast(tokenizer_file=path('tokenizer.json'))
    with open(path('chat_template.jinja')) as f:
        fast.chat_template = f.read()
    out = fast.apply_chat_template([{'role': 'system', 'content': mistral_system(model)},
                                    {'role': 'user', 'content': 'x'}], tokenize=True,
                                   add_generation_prompt=True, reasoning_effort='high')
    assert ids[1:] == list(out['input_ids'] if hasattr(out, 'keys') else out)


def test_deepseek_port_matches_the_makers_fixture():
    from huggingface_hub import hf_hub_download
    model = CFG['models']['deepseek-v4-flash']
    tok = tokenizer_or_skip(model)
    _, low = rendered(tok, model, 'low')
    assert low == DS_BOS + DS_USER + 'x' + DS_ASSISTANT + '<think>'
    _, high = rendered(tok, model, 'high')
    assert high == DS_BOS + DS_EFFORT['high'] + DS_USER + 'x' + DS_ASSISTANT + '<think>'
    try:
        gold = open(hf_hub_download(model['hf'], 'encoding/tests/test_output_2.txt',
                                    revision=model['revision'])).read()
    except Exception:
        pytest.skip('DeepSeek encoder fixture not cached')
    # the maker's encoder: a thinking turn after a user message, then the answer
    assert (DS_USER + 'What is the capital of France?' + DS_ASSISTANT + '<think>' +
            'The user asks about the capital of France. It is Paris.' + '</think>' +
            'The capital of France is Paris.') in gold
    with pytest.raises(AssertionError):
        make_render(tok, model, 'cot', CFG['generation'])


def test_engine_args_enter_the_served_hash_only_where_set():
    models = CFG['models']
    assert 'engine_args' not in served(models['gpt-oss-120b'])
    assert served(models['deepseek-v4-flash'])['engine_args'] == {'kv_cache_dtype': 'fp8',
                                                                  'block_size': 256}
    assert not mode_thinks(models['qwen3-8b'], 'action') and mode_thinks(models['gpt-oss-120b'], 'low')

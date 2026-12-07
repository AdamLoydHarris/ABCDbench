# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Decode throughput on one GPU, for the thinking cost projection: N concurrent sequences, each with
its own history of C tokens (scripted rule-knower transcripts in the numbered format, the depth
real runs reach), each generating 1,024 tokens. The first call fills the prefix cache; the second,
identical call is timed, so its time is decode, as for a thinking step whose history is cached.

    python sbatch/bench_decode.py qwen3-8b
"""
# %%
import json
import sys
import time
from pathlib import Path

from abcdbench.backend import Template, hf_render
from abcdbench.config import load
from abcdbench.spatial import scripted_history

CONTEXTS = [4096, 12288, 24576]
CONCURRENCY = [1, 4, 8, 16]
GEN = 1024
OUT = Path('data/diag')


def main(key):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    cfg = load()
    model = cfg['models'][key]
    tok = AutoTokenizer.from_pretrained(model['hf'], revision=model['revision'])
    encode = lambda text: tok.encode(text, add_special_tokens=False)          # noqa: E731
    template = Template(hf_render(tok, enable_thinking=True), encode, tok.decode)
    llm = LLM(model=model['hf'], revision=model['revision'], max_model_len=32768,
              gpu_memory_utilization=cfg['serving']['gpu_memory_utilization'],
              enable_prefix_caching=True, seed=0)
    cache = llm.llm_engine.vllm_config.cache_config
    capacity = cache.num_gpu_blocks * cache.block_size if cache.num_gpu_blocks else None
    gpu = torch.cuda.get_device_name()
    print(f'{gpu}: KV capacity {capacity} tokens', flush=True)
    histories = [encode(scripted_history('numbered', seed=s)) for s in range(max(CONCURRENCY))]
    sampling = model['sampling']['thinking']
    rows = []
    for context in CONTEXTS:
        for n in CONCURRENCY:
            if n * (context + GEN) > 0.9 * (capacity or 150_000):         # no queueing
                continue
            batch = [TokensPrompt(prompt_token_ids=list(template.prefix) + h[:context] +
                                  template.suffix) for h in histories[:n]]
            t0 = time.time()
            llm.generate(batch, SamplingParams(max_tokens=1), use_tqdm=False)
            prefill = time.time() - t0
            t0 = time.time()
            outs = llm.generate(batch, SamplingParams(max_tokens=GEN, ignore_eos=True, seed=0,
                                                      **sampling), use_tqdm=False)
            decode = time.time() - t0
            tokens = sum(len(o.outputs[0].token_ids) for o in outs)
            rows.append({'context': context, 'n': n, 'prefill_s': prefill, 'decode_s': decode,
                         'tokens': tokens, 'tok_s': tokens / decode,
                         'tok_s_per_seq': tokens / decode / n})
            print(json.dumps(rows[-1]), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    k = 1
    while (OUT / f'bench_decode_{key}_{k}.json').exists():                # never overwrite
        k += 1
    (OUT / f'bench_decode_{key}_{k}.json').write_text(json.dumps(
        {'model': key, 'gpu': gpu, 'capacity': capacity, 'rows': rows}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])

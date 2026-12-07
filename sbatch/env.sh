# Sourced by every ABCDbench job: env, caches on /ceph, offline hub (weights are pre-downloaded).
ENV=/ceph/behrens/adam_harris/envs/abcdbench
export PATH=$ENV/bin:$PATH
export PYTHONPATH=src
export HF_HOME=/ceph/behrens/adam_harris/hf_cache
export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=/ceph/behrens/adam_harris/vllm_cache
export TRITON_CACHE_DIR=/ceph/behrens/adam_harris/triton_cache
export TOKENIZERS_PARALLELISM=false
# The GPU nodes have no CUDA toolkit (nvcc), so FlashInfer cannot JIT-compile its top-k/top-p
# sampler; use vLLM's native sampler (smoke jobs 3832999/3833000 died on this, 2026-10-26).
export VLLM_USE_FLASHINFER_SAMPLER=0
# Two-GPU jobs on the NVSwitch H100 node gpu-xd670-30 died at NCCL init ('unhandled cuda error',
# Stage 1 jobs 3839649 Qwen3-32B and 3839650 Gemma 3 27B, 2026-10-28). NCCL's NVLink SHARP fails
# inside the job's 2-GPU slice; with it off the all-reduce works (test job 3851408). It only picks
# the all-reduce algorithm, so results are unchanged.
export NCCL_NVLS_ENABLE=0
# openai-harmony (gpt-oss) reads its o200k vocabulary from here; by default it downloads it into
# the node's /tmp, which a compute node without internet cannot do.
export TIKTOKEN_RS_CACHE_DIR=/ceph/behrens/adam_harris/tiktoken_cache

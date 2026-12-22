# Sourced by every ABCDbench job: env, caches on /ceph, offline hub (weights are pre-downloaded).
# ABCD_ENV picks another env for models that need a newer vLLM (models.yaml `env`, 2026-12-22): e.g.
# sbatch --export=ALL,ABCD_ENV=/ceph/behrens/adam_harris/envs/abcdbench_vllm_nightly_2026-12-22 ...
ENV=${ABCD_ENV:-/ceph/behrens/adam_harris/envs/abcdbench}
export PATH=$ENV/bin:$PATH
export PYTHONPATH=src
export HF_HOME=/ceph/behrens/adam_harris/hf_cache
export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=/ceph/behrens/adam_harris/vllm_cache
export TRITON_CACHE_DIR=/ceph/behrens/adam_harris/triton_cache
export TOKENIZERS_PARALLELISM=false
# The GPU nodes have no CUDA toolkit (nvcc), so FlashInfer cannot JIT-compile its top-k/top-p
# sampler; use vLLM's native sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER=0
# Two-GPU jobs on the NVSwitch H100 node gpu-xd670-30 fail at NCCL init ('unhandled cuda error')
# because NCCL's NVLink SHARP fails inside a 2-GPU slice; disabling NVLS fixes all-reduce without
# changing numerical results.
export NCCL_NVLS_ENABLE=0
# openai-harmony (gpt-oss) reads its o200k vocabulary from here; by default it downloads it into
# the node's /tmp, which a compute node without internet cannot do.
export TIKTOKEN_RS_CACHE_DIR=/ceph/behrens/adam_harris/tiktoken_cache

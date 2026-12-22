#!/bin/bash
# Env for Qwen4-35B-A3B (Adam, 2026-12-22; LOG 2026-12-22): no vLLM release loads Qwen4Moe (0.35.0 is
# the latest on PyPI); vLLM's recipe asks for the nightly ">= 0.36.0". Pinned to one nightly build,
# vllm-0.36.0rc1.dev587+gbe8896db2 (fetched 2026-12-22, kept in envs/wheels/), with torch 2.14.0 from PyPI
# (built for CUDA 13.0.3, the GPU nodes' driver 580; the cu130 index lacks torchvision 0.29.2 and
# torchaudio 2.11.1, which vLLM pins). A new env beside abcdbench, which stays on vLLM 0.32.0.
# CPU only; needs internet.
#SBATCH -J abcd_build_env_nightly
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
set -eu
ENV=/ceph/behrens/adam_harris/envs/abcdbench_vllm_nightly_2026-12-22
WHEEL=/ceph/behrens/adam_harris/envs/wheels/vllm-0.36.0rc1.dev587+gbe8896db2-cp311-abi3-manylinux_2_28_x86_64.whl
# A finished env is never touched. An env holding only Python (the conda step of an earlier try)
# is continued: job 4565341 made it, then failed resolving torchvision/torchaudio on the cu130 index.
if [ -e "$ENV/bin/python" ] && "$ENV/bin/python" -c "import vllm" 2>/dev/null; then
    echo "$ENV has vllm: never overwritten"; exit 1; fi
module load Anaconda3/2025.06-1
# conda-forge only: the defaults channels now need a Terms-of-Service acceptance (first try failed)
[ -e "$ENV/bin/python" ] || conda create -y -q -p "$ENV" --override-channels -c conda-forge python=3.12
"$ENV/bin/python" -m pip install -q uv
UV="$ENV/bin/uv pip install --python $ENV/bin/python"
$UV "$WHEEL"
$UV pandas scipy pyyaml pytest openai-harmony
"$ENV/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__)"
"$ENV/bin/uv" pip freeze --python "$ENV/bin/python" > "${ENV}_freeze.txt"
echo EXIT=0

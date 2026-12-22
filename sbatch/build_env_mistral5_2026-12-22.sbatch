#!/bin/bash
# Env for Mistral NemoChonk-Nano-95B-A7B-Preview (Adam, 2026-12-22; LOG 2026-12-22): its card serves it
# only with Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview), here at commit
# 16916ca8d880553d3fa46e40715654c1b6d2f2c3 (2026-12-17), cloned to envs/src/. Hopper route from the
# fork's README: precompiled upstream vLLM binaries at VLLM_PRECOMPILED_WHEEL_COMMIT 5443de9e..., no
# CUDA compilation; torch 2.14.0 from PyPI (CUDA 13.0.3; the cu130 index lacks
# torchvision 0.29.2 and torchaudio 2.11.1) installed first (the build uses no isolation). Single
# GPU, so no [runai] extra. A new env beside abcdbench. CPU only; needs internet.
#SBATCH -J abcd_build_env_mistral5
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
set -eu
ENV=/ceph/behrens/adam_harris/envs/abcdbench_mistral5_2026-12-22
SRC=/ceph/behrens/adam_harris/envs/src/Mistral5-NemoChonk-Preview
COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
# A finished env is never touched. An env holding only Python (the conda step of an earlier try)
# is continued: job 4565342 made it, then failed resolving torchvision/torchaudio on the cu130 index.
if [ -e "$ENV/bin/python" ] && "$ENV/bin/python" -c "import vllm" 2>/dev/null; then
    echo "$ENV has vllm: never overwritten"; exit 1; fi
[ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || { echo "fork is not at $COMMIT"; exit 1; }
[ -z "$(git -C "$SRC" status --porcelain)" ] || { echo "fork checkout is modified"; exit 1; }
module load Anaconda3/2025.06-1
# conda-forge only: the defaults channels now need a Terms-of-Service acceptance (first try failed)
[ -e "$ENV/bin/python" ] || conda create -y -q -p "$ENV" --override-channels -c conda-forge python=3.12
"$ENV/bin/python" -m pip install -q uv
UV="$ENV/bin/uv pip install --python $ENV/bin/python"
$UV torch==2.14.0 torchvision==0.29.2 torchaudio==2.11.1
# the fork's build requirements (its README's Hopper line lists only setuptools and setuptools-rust;
# setup.py also needs setuptools-scm: job 4565624 failed on it)
$UV -r "$SRC/requirements/build/cuda.txt" 'setuptools-rust>=1.9.0,<1.14'
cd "$SRC"
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
    $UV -e . --no-build-isolation
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
$UV pandas scipy pyyaml pytest openai-harmony
"$ENV/bin/python" -c "import vllm, torch, transformers, mistral_common; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__, 'mistral_common', mistral_common.__version__)"
"$ENV/bin/uv" pip freeze --python "$ENV/bin/python" > "${ENV}_freeze.txt"
echo EXIT=0

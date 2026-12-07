#!/bin/bash
# Decode throughput vs concurrency and context, for the thinking cost projection (Qwen3-8B on an H100).
#SBATCH -J abcd_bench_h100
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
python sbatch/bench_decode.py qwen3-8b
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED

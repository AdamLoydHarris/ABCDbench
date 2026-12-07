#!/bin/bash
# Design the shared, balanced task set (CPU only): configs/taskset_v1.json, never overwritten.
#SBATCH -J abcd_taskset
#SBATCH -p cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
python -m abcdbench.taskset --minutes 30 --seed 1 --out configs/taskset_v1.json
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED

#!/bin/bash
#SBATCH --account=students
#SBATCH --qos=student
#SBATCH --partition=a5000
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --time=02:15:00
#SBATCH --job-name=quantlang-b1
#SBATCH --output=worker-%j.log
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/packages:$PWD/src"
exec /usr/bin/time -v "${QUANTLANG_PYTHON:?set to the GPU environment python}" -u parallel_gpu_worker.py

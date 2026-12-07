#!/bin/bash
#SBATCH --account=students
#SBATCH --qos=student
#SBATCH --partition=a5000
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --time=00:50:00
#SBATCH --job-name=quantlang-ext
#SBATCH --output=ext-%j.log
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/packages:$PWD/src"
PY=${QUANTLANG_PYTHON:?set to the GPU environment python}
$PY -u ext_gpu_worker.py "${MODEL_ROOT:-$HOME/models}"/qwen2.5-7b-instruct qwen7b --tokenization
$PY -u ext_gpu_worker.py "${MODEL_ROOT:-$HOME/models}"/gemma-3-4b-it gemma4b

#!/bin/bash
#SBATCH --job-name=babi_kv
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT="${KV_ROOT:-$PWD/..}"
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$ROOT/.venv/bin/python" -u evaluate.py "$@"
date

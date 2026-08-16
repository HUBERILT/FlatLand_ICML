#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
    echo "Usage: ./run.sh DATASET CLIENTS [GPU] [SEED]" >&2
    echo "Example: ./run.sh Cora 10 0 42" >&2
    exit 2
fi

dataset=$1
clients=$2
gpu=${3:-0}
seed=${4:-42}

case "${dataset}:${clients}" in
    Cora:10) rounds=100; epochs=1; lr=0.002; bc=0.3 ;;
    Cora:20) rounds=250; epochs=1; lr=0.002; bc=0.3 ;;
    CiteSeer:10) rounds=50; epochs=1; lr=0.001; bc=0.3 ;;
    CiteSeer:20) rounds=100; epochs=1; lr=0.001; bc=0.3 ;;
    ogbn-arxiv:10) rounds=300; epochs=3; lr=0.01; bc=0.7 ;;
    ogbn-arxiv:20) rounds=400; epochs=2; lr=0.01; bc=0.7 ;;
    Photo:10) rounds=350; epochs=3; lr=0.001; bc=0.7 ;;
    Photo:20) rounds=400; epochs=3; lr=0.001; bc=0.7 ;;
    *) echo "Unsupported configuration: ${dataset} with ${clients} clients" >&2; exit 2 ;;
esac

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$repo_dir"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

python_bin=${PYTHON:-python3}
workers=${FLATLAND_WORKERS:-10}
fname="${dataset}_c${clients}_s${seed}"

exec "$python_bin" main.py \
    --gpu "$gpu" \
    --seed "$seed" \
    --model flatland \
    --dataset "$dataset" \
    --mode disjoint \
    --n-workers "$workers" \
    --n-clients "$clients" \
    --n-rnds "$rounds" \
    --n-eps "$epochs" \
    --frac 1.0 \
    --n-dims 128 \
    --lr "$lr" \
    --bc "$bc" \
    --optimizer adam \
    --learnable-k 1 \
    --classifier tan \
    --lss-func CELoss \
    --rescale 0 \
    --csv 1 \
    --summary 1 \
    --fname "$fname"

#!/usr/bin/env bash
set -euo pipefail

# Multi-node 8x H100 InfiniBand launcher for benchmark/bench_scale.py.
# Override any variable below via the environment or Slurm job script.
NNODES="${NNODES:-${SLURM_NNODES:-2}}"
NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-0}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

TORCHTITAN_DIR="${TORCHTITAN_DIR:-/tmp/torchtitan}"
MODELS="${MODELS:-1b 10b 1t}"
PARALLELISMS="${PARALLELISMS:-fsdp ep+fsdp tp+fsdp ep+tp+fsdp}"
VARIANTS="${VARIANTS:-distmuon distmuon_triton muonium_ns muonium_pe}"
PARAM_DTYPE="${PARAM_DTYPE:-float32}"
OUTPUT="${OUTPUT:-benchmark/scale_results/scale_${NNODES}x${NPROC_PER_NODE}xh100_ib.json}"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"

EXTRA_ARGS=()
if [[ -n "${LAYERS:-}" ]]; then
    EXTRA_ARGS+=(--layers "${LAYERS}")
fi
if [[ "${PROFILE:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--profile)
fi

read -r -a MODEL_ARR <<< "${MODELS}"
read -r -a PAR_ARR <<< "${PARALLELISMS}"
read -r -a VAR_ARR <<< "${VARIANTS}"

exec torchrun \
    --nnodes="${NNODES}" \
    --nproc-per-node="${NPROC_PER_NODE}" \
    --node-rank="${NODE_RANK}" \
    --master-addr="${MASTER_ADDR}" \
    --master-port="${MASTER_PORT}" \
    benchmark/bench_scale.py \
    --torchtitan "${TORCHTITAN_DIR}" \
    --output "${OUTPUT}" \
    --models "${MODEL_ARR[@]}" \
    --parallelisms "${PAR_ARR[@]}" \
    --variants "${VAR_ARR[@]}" \
    --param-dtype "${PARAM_DTYPE}" \
    "${EXTRA_ARGS[@]}"

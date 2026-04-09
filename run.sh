#!/usr/bin/env bash
# Launch Orpheus TTS server (TensorRT backend, single GPU for TRT-LLM + SNAC).
#
# Usage:
#   ./run.sh                              # defaults: port 8080, GPU 3
#   ./run.sh --port 8081 --trtllm-gpu 1
set -euo pipefail

# ── Defaults ────────────────────────────────────────────────────────────────
PORT="${PORT:-8080}"
TRTLLM_GPU="${TRTLLM_GPU:-3}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-256}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-MAX_UTILIZATION}"

# ── Parse CLI args (override env vars) ──────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)            PORT="$2";           shift 2 ;;
        --trtllm-gpu)      TRTLLM_GPU="$2";    shift 2 ;;
        --max-batch-size)      MAX_BATCH_SIZE="$2";   shift 2 ;;
        --scheduler-policy)   SCHEDULER_POLICY="$2"; shift 2 ;;
        *) echo "Unknown arg: $1. Usage: $0 [--port N] [--trtllm-gpu N] [--max-batch-size N] [--scheduler-policy POLICY]"; exit 1 ;;
    esac
done

export CUDA_VISIBLE_DEVICES="${TRTLLM_GPU}"
export SNAC_DEVICE="cuda:0"
export SERVER_PORT="${PORT}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE}"
export SCHEDULER_POLICY="${SCHEDULER_POLICY}"

echo "Starting Orpheus TTS server: port=${PORT}, GPU ${TRTLLM_GPU} (TRT-LLM + SNAC), max_batch_size=${MAX_BATCH_SIZE}, scheduler=${SCHEDULER_POLICY}"

# ── Paths ───────────────────────────────────────────────────────────────────
SITE_PKGS="${HOME}/.local/lib/python3.10/site-packages"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# NVIDIA/TensorRT shared libraries (pip-installed in user site-packages)
export LD_LIBRARY_PATH="\
${SITE_PKGS}/nvidia/cublas/lib:\
${SITE_PKGS}/nvidia/cudnn/lib:\
${SITE_PKGS}/nvidia/nccl/lib:\
${SITE_PKGS}/nvidia/cuda_runtime/lib:\
${SITE_PKGS}/nvidia/cuda_nvrtc/lib:\
${SITE_PKGS}/nvidia/cufft/lib:\
${SITE_PKGS}/nvidia/cusolver/lib:\
${SITE_PKGS}/nvidia/cusparse/lib:\
${SITE_PKGS}/nvidia/cusparselt/lib:\
${SITE_PKGS}/nvidia/nvjitlink/lib:\
${SITE_PKGS}/nvidia/nvtx/lib:\
${SITE_PKGS}/tensorrt_libs\
${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "${SCRIPT_DIR}"
exec /usr/bin/python3 server.py

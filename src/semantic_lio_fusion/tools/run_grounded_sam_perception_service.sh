#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
EXTERNAL_DEPS_ROOT="${EXTERNAL_DEPS_ROOT:-${WORKTREE_ROOT}/deps}"
ROOT="${ROOT:-${WORKTREE_ROOT}}"
PKG="${PKG:-${WORKTREE_ROOT}/src/semantic_lio_fusion}"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${EXTERNAL_DEPS_ROOT}/micromamba-root}"
MICROMAMBA_BIN="${MICROMAMBA_BIN:-${EXTERNAL_DEPS_ROOT}/micromamba-bin/micromamba}"
CONCEPTGRAPH_ENV="${CONCEPTGRAPH_ENV:-conceptgraph}"
ENV_FILE="${ENV_FILE:-${EXTERNAL_DEPS_ROOT}/conceptgraph/env_vars.semantic_lio.bash}"
HOST="${GROUNDED_SAM_SERVICE_HOST:-127.0.0.1}"
PORT="${GROUNDED_SAM_SERVICE_PORT:-8765}"
GSA_PATH="${GSA_PATH:-${EXTERNAL_DEPS_ROOT}/Grounded-Segment-Anything}"
CLASSES="${GROUNDED_SAM_CLASSES:-chair,table,desk,cabinet,refrigerator,microwave,coffee_maker,whiteboard,monitor,plant,sink,printer,trash_can,sofa}"
BOX_THRESHOLD="${GROUNDED_SAM_BOX_THRESHOLD:-0.50}"
TEXT_THRESHOLD="${GROUNDED_SAM_TEXT_THRESHOLD:-0.25}"
NMS_THRESHOLD="${GROUNDED_SAM_NMS_THRESHOLD:-0.50}"
DINO_DEVICE="${GROUNDED_SAM_DINO_DEVICE:-cuda}"
SAM_DEVICE="${GROUNDED_SAM_SAM_DEVICE:-cuda}"
CLIP_DEVICE="${GROUNDED_SAM_CLIP_DEVICE:-cuda}"
CLIP_CHECKPOINT="${GROUNDED_SAM_CLIP_CHECKPOINT:-${EXTERNAL_DEPS_ROOT}/conceptgraph_weights/open_clip_pytorch_model.bin}"
ENABLE_SAM="${GROUNDED_SAM_ENABLE_SAM:-true}"
WARMUP="${GROUNDED_SAM_WARMUP:-true}"
CUDA118_OVERRIDES="${CUDA118_OVERRIDES:-${EXTERNAL_DEPS_ROOT}/cuda118-dev-overrides}"

if [[ ! -x "${MICROMAMBA_BIN}" ]] && [[ ! -x /usr/local/bin/micromamba ]] && ! command -v micromamba >/dev/null 2>&1; then
  echo "micromamba is required for the Grounded-SAM service" >&2
  exit 1
fi

MICROMAMBA="${MICROMAMBA_BIN}"
if [[ ! -x "${MICROMAMBA}" && -x /usr/local/bin/micromamba ]]; then
  MICROMAMBA="/usr/local/bin/micromamba"
fi
if [[ ! -x "${MICROMAMBA}" ]]; then
  MICROMAMBA="$(command -v micromamba)"
fi

export MAMBA_ROOT_PREFIX
export PYTHONPATH="${PKG}:${PYTHONPATH:-}"

exec "${MICROMAMBA}" run -n "${CONCEPTGRAPH_ENV}" bash -lc "
  set -euo pipefail
  source '${ENV_FILE}' 2>/dev/null || true
  if [[ -d '${CUDA118_OVERRIDES}' ]]; then
    export LD_LIBRARY_PATH='${CUDA118_OVERRIDES}/cudart/lib:${CUDA118_OVERRIDES}/cublas/lib:${CUDA118_OVERRIDES}/cusparse/lib':\${LD_LIBRARY_PATH:-}
  fi
  export PYTHONPATH='${PKG}:${GSA_PATH}:${GSA_PATH}/GroundingDINO':\${PYTHONPATH:-}
  python -m semantic_lio_fusion.perception.grounded_sam_service \
    --host '${HOST}' \
    --port '${PORT}' \
    --gsa-path '${GSA_PATH}' \
    --classes '${CLASSES}' \
    --box-threshold '${BOX_THRESHOLD}' \
    --text-threshold '${TEXT_THRESHOLD}' \
    --nms-threshold '${NMS_THRESHOLD}' \
    --dino-device '${DINO_DEVICE}' \
    --sam-device '${SAM_DEVICE}' \
    --clip-device '${CLIP_DEVICE}' \
    --clip-checkpoint '${CLIP_CHECKPOINT}' \
    --enable-sam '${ENABLE_SAM}' \
    --warmup '${WARMUP}'
"

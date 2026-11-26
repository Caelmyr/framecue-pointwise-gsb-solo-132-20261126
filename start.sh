#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export FRAMECUE_DATA="${FRAMECUE_DATA:-$PWD/data}"
export FRAMECUE_HOST="${FRAMECUE_HOST:-127.0.0.1}"
export PORT="${PORT:-19936}"
exec "${FRAMECUE_PYTHON:-python3}" app.py

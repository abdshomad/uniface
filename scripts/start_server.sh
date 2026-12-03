#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-4066}"
WORKERS="${WORKERS:-1}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

cd "${REPO_ROOT}"
exec "${VENV_DIR}/bin/uvicorn" app:app \
  --host "${HOST}" \
  --port "${PORT}" \
  --workers "${WORKERS}"

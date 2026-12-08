#!/usr/bin/env bash
# scripts/serve.sh - start tuff-server, building it first if needed.
# Env: MODEL_PATH (default: MODEL_QWEN36 from tests/models.sh), PORT (8080), HOST (127.0.0.1),
#      CTX_SIZE (passed as -c), FILL_RAM=1 (--fill-ram). Extra arguments go to tuff-server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

. "$ROOT/tests/models.sh"
DEFAULT_MODEL="$MODEL_QWEN36"
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
CTX_SIZE="${CTX_SIZE:-${MAX_SEQ:-}}"
FILL_RAM="${FILL_RAM:-0}"

if [ ! -f "$MODEL_PATH" ]; then
    echo "[serve.sh] Error: Model file not found at: $MODEL_PATH" >&2
    echo "[serve.sh] Please provide MODEL_PATH or set MODELS_ROOT (tests/models.sh)." >&2
    exit 1
fi

# Build if binary is missing
if [ ! -f "$ROOT/build/tuff-server" ]; then
    echo "[serve.sh] Building tuff-server..."
    cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_CUDA_ARCHITECTURES=86
    cmake --build "$ROOT/build" --target tuff-server -j8
fi

EXTRA_ARGS=()
if [ -n "$CTX_SIZE" ]; then
    EXTRA_ARGS+=("-c" "$CTX_SIZE")
fi
if [ "$FILL_RAM" = "1" ] || [ "$FILL_RAM" = "true" ] || [ "$FILL_RAM" = "yes" ]; then
    EXTRA_ARGS+=("--fill-ram")
fi

echo "[serve.sh] Starting tuff-server on http://${HOST}:${PORT}"
echo "[serve.sh] Model: $MODEL_PATH"

exec "$ROOT/build/tuff-server" \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"

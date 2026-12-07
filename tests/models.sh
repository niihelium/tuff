# tests/models.sh - THE one place for model paths and external tool locations. Sourced, never run.
# Every script (tests/golden.sh, tests/oracle.sh, tests/verify_lfm25_*.sh, scripts/*.sh, scripts/bench.py)
# reads paths from here; override a single model with the environment (MODEL_QWEN4=/x.gguf tests/golden.sh qwen4).
# A missing file is never a failure and never a silent pass: callers use `need_model VAR` which prints
# "SKIP <VAR>: <path> not found" and returns 1 so the case is reported SKIPPED.

: "${MODELS_ROOT:=/run/media/nii/pohjola/models}"
_m() { local v="$1" p="$2"; [ -n "${!v:-}" ] || printf -v "$v" '%s' "$MODELS_ROOT/$p"; }

_m MODEL_QWEN36      unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf
_m MODEL_QWEN4       unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
_m MODEL_QWEN35_08B  unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf
_m MODEL_QWEN35_2B   unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf
_m MODEL_INK2        unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf
_m MODEL_INK2_DSPARK unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf
_m MODEL_LFM25_DENSE   unsloth/LFM2.5-1.2B-Thinking-GGUF/LFM2.5-1.2B-Thinking-Q4_K_M.gguf   # file gone: cases SKIP
_m MODEL_LFM25_DENSE26 LiquidAI/LFM2.5-2.6B/LFM2.5-2.6B-Q4_K_M.gguf                         # file gone: cases SKIP
_m MODEL_LFM25_MOE8    LiquidAI/LFM2.5-8B-A1B-GGUF/LFM2.5-8B-A1B-Q4_K_M.gguf
_m MODEL_LFM25_MOE     LiquidAI/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-Q4_K_M.gguf

# llama.cpp (oracle / reference tokens). LLAMA_BIN is the directory holding llama-server, llama-tokenize, llama-bench.
: "${LLAMA_BIN:=/home/nii/src/llama.cpp/build/bin}"
: "${LLAMA_DIR:=/home/nii/src/llama.cpp}"           # git checkout, only for the recorded commit hash
: "${ORACLE_CACHE:=${XDG_CACHE_HOME:-$HOME/.cache}/tuff-oracle}"   # llama.cpp reference tokens, keyed by model+prompt+n

# Interpreter with numpy (FP64 reference, golden logits): $PYTHON, then the local-llm venv, then python3.
if [ -z "${PYTHON:-}" ]; then
    if [ -x /home/nii/workspace/local-llm/.venv/bin/python ]; then PYTHON=/home/nii/workspace/local-llm/.venv/bin/python
    else PYTHON=python3; fi
fi

# need_model <VAR>: 0 if the file exists, else prints a SKIP line and returns 1.
need_model() {
    local p="${!1:-}"
    [ -f "$p" ] && return 0
    echo "SKIP $1: ${p:-<unset>} not found"
    return 1
}

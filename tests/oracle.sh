#!/usr/bin/env bash
# tests/oracle.sh - the one llama.cpp oracle entry point.
#
# Usage: oracle.sh <arch|all>
#   arch: qwen35-0.8b qwen35-2b          "g2"     greedy continuation of Hello + the 5 corpus prompts (chat-templated, thinking off) equals
#                                                 llama.cpp's for an exact 32-token prefix; a divergence only where llama.cpp's own top-2
#                                                 logit margin < NEAR_TIE (0.15). (old tests/qwen35/oracle.sh, criteria unchanged)
#         lfm25-dense lfm25-dense26 lfm25-moe8 lfm25-moe   "lfm"   three-stage gate, ALL must pass: [1/3] exact prefix, [2/3]
#                                                 teacher-forced top-1 (FP64-adjudicated near-ties), [3/3] FP64 tolerance vs llama.cpp.
#                                                 Thresholds only from tests/lfm25_gate_thresholds.txt (an env override makes the run
#                                                 EXPLORATORY, exit 3). (old tests/verify_lfm25_oracle.sh, criteria unchanged)
#         qwen36 qwen4 inkling2        "tokens" `--dump-tokens` equals llama-server's greedy token IDs for PROMPT (default Hello, N_TOKENS=32).
#                                                 (old scripts/verify_vs_llama.sh + oracle_check.sh). Any arch can be forced to this kind with
#                                                 ORACLE_KIND=tokens (the g2 helpers load the whole model on the GPU, so they only fit the dense 0.8B/2B).
#   all = every arch above whose model exists (missing model -> "ORACLE SKIP (arch)", exit 0, listed in the summary).
#
# llama.cpp reference tokens are cached on disk: lfm25 in the committed tests/ref_lfm25_*_128.txt (tests/gen_lfm25_ref.sh), g2 and
# tokens in $ORACLE_CACHE (default ~/.cache/tuff-oracle; keyed by model size+mtime, prompt tokens, N, llama.cpp commit), FP64 logits in
# /tmp/tuff_oracle. First run per model is slow (llama.cpp load), later runs only run tuff.
#
# Env: TUFF_BIN (default ./build/tuff), HELPER_BIN (dir with lfm25-llama-ref, qwen35-teacher, qwen35-llama-ref; default dirname TUFF_BIN),
#      GPU_LOCK (flock file around every GPU process), LLAMA_BIN (llama.cpp bin dir), PORT (llama-server, 8091), see tests/models.sh.
# Exit: 0 pass/skip, 1 FAIL, 2 setup ERROR, 3 exploratory (lfm thresholds overridden).
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=tests/models.sh
. tests/models.sh

BIN="${TUFF_BIN:-./build/tuff}"
HELPERS="${HELPER_BIN:-$(dirname "$BIN")}"
THR="tests/lfm25_gate_thresholds.txt"
export LD_LIBRARY_PATH="$LLAMA_BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
gpu() { if [ -n "${GPU_LOCK:-}" ]; then flock "$GPU_LOCK" "$@"; else "$@"; fi; }
mkdir -p "$ORACLE_CACHE"

LFM_ARCHS=(lfm25-moe8 lfm25-moe)  # dense lfm25-dense/lfm25-dense26 out of all/lfm25 (models gone, not current); still runnable by name
ALL_ARCHS=(qwen36 qwen35-0.8b qwen35-2b qwen4 inkling2 "${LFM_ARCHS[@]}")
[ $# -eq 1 ] || { sed -n '2,6p' "$0" >&2; exit 2; }
TARGET="$1"

arch_model_var() {
    case "$1" in
        qwen36) echo MODEL_QWEN36 ;; qwen35-0.8b) echo MODEL_QWEN35_08B ;; qwen35-2b) echo MODEL_QWEN35_2B ;;
        qwen4) echo MODEL_QWEN4 ;; inkling2) echo MODEL_INK2 ;;
        lfm25-dense) echo MODEL_LFM25_DENSE ;; lfm25-dense26) echo MODEL_LFM25_DENSE26 ;;
        lfm25-moe8) echo MODEL_LFM25_MOE8 ;; lfm25-moe) echo MODEL_LFM25_MOE ;;
        *) echo "Unknown arch: $1 (${ALL_ARCHS[*]} | all)" >&2; exit 2 ;;
    esac
}
arch_kind() {
    [ "${ORACLE_KIND:-}" = tokens ] && { echo tokens; return; }
    case "$1" in qwen35-*) echo g2 ;; lfm25-*) echo lfm ;; *) echo tokens ;; esac
}
die_setup() { echo "ORACLE ERROR ($ARCH): $*" >&2; return 2; }

# ---------------------------------------------------------------------------------------------- g2 (qwen35 family)
oracle_g2() {
    local N=32 NEAR_TIE=0.15 TUF="$HELPERS/qwen35-teacher" LLAMA_REF="${QWEN35_LLAMA_REF:-$HELPERS/qwen35-llama-ref}" TOKENIZE="${LLAMA_TOKENIZE:-$LLAMA_BIN/llama-tokenize}" f tmp rc
    for f in "$TUF" "$LLAMA_REF" "$TOKENIZE"; do [ -x "$f" ] || { die_setup "missing executable $f"; return 2; }; done
    tmp="$(mktemp -d)"
    GPU_LOCK="${GPU_LOCK:-}" ORACLE_CACHE="$ORACLE_CACHE" LLAMA_COMMIT="$(git -C "$LLAMA_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    "$PYTHON" - "$MODEL" "$N" "$NEAR_TIE" "$TUF" "$LLAMA_REF" "$TOKENIZE" "$PWD" "$tmp" <<'PY'
import hashlib, json, os, re, subprocess, sys

model, N, near_tie, tuf, llama, tokenize, root, tmp = sys.argv[1:9]
N = int(N); near_tie = float(near_tie)
lock = os.environ.get("GPU_LOCK", "")
cache_dir = os.environ["ORACLE_CACHE"]; commit = os.environ["LLAMA_COMMIT"]
st = os.stat(model)
corpus = json.load(open(os.path.join(root, "tests", "prompts_corpus.json")))
prompts = [("hello", "Hello")] + [(c["id"], c["prompt"]) for c in corpus]

def chat(text):
    return ("<|im_start|>user\n" + text + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")

def run(cmd, gpu=False, **kw):
    if gpu and lock:
        cmd = ["flock", lock] + cmd
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def tokenize_text(path):
    r = run([tokenize, "-m", model, "-f", path, "--ids", "--no-bos"])
    if r.returncode != 0:
        print("tokenize failed:", r.stderr[-500:]); sys.exit(2)
    m = re.search(r"\[([0-9,\s]*)\]", r.stdout)
    if not m:
        print("no ids in tokenize output:", r.stdout[-500:]); sys.exit(2)
    return [int(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]

def write_tokens(path, toks):
    open(path, "w").write(" ".join(map(str, toks)))

def llama_greedy(toks, tag):
    key = hashlib.sha1(f"{st.st_size}-{int(st.st_mtime)}-{N}-{commit}-{toks}".encode()).hexdigest()[:20]
    cf = os.path.join(cache_dir, f"g2_{key}.txt")
    if os.path.isfile(cf):
        return [int(x) for x in open(cf).read().split()]
    tf = os.path.join(tmp, f"{tag}_ids.txt")
    write_tokens(tf, toks)
    out = os.path.join(tmp, f"{tag}_llama.txt")
    lg = os.path.join(tmp, f"{tag}_llama.f32")
    r = run([llama, "--model", model, "--tokens", tf, "--logits-out", lg,
             "--tokens-out", out, "--generate", str(N)], gpu=True)
    if r.returncode != 0:
        print("llama ref failed:", r.stderr[-800:]); sys.exit(2)
    lines = [int(x) for x in open(out).read().split()]
    gen = lines[-N:]      # lines = one teacher argmax per input token, then N generated tokens
    open(cf, "w").write(" ".join(map(str, gen)))
    return gen

def tuf_greedy(toks, tag):
    tf = os.path.join(tmp, f"{tag}_ids.txt")
    write_tokens(tf, toks)
    out = os.path.join(tmp, f"{tag}_tuf.txt")
    lg = os.path.join(tmp, f"{tag}_tuf.f32")
    r = run([tuf, "--model", model, "--tokens", tf, "--logits-out", lg,
             "--greedy", str(N), "--greedy-out", out], gpu=True)
    if r.returncode != 0:
        print("tuf failed:", r.stderr[-800:]); sys.exit(2)
    return [int(x) for x in open(out).read().split()]

def llama_margin_at(toks, idx):
    """Top1-top2 margin of llama.cpp at the prediction whose position is idx."""
    tf = os.path.join(tmp, "marg_ids.txt")
    write_tokens(tf, toks)
    mf = os.path.join(tmp, "marg.txt")
    lg = os.path.join(tmp, "marg.f32")
    r = run([llama, "--model", model, "--tokens", tf, "--logits-out", lg,
             "--margins-out", mf], gpu=True)
    if r.returncode != 0:
        print("llama margin run failed:", r.stderr[-500:]); sys.exit(2)
    for line in open(mf):
        p = line.split()
        if int(p[0]) == idx:
            return float(p[2])
    return -1.0

fails = 0
for tag, text in prompts:
    ptxt = os.path.join(tmp, f"{tag}.txt")
    open(ptxt, "w").write(chat(text))
    toks = tokenize_text(ptxt)
    tl = llama_greedy(toks, tag)
    tt = tuf_greedy(toks, tag)
    k = 0
    while k < N and k < len(tl) and k < len(tt) and tl[k] == tt[k]:
        k += 1
    status = "PASS"
    extra = f"prefix {k}/{N}"
    if k < N:
        # margin of llama at the position that predicts the first divergent token
        idx = len(toks) - 1 + k
        marg = llama_margin_at(toks + tt[:k], idx)
        extra += f" diverge@{k} tuf={tt[k]} llama={tl[k]} margin={marg:.4f}"
        if marg >= near_tie:
            status = "FAIL"
            fails += 1
        else:
            extra += " (near-tie allowed)"
    print(f"{status} {tag:32s} prompt_tokens={len(toks):4d} {extra}")

print(f"oracle: {'PASS' if fails == 0 else 'FAIL'} ({fails} failures, N={N}, near_tie={near_tie})")
sys.exit(0 if fails == 0 else 1)
PY
    rc=$?; rm -rf "$tmp"
    return "$rc"
}

# ---------------------------------------------------------------------------------------------- lfm25 three-stage gate
oracle_lfm() {
    local mode="${ARCH#lfm25-}" REF STAT REF_EXTRA=() THR_SHA OVERRIDES=() v
    [ -f "$THR" ] || { die_setup "$THR missing"; return 2; }
    THR_SHA="$(sha256sum "$THR" | cut -c1-12)"
    locked() { local x; x="$(sed -n "s/^$1=\([^#[:space:]]*\).*/\1/p" "$THR" | head -1)"; [ -n "$x" ] || { echo "Error: $1 missing in $THR" >&2; exit 1; }; echo "$x"; }
    # param NAME LOCKED_VALUE: env override allowed, but recorded -> run is EXPLORATORY
    param() {
        local name="$1" lock="$2" cur
        cur="${!name:-$lock}"
        if [ "$cur" != "$lock" ] && ! awk -v a="$cur" -v b="$lock" 'BEGIN{exit !(a+0==b+0 && a ~ /^[0-9.]+$/)}'; then OVERRIDES+=("$name=$cur (locked $lock)"); fi
        printf -v "$name" '%s' "$cur"
    }
    local N N_EXACT MIN_MARGIN MAX_RATIO MAX_STEP_RATIO MAX_P90_RATIO CTX N_FP PROMPT="${PROMPT:-Hello}"
    param N "$(locked N)"; param N_EXACT "$(locked N_EXACT)"; param MIN_MARGIN "$(locked MIN_MARGIN)"
    param MAX_RATIO "$(locked MAX_RATIO)"; param MAX_STEP_RATIO "$(locked MAX_STEP_RATIO)"; param MAX_P90_RATIO "$(locked MAX_P90_RATIO)"
    param CTX "$(locked CTX)"
    case "$mode" in
        dense)   REF=tests/ref_lfm25_dense_128.txt;   STAT="$(locked STAT_DENSE)";   param N_FP "$(locked N_FP_DENSE)" ;;
        dense26) REF=tests/ref_lfm25_dense26_128.txt; STAT="$(locked STAT_DENSE26)"; param N_FP "$(locked N_FP_DENSE26)" ;;
        moe8)    REF=tests/ref_lfm25_moe8_128.txt;    STAT="$(locked STAT_MOE8)";    param N_FP "$(locked N_FP_MOE8)" ;;
        moe)     REF=tests/ref_lfm25_moe_128.txt;     STAT="$(locked STAT_MOE)";     param N_FP "$(locked N_FP_MOE)"
                 REF_EXTRA=(--cpu-experts) ;;   # same recipe as tests/gen_lfm25_ref.sh moe: llama.cpp keeps the experts on its CPU backend
    esac
    local MARGINS="${REF%.txt}.margins.txt" REF_BIN="${REF_BIN:-$HELPERS/lfm25-llama-ref}" f
    for f in "$REF" "$MARGINS"; do [ -f "$f" ] || { die_setup "$f missing; run tests/gen_lfm25_ref.sh $mode"; return 2; }; done
    [ -x "$BIN" ] || { die_setup "$BIN not found; build tuff first."; return 2; }
    [ -x "$REF_BIN" ] || { die_setup "$REF_BIN not found; cmake --build build --target lfm25-llama-ref (or set HELPER_BIN/REF_BIN)"; return 2; }

    # TMP_DIR only holds the content-keyed FP64 cache; every per-run output goes to a fresh dir (stale-logits hazard).
    local TMP_DIR=/tmp/tuff_oracle RUN_DIR; mkdir -p "$TMP_DIR"; RUN_DIR="$(mktemp -d /tmp/tuff_oracle_run.XXXXXX)"
    local GOT="$RUN_DIR/got.txt" ERR="$RUN_DIR/greedy.err" TF_LOGITS="$RUN_DIR/tuff_tf.bin" TF_ERR="$RUN_DIR/tuff_tf.err" LL_LOGITS="$RUN_DIR/llama_tf.bin"
    local SCRUB=() SCRUBBED=()
    while IFS= read -r v; do case "$v" in LFM25_*) SCRUB+=(-u "$v"); SCRUBBED+=("$v") ;; esac; done < <(compgen -e)
    [ "${#SCRUBBED[@]}" -eq 0 ] || echo "WARNING: scrubbed caller environment for tuff runs (unset): ${SCRUBBED[*]}" >&2

    echo "LFM2.5 oracle gate ($ARCH): $MODEL"
    echo "thresholds: $THR sha256=$THR_SHA"
    local g_rc tf_rc
    gpu env ${SCRUB[@]+"${SCRUB[@]}"} "$BIN" --model "$MODEL" --prompt "$PROMPT" -c "$CTX" -n "$N_EXACT" --temp 0 --dump-tokens > "$GOT" 2> "$ERR" \
        || { g_rc=$?; tail -20 "$ERR" >&2; rm -rf "$RUN_DIR"; die_setup "greedy prefix run failed (tuff exit $g_rc)"; return 2; }
    [ "$(wc -l < "$GOT")" -eq "$N_EXACT" ] || { rm -rf "$RUN_DIR"; die_setup "greedy prefix run produced $(wc -l < "$GOT") tokens, want $N_EXACT"; return 2; }
    gpu env ${SCRUB[@]+"${SCRUB[@]}"} "$BIN" --model "$MODEL" --prompt "$PROMPT" -c "$CTX" -n "$N" --temp 0 \
        --teacher-force "$REF" --dump-logits "$TF_LOGITS" > /dev/null 2> "$TF_ERR" && tf_rc=0 || tf_rc=$?
    if { [ "$tf_rc" -ne 0 ] && [ "$tf_rc" -ne 1 ]; } || ! grep -q "Teacher-Forced Verification Result" "$TF_ERR" || [ ! -s "$TF_LOGITS" ]; then
        tail -20 "$TF_ERR" >&2; rm -rf "$RUN_DIR"; die_setup "teacher-forced run did not complete (tuff exit $tf_rc, banner/logits missing)"; return 2
    fi
    # both runtimes must see the same prompt tokens
    local TUFF_PROMPT REF_PROMPT VOCAB KEY FP_LOGITS
    TUFF_PROMPT="$(sed -n 's/^\[Tuff\] Prompt tokens ([0-9]*): //p' "$ERR" | xargs)"
    REF_PROMPT="$(sed -n 's/^prompt tokens ([0-9]*): *//p' "${REF%.txt}.recipe" 2>/dev/null | xargs)"
    if [ -n "$REF_PROMPT" ] && [ "$TUFF_PROMPT" != "$REF_PROMPT" ]; then rm -rf "$RUN_DIR"; die_setup "prompt tokenization differs: tuff [$TUFF_PROMPT] vs reference [$REF_PROMPT]"; return 2; fi
    VOCAB="$(od -An -tu4 -j12 -N4 "$TF_LOGITS" | xargs)"
    gpu "$REF_BIN" --model "$MODEL" --prompt "$PROMPT" -n "$N_FP" --teacher "$REF" --logits-out "$LL_LOGITS" ${REF_EXTRA[@]+"${REF_EXTRA[@]}"} 2> /dev/null \
        || { rm -rf "$RUN_DIR"; die_setup "llama.cpp reference run failed"; return 2; }
    KEY="$(stat -c '%s-%Y' "$MODEL")-$(sha1sum "$REF" | cut -c1-12)-$N_FP-$(sha1sum tools/lfm25_fp64_ref.py | cut -c1-12)-$(printf '%s' "$TUFF_PROMPT" | sha1sum | cut -c1-8)"
    FP_LOGITS="$TMP_DIR/fp64_lfm25_${mode}_${KEY}.bin"
    if [ ! -s "$FP_LOGITS" ]; then
        echo "  (computing FP64 reference for $N_FP steps, ~1 min dense, ~3 min 8B MoE, ~25 min 24B; cached afterwards)"
        "$PYTHON" -I tools/lfm25_fp64_ref.py --model "$MODEL" --prompt-tokens "$TUFF_PROMPT" --tokens "$REF" -n "$N_FP" --out "$FP_LOGITS.tmp" 2> "$RUN_DIR/fp64.err" \
            || { tail -20 "$RUN_DIR/fp64.err" >&2; rm -rf "$RUN_DIR"; die_setup "FP64 reference failed"; return 2; }
        mv "$FP_LOGITS.tmp" "$FP_LOGITS"
    fi

    echo "=========================================================="
    local rc=0 err=0
    # a stage is a verdict only if it printed its own "-> PASS"/"-> FAIL"; a non-zero exit without one is a setup ERROR
    stage() {
        local out r
        out="$("$@" 2>&1)" && r=0 || r=$?
        printf '%s\n' "$out"
        if [ "$r" -ne 0 ]; then
            if printf '%s\n' "$out" | grep -q -- '-> FAIL'; then rc=1; else err=1; fi
        elif ! printf '%s\n' "$out" | grep -q -- '-> PASS'; then err=1; fi
    }
    stage "$PYTHON" -I tools/lfm25_gate.py exact --ref "$REF" --got "$GOT" -n "$N_EXACT" --margins "$MARGINS" --min-margin "$MIN_MARGIN"
    stage "$PYTHON" -I tools/lfm25_gate.py teacher --ref "$REF" --margins "$MARGINS" --tuff "$TF_LOGITS" --vocab "$VOCAB" -n "$N" --min-margin "$MIN_MARGIN" --fp64 "$FP_LOGITS"
    stage "$PYTHON" -I tools/lfm25_gate.py tolerance --fp64 "$FP_LOGITS" --tuff "$TF_LOGITS" --llama "$LL_LOGITS" --vocab "$VOCAB" -n "$N_FP" --stat "$STAT" \
        --max-ratio "$MAX_RATIO" --max-step-ratio "$MAX_STEP_RATIO" --max-p90-ratio "$MAX_P90_RATIO"
    rm -rf "$RUN_DIR"
    echo "=========================================================="
    if [ "$err" -eq 1 ]; then echo "  ORACLE ERROR ($ARCH): a stage produced no verdict"
    elif [ "$rc" -eq 0 ]; then echo "  ORACLE PASS ($ARCH)"
    else echo "  ORACLE FAIL ($ARCH)"; fi
    echo "=========================================================="
    [ "$err" -eq 1 ] && return 2
    if [ "${#OVERRIDES[@]}" -gt 0 ]; then
        local list; list="$(printf '%s, ' "${OVERRIDES[@]}")"
        echo "EXPLORATORY (thresholds overridden: ${list%, }) - NOT A GATE RESULT"
        [ "$rc" -eq 0 ] && return 3
    fi
    return "$rc"
}

# ---------------------------------------------------------------------------------------------- tokens (llama-server)
oracle_tokens() {
    local PROMPT="${PROMPT:-Hello}" NT="${N_TOKENS:-32}" PORT="${PORT:-8091}" st key cf got rc=0 log pid="" i resp
    st="$(stat -c '%s-%Y' "$MODEL")"
    key="$(printf '%s %s %s %s' "$st" "$PROMPT" "$NT" "$(git -C "$LLAMA_DIR" rev-parse --short HEAD 2>/dev/null)" | sha1sum | cut -c1-16)"
    cf="$ORACLE_CACHE/tokens_${ARCH}_${key}.txt"
    [ -x "$BIN" ] || { die_setup "tuff binary $BIN not found"; return 2; }
    if [ -s "$cf" ]; then
        echo "[oracle] $ARCH: llama.cpp reference tokens from cache $cf"
    else
        [ -x "$LLAMA_BIN/llama-server" ] || { die_setup "llama-server not found at $LLAMA_BIN"; return 2; }
        log="$(mktemp)"
        # CPU-only reference (never fights tuff for the GPU), greedy, no prompt cache
        CUDA_VISIBLE_DEVICES="" "$LLAMA_BIN/llama-server" -m "$MODEL" -ngl 0 -c 4096 -t 8 --port "$PORT" --no-webui --seed 1 > "$log" 2>&1 &
        pid=$!
        for i in $(seq 1 ${SERVER_WAIT:-900}); do
            curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health" 2>/dev/null | grep -q 200 && break
            kill -0 "$pid" 2>/dev/null || { tail -20 "$log" >&2; rm -f "$log"; die_setup "llama-server exited early"; return 2; }
            sleep 1
        done
        resp="$(curl -s "http://127.0.0.1:${PORT}/completion" -H "Content-Type: application/json" \
            -d "$("$PYTHON" -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": int(sys.argv[2]), "temperature": 0, "top_k": 1, "cache_prompt": False, "return_tokens": True}))' "$PROMPT" "$NT")")"
        kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rm -f "$log"
        "$PYTHON" -c 'import json,sys
r = json.loads(sys.argv[1])
if "tokens" not in r: sys.stderr.write("no tokens field in llama-server response: %s\n" % sys.argv[1][:300]); sys.exit(1)
print("\n".join(str(t) for t in r["tokens"]))' "$resp" > "$cf.tmp" || { rm -f "$cf.tmp"; die_setup "bad llama-server response"; return 2; }
        mv "$cf.tmp" "$cf"
    fi
    got="$(gpu "$BIN" --model "$MODEL" --prompt "$PROMPT" -n "$NT" --dump-tokens 2>/dev/null)" || { die_setup "tuff run failed"; return 2; }
    if [ "$got" = "$(cat "$cf")" ]; then echo "ORACLE PASS ($ARCH): $NT token IDs 100% identical to llama.cpp"
    else
        echo "llama.cpp: $(tr '\n' ' ' < "$cf")"; echo "tuff:      $(echo "$got" | tr '\n' ' ')"
        echo "ORACLE FAIL ($ARCH): token ID sequences differ"; rc=1
    fi
    return "$rc"
}

run_arch() {
    ARCH="$1"; local var kind rc
    var="$(arch_model_var "$ARCH")" || exit 2
    MODEL="${!var}"
    if ! need_model "$var"; then echo "ORACLE SKIP ($ARCH)"; V=SKIP; return 0; fi
    kind="$(arch_kind "$ARCH")"
    case "$kind" in g2) oracle_g2 ;; lfm) oracle_lfm ;; tokens) oracle_tokens ;; esac
    rc=$?
    case $rc in 0) V=PASS ;; 1) V=FAIL ;; 3) V=EXPLORATORY ;; *) V=ERROR ;; esac
    [ "$kind" = g2 ] && { case $rc in 0) echo "ORACLE PASS ($ARCH)" ;; 1) echo "ORACLE FAIL ($ARCH)" ;; *) echo "ORACLE ERROR ($ARCH)" ;; esac; }
    return $rc
}

case "$TARGET" in all) archs=("${ALL_ARCHS[@]}") ;; *) archs=("$TARGET") ;; esac
overall=0; SUMMARY=()
for a in "${archs[@]}"; do
    V=?; run_arch "$a"; r=$?; [ "$r" -gt "$overall" ] && overall=$r; SUMMARY+=("$a=$V")
done
[ "${#archs[@]}" -le 1 ] || echo "oracle summary: ${SUMMARY[*]}"
exit "$overall"

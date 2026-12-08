#!/usr/bin/env bash
# tests/golden.sh - the one byte-identity (self-regression) gate for every supported architecture.
#
# Usage: golden.sh <arch|all> [--kind tf|tok] [--update --reason "<why the golden may change>"]
#   arch: qwen36 qwen4 qwen35-0.8b qwen35-2b inkling2 lfm25-dense lfm25-dense26 lfm25-moe8 lfm25-moe
#         (lfm25 = lfm25-moe8 + lfm25-moe; all = everything; lfm25-dense* only by name)
#   --kind tf    only the teacher-forced goldens (qwen36, lfm25-*): 128 greedy tokens + sha256 of every logit row,
#                tests/golden/{qwen35,lfm25_<mode>}.json, written by tools/lfm25_golden.py. Criteria unchanged from
#                the old verify_qwen_golden.sh / verify_lfm25_golden.sh (see the long comment in git history of the latter:
#                every config of an arch must reproduce the golden byte-for-byte; env-check fails on another GPU/nvcc).
#   --kind tok   only the greedy-token goldens (every arch): `--temp 0 --dump-tokens -c 1024 -n 64` for the prompts
#                hello+code and each config (spec / no-spec, drafter on/off), cmp-identical to tests/golden/tok/*.tok.
#   default      both kinds.
#
# Env: TUFF_BIN (default ./build/tuff), GPU_LOCK (flock file wrapped around every tuff process; do NOT also wrap the
#      whole script in the same lock), GOLDEN_JOBS (default 1: one `tuff --jobs` process per model key for lfm25 tf
#      goldens; 0 = two fresh processes per config), GOLDEN_KEEP=<dir> (keep per-config outputs), MODELS_ROOT / MODEL_*
#      (see tests/models.sh), PYTHON.
# Missing model file -> "GOLDEN SKIP (arch)" with the reason (exit 0 but loudly listed; never a silent pass).
# --update is the only way to change a golden; for lfm25-* it first requires `tests/oracle.sh <arch>` to pass.
# Exit: 0 pass/skip, 1 mismatch / incomplete run, 2 setup error.
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=tests/models.sh
. tests/models.sh

BIN="${TUFF_BIN:-./build/tuff}"
THR="tests/lfm25_gate_thresholds.txt"
PROMPT="Hello"
CPU_MISS_DEFAULT=1     # tuff default of LFM25_CPU_MISS on the expert-cache path (must match LFM25_CPU_MISS_DEFAULT)
TOK_N=64; TOK_CTX=1024
CODE_PROMPT="Write a Python function that parses a CSV file and returns the average of the second column."
LFM_ARCHS=(lfm25-moe8 lfm25-moe)  # dense lfm25-dense/lfm25-dense26 out of all/lfm25 (models gone, not current); still runnable by name
ALL_ARCHS=(qwen36 qwen4 qwen35-0.8b qwen35-2b inkling2 "${LFM_ARCHS[@]}")

locked() {
    local v
    v="$(sed -n "s/^$1=\\([^#[:space:]]*\\).*/\\1/p" "$THR" | head -1)"
    [ -n "$v" ] || { echo "Error: $1 missing in $THR" >&2; exit 1; }
    echo "$v"
}
[ -f "$THR" ] || { echo "Error: $THR missing" >&2; exit 1; }
N="$(locked N)"; CTX="$(locked CTX)"
GOLD_PY=("$PYTHON" -I tools/lfm25_golden.py)
gpu() { if [ -n "${GPU_LOCK:-}" ]; then flock "$GPU_LOCK" "$@"; else "$@"; fi; }

# Caller LFM25_* variables must not change what a config runs.
SCRUB=(); SCRUBBED=()
while IFS= read -r v; do
    case "$v" in LFM25_*) SCRUB+=(-u "$v"); SCRUBBED+=("$v") ;; esac
done < <(compgen -e)
[ "${#SCRUBBED[@]}" -eq 0 ] || echo "WARNING: scrubbed caller environment for tuff runs (unset): ${SCRUBBED[*]}" >&2

usage() { sed -n '2,8p' "$0" >&2; exit 2; }
TARGET=""; UPDATE=0; REASON=""; KIND=both
while [ $# -gt 0 ]; do
    case "$1" in
        --update) UPDATE=1 ;;
        --reason) shift; REASON="${1:-}" ;;
        --kind) shift; KIND="${1:-}"; case "$KIND" in tf|tok) ;; *) usage ;; esac ;;
        -*) echo "Unknown argument: $1" >&2; usage ;;
        *) [ -z "$TARGET" ] || usage; TARGET="$1" ;;
    esac
    shift
done
[ -n "$TARGET" ] || usage
[ "$UPDATE" -eq 0 ] || [ -n "$REASON" ] || { echo "Error: --update requires --reason \"<text>\"" >&2; exit 2; }
[ "$UPDATE" -eq 1 ] || [ -z "$REASON" ] || { echo "Error: --reason only makes sense with --update" >&2; exit 2; }
[ -x "$BIN" ] || { echo "Error: $BIN not found; build tuff first." >&2; exit 1; }

SCRATCH="$(mktemp -d /tmp/tuff_golden_run.XXXXXX)"
trap '[ -z "${GOLDEN_KEEP:-}" ] || { mkdir -p "$GOLDEN_KEEP"; cp -r "$SCRATCH"/. "$GOLDEN_KEEP"/; }; rm -rf "$SCRATCH"' EXIT

# arch_setup <arch> sets: MODEL_VAR MODEL, TF (1 = has a teacher-forced golden: GOLD GOLD_MODE REF TF_CONFIGS IS_MOE
# CACHE_ALWAYS NOJOBS ORACLE), TOK_CONFIGS. Config entry = "name|ENV=..;ENV=..|extra tuff args" (env and args optional).
arch_setup() {
    TF=0; IS_MOE=0; CACHE_ALWAYS=0; NOJOBS=0; ORACLE=""; TF_CONFIGS=(); TOK_CONFIGS=("default||"); TOK_ENV=""
    case "$1" in
        qwen36)
            MODEL_VAR=MODEL_QWEN36; TF=1; NOJOBS=1; GOLD=tests/golden/qwen35.json; GOLD_MODE=qwen35; REF=tests/ref_qwen35_128.txt
            TF_CONFIGS=("plain|TUFF_FILL_BUDGET=0")
            TOK_CONFIGS=("default||" "nospec||--no-spec") ;;
        # qwen4 and inkling2 token goldens are recorded and checked under TUFF_EXACT=1 (TOK_ENV): in default mode their greedy
        # tokens are NOT repeatable on one binary (measured on refactor-w0, 3 runs each, scratchpad/determinism/: inkling2 code and
        # dspark+hello differ between runs, qwen4 code differs between sessions; all 3/3 identical with TUFF_EXACT=1). Cause is
        # suspected async expert-cache admission timing; a default-mode golden would fail at random, so it is not recorded.
        qwen4)        MODEL_VAR=MODEL_QWEN4;      TOK_ENV="TUFF_EXACT=1"; TOK_CONFIGS=("default||" "mtp||--spec-mtp") ;;
        qwen35-0.8b)  MODEL_VAR=MODEL_QWEN35_08B ;;
        qwen35-2b)    MODEL_VAR=MODEL_QWEN35_2B ;;
        inkling2)     MODEL_VAR=MODEL_INK2;       TOK_ENV="TUFF_EXACT=1"   # see the qwen4 note above
            TOK_CONFIGS=("nodrafter|TUFF_DSPARK=none|"); [ -f "$MODEL_INK2_DSPARK" ] && TOK_CONFIGS+=("dspark|TUFF_DSPARK=$MODEL_INK2_DSPARK|") ;;
        lfm25-dense)
            MODEL_VAR=MODEL_LFM25_DENSE; TF=1; ORACLE=lfm25-dense; GOLD=tests/golden/lfm25_dense.json; GOLD_MODE=dense; REF=tests/ref_lfm25_dense_128.txt
            TF_CONFIGS=("graph=1|LFM25_CUDA_GRAPH=1" "graph=0|LFM25_CUDA_GRAPH=0"
                     "tf-batch4||--tf-batch 4" "tf-batch8-rollback||--tf-batch 8 --tf-rollback"
                     "spec-ngram||--spec-draft ngram" "spec-ngram-k7||--spec-draft ngram --spec-k 7") ;;
        lfm25-dense26)
            MODEL_VAR=MODEL_LFM25_DENSE26; TF=1; ORACLE=lfm25-dense26; GOLD=tests/golden/lfm25_dense26.json; GOLD_MODE=dense26; REF=tests/ref_lfm25_dense26_128.txt
            TF_CONFIGS=("graph=1|LFM25_CUDA_GRAPH=1" "graph=0|LFM25_CUDA_GRAPH=0") ;;
        lfm25-moe8)
            MODEL_VAR=MODEL_LFM25_MOE8; TF=1; IS_MOE=1; ORACLE=lfm25-moe8; GOLD=tests/golden/lfm25_moe8.json; GOLD_MODE=moe8; REF=tests/ref_lfm25_moe8_128.txt
            TF_CONFIGS=("graph=1|LFM25_CUDA_GRAPH=1" "graph=0|LFM25_CUDA_GRAPH=0"
                     "expert-cache|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=600"
                     "expert-cache-tiny|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300"
                     "expert-cache-tiny-alt|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_PREFETCH=1;LFM25_PINNED_EXPERTS=0;LFM25_CACHE_POLICY=lru"
                     "tf-batch4||--tf-batch 4"
                     "tf-batch4-rollback-cache|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300|--tf-batch 4 --tf-rollback"
                     "cpu-miss-tiny|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=1"
                     "upload-miss-tiny|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=0"
                     "upload-miss-tiny-alt|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=0;LFM25_PREFETCH=1;LFM25_PINNED_EXPERTS=0;LFM25_CACHE_POLICY=lru"
                     "cpu-miss-tiny-noadmit|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=1;LFM25_CPU_MISS_ADMIT=0"
                     "tf-batch4-cpu-miss|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=1;LFM25_CPU_MISS_ADMIT=0|--tf-batch 4"
                     "tf-batch4-rollback-cpu-miss|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=1|--tf-batch 4 --tf-rollback"
                     "spec-ngram-cpu-miss|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300;LFM25_CPU_MISS=1|--spec-draft ngram"
                     "spec-ngram||--spec-draft ngram"
                     "spec-ngram-cache|LFM25_FORCE_EXPERT_CACHE=1;LFM25_EXPERT_CACHE_MB=300|--spec-draft ngram") ;;
        lfm25-moe)
            MODEL_VAR=MODEL_LFM25_MOE; TF=1; IS_MOE=1; CACHE_ALWAYS=1; ORACLE=lfm25-moe; GOLD=tests/golden/lfm25_moe.json; GOLD_MODE=moe; REF=tests/ref_lfm25_moe_128.txt
            TF_CONFIGS=("graph=1|LFM25_CUDA_GRAPH=1" "graph=0|LFM25_CUDA_GRAPH=0" "prefetch|LFM25_PREFETCH=1"
                     "tf-batch4||--tf-batch 4" "spec-ngram||--spec-draft ngram"
                     "cpu-miss|LFM25_CPU_MISS=1" "upload-miss|LFM25_CPU_MISS=0" "upload-miss-prefetch|LFM25_CPU_MISS=0;LFM25_PREFETCH=1" "cpu-miss-noadmit|LFM25_CPU_MISS=1;LFM25_CPU_MISS_ADMIT=0"
                     "tf-batch4-cpu-miss|LFM25_CPU_MISS=1|--tf-batch 4" "spec-ngram-cpu-miss|LFM25_CPU_MISS=1|--spec-draft ngram") ;;
        *) echo "Unknown arch: $1 (${ALL_ARCHS[*]} | lfm25 | all)" >&2; exit 2 ;;
    esac
    MODEL="${!MODEL_VAR}"
}

# split_entry <entry>: sets name, envs (space separated), xargs_.
split_entry() {
    local entry="$1" rest
    name="${entry%%|*}"; rest="${entry#*|}"
    envs="${rest%%|*}"; envs="${envs//;/ }"
    if [[ "$rest" == *"|"* ]]; then xargs_="${rest#*|}"; else xargs_=""; fi
}
q() { local s="${1//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }   # quote for a tuff jobs line

# --------------------------------------------------------------------------------------- teacher-forced kind
# Every config does a greedy `--dump-tokens` run and a teacher-forced `--dump-logits` run (files tokens logits err1 err2 rc1 rc2):
#   GOLDEN_JOBS=1 (default, lfm25): ONE tuff --jobs process per model key ("plain", "force" = LFM25_FORCE_EXPERT_CACHE=1 on a
#   <=32-expert MoE changes the weight upload); GOLDEN_JOBS=0 or NOJOBS archs: two fresh processes per config.
config_key() { if [ "$IS_MOE" -eq 1 ] && [ "$CACHE_ALWAYS" -eq 0 ] && [[ " $1 " == *" LFM25_FORCE_EXPERT_CACHE=1 "* ]]; then echo force; else echo plain; fi; }

exec_procs() {  # <dir> <env-string> [extra tuff args]
    local dir="$1" e="$2" xa="${3:-}"
    mkdir -p "$dir"
    # shellcheck disable=SC2086
    gpu env ${SCRUB[@]+"${SCRUB[@]}"} $e "$BIN" --model "$MODEL" --prompt "$PROMPT" -c "$CTX" -n "$N" --temp 0 --dump-tokens $xa \
        > "$dir/tokens" 2> "$dir/err1"; echo $? > "$dir/rc1"
    # shellcheck disable=SC2086
    gpu env ${SCRUB[@]+"${SCRUB[@]}"} $e "$BIN" --model "$MODEL" --prompt "$PROMPT" -c "$CTX" -n "$N" --temp 0 \
        --teacher-force "$REF" --dump-logits "$dir/logits" $xa > /dev/null 2> "$dir/err2"; echo $? > "$dir/rc2"
}

exec_jobs() {  # <arch>
    local arch="$1" key entry jf dir
    for key in plain force; do
        jf="$SCRATCH/$arch-$key.jobs"; : > "$jf"
        for entry in "${TF_CONFIGS[@]}"; do
            split_entry "$entry"
            [ "$(config_key "$envs")" = "$key" ] || continue
            dir="$SCRATCH/$arch-$name"; rm -rf "$dir"; mkdir -p "$dir"
            printf '%s --prompt %s -c %s -n %s --temp 0 --dump-tokens %s --out %s --err %s --status %s\n' \
                "$envs" "$(q "$PROMPT")" "$CTX" "$N" "$xargs_" "$dir/tokens" "$dir/err1" "$dir/rc1" >> "$jf"
            printf '%s --prompt %s -c %s -n %s --temp 0 --teacher-force %s --dump-logits %s %s --out %s --err %s --status %s\n' \
                "$envs" "$(q "$PROMPT")" "$CTX" "$N" "$REF" "$dir/logits" "$xargs_" "$dir/out2" "$dir/err2" "$dir/rc2" >> "$jf"
        done
        [ -s "$jf" ] || continue
        # runner exit code ignored on purpose (teacher-forced exit 1 is accepted); a missing status file = job never ran
        gpu env ${SCRUB[@]+"${SCRUB[@]}"} "$BIN" --model "$MODEL" --jobs "$jf" > /dev/null 2> "$SCRATCH/$arch-$key.runner.err" || true
    done
}

exec_all() {  # <arch>
    local entry
    if [ "${GOLDEN_JOBS:-1}" = 0 ] || [ "$NOJOBS" -eq 1 ]; then
        for entry in "${TF_CONFIGS[@]}"; do split_entry "$entry"; rm -rf "$SCRATCH/$1-$name"; exec_procs "$SCRATCH/$1-$name" "$envs" "$xargs_"; done
    else
        exec_jobs "$1"
    fi
}

# verify_config <dir> <env-string>: a complete tuff output? Greedy: exit 0 and N tokens. Teacher-forced: exit 0 or 1 (tuff's own
# strict 128/128 check) AND the result banner AND a logits file of the exact size. Expert-cache / cpu-miss lines must appear iff
# the config says so (effective-path check).
verify_config() {
    local dir="$1" e="$2" rc cache_want=0 rc1 rc2
    rc1="$(cat "$dir/rc1" 2>/dev/null || echo missing)"; rc2="$(cat "$dir/rc2" 2>/dev/null || echo missing)"
    if [ "$IS_MOE" -eq 1 ] && { [ "$CACHE_ALWAYS" -eq 1 ] || [[ " $e " == *" LFM25_FORCE_EXPERT_CACHE=1 "* ]]; }; then cache_want=1; fi
    [ "$rc1" = 0 ] || { tail -5 "$dir/err1" >&2; echo "greedy run failed (exit $rc1)" >&2; return 1; }
    [ "$(wc -l < "$dir/tokens")" -eq "$N" ] || { echo "greedy run produced $(wc -l < "$dir/tokens") tokens, want $N" >&2; return 1; }
    rc="$rc2"
    if [ "$rc" != 0 ] && [ "$rc" != 1 ]; then tail -5 "$dir/err2" >&2; echo "teacher-forced run exited $rc" >&2; return 1; fi
    grep -q "Teacher-Forced Verification Result" "$dir/err2" || { tail -5 "$dir/err2" >&2; echo "teacher-forced run printed no result banner" >&2; return 1; }
    [ -s "$dir/logits" ] || { tail -5 "$dir/err2" >&2; echo "teacher-forced run produced no logits" >&2; return 1; }
    local vocab want got x has cpu_want="$CPU_MISS_DEFAULT" cm
    vocab="$(od -An -tu4 -j12 -N4 "$dir/logits" | xargs)"
    want=$((16 + N * vocab * 4)); got="$(stat -c %s "$dir/logits")"
    [ "$got" -eq "$want" ] || { echo "logits file is $got bytes, want $want" >&2; return 1; }
    [[ " $e " == *" LFM25_CPU_MISS=1 "* ]] && cpu_want=1
    [[ " $e " == *" LFM25_CPU_MISS=0 "* ]] && cpu_want=0
    for x in err1 err2; do
        has=0; grep -q '^\[LFM25 CACHE\] [0-9]* slots' "$dir/$x" && has=1
        [ "$has" -eq "$cache_want" ] || { echo "effective path mismatch ($x): expert cache expected=$cache_want seen=$has" >&2; return 1; }
        cm=none
        grep -q '^\[LFM25 CACHE\] cpu-miss: ON' "$dir/$x" && cm=1
        grep -q '^\[LFM25 CACHE\] cpu-miss: OFF' "$dir/$x" && cm=0
        if [ "$cache_want" -eq 1 ]; then
            [ "$cm" = "$cpu_want" ] || { echo "effective path mismatch ($x): cpu-miss expected=$cpu_want seen=$cm" >&2; return 1; }
        else
            [ "$cm" = none ] || { echo "effective path mismatch ($x): cpu-miss line without the expert cache" >&2; return 1; }
        fi
    done
    return 0
}

check_tf() {  # <arch> -> 0 pass, 1 fail, 2 setup error
    local arch="$1" rc=0 entry
    [ -f "$REF" ] || { echo "[golden] $arch: setup error - $REF missing"; return 2; }
    if [ ! -f "$GOLD" ]; then echo "[golden] $arch: FAIL - $GOLD missing (create it with: $0 $arch --kind tf --update --reason \"...\")"; return 1; fi
    # the old qwen gate never ran env-check (only lfm25 did); criteria kept as they were
    if [ -n "$ORACLE" ]; then "${GOLD_PY[@]}" env-check --golden "$GOLD" --model "$MODEL" --ref "$REF" --tuff-bin "$BIN" || return 1; fi
    exec_all "$arch"
    for entry in "${TF_CONFIGS[@]}"; do
        split_entry "$entry"
        if ! verify_config "$SCRATCH/$arch-$name" "$envs"; then echo "[golden] $arch $name: tuff run incomplete -> FAIL"; rc=1; continue; fi
        "${GOLD_PY[@]}" check --golden "$GOLD" --config "$name" --tokens "$SCRATCH/$arch-$name/tokens" --logits "$SCRATCH/$arch-$name/logits" || rc=1
        [ -z "${GOLDEN_KEEP:-}" ] && rm -f "$SCRATCH/$arch-$name/logits"
    done
    return "$rc"
}

update_tf() {  # <arch>
    local arch="$1" entry first="" names=""
    echo "[golden] $arch: update requested (reason: $REASON)"
    if [ -n "$ORACLE" ]; then
        echo "[golden] $arch: step 1/3 - full oracle gate must pass first"
        TUFF_BIN="$BIN" tests/oracle.sh "$ORACLE" || { echo "[golden] $arch: REFUSED - oracle gate did not pass; a golden is never recorded from a failing build"; return 1; }
    fi
    echo "[golden] $arch: step 2/3 - all configurations must agree byte-for-byte"
    exec_all "$arch"
    for entry in "${TF_CONFIGS[@]}"; do
        split_entry "$entry"
        verify_config "$SCRATCH/$arch-$name" "$envs" || { echo "[golden] $arch $name: tuff run incomplete - REFUSED"; return 1; }
        names="${names:+$names,}$name"
        if [ -z "$first" ]; then first="$name"
        else
            cmp -s "$SCRATCH/$arch-$first/tokens" "$SCRATCH/$arch-$name/tokens" && cmp -s "$SCRATCH/$arch-$first/logits" "$SCRATCH/$arch-$name/logits" \
                || { echo "[golden] $arch: REFUSED - $name differs from $first (tokens or logits)"; return 1; }
            echo "[golden] $arch: $name == $first (tokens and logits byte-identical)"
        fi
    done
    echo "[golden] $arch: step 3/3 - writing $GOLD"
    mkdir -p tests/golden
    "${GOLD_PY[@]}" write --out "$GOLD" --mode "$GOLD_MODE" --model "$MODEL" --ref "$REF" --tuff-bin "$BIN" \
        --prompt "$PROMPT" --ctx "$CTX" -n "$N" --tokens "$SCRATCH/$arch-$first/tokens" \
        --logits "$SCRATCH/$arch-$first/logits" --reason "$REASON" --configs "$names"
}

# ------------------------------------------------------------------------------------------- greedy-token kind
# tok_cases: runs every (config, prompt); each output in $SCRATCH/tok-<arch>/<cfg>.<prompt>.tok (+ .err). Compare or record.
tok_run() {  # <arch> <check|record>
    local arch="$1" mode="$2" entry p pn f g rc=0 tdir="tests/golden/tok"
    mkdir -p "$SCRATCH/tok-$arch"; [ "$mode" = record ] && mkdir -p "$tdir"
    for entry in "${TOK_CONFIGS[@]}"; do
        split_entry "$entry"
        for pn in hello code; do
            p="$PROMPT"; [ "$pn" = code ] && p="$CODE_PROMPT"
            f="$SCRATCH/tok-$arch/$name.$pn.tok"; g="$tdir/$arch.$name.$pn.tok"
            # shellcheck disable=SC2086
            gpu env ${SCRUB[@]+"${SCRUB[@]}"} $TOK_ENV $envs timeout 900 "$BIN" --model "$MODEL" --prompt "$p" -c "$TOK_CTX" -n "$TOK_N" --temp 0 --dump-tokens $xargs_ \
                > "$f" 2> "$f.err"
            local r=$?
            if [ $r -ne 0 ] || [ ! -s "$f" ]; then tail -3 "$f.err" >&2; echo "[golden] $arch $name/$pn: tuff run failed (exit $r) -> FAIL"; rc=1; continue; fi
            if [ "$mode" = record ]; then cp "$f" "$g"; echo "[golden] $arch $name/$pn: recorded $(wc -l < "$g") tokens -> $g"; continue; fi
            if [ ! -f "$g" ]; then echo "[golden] $arch $name/$pn: FAIL - $g missing (record with: $0 $arch --kind tok --update --reason \"...\")"; rc=1
            elif cmp -s "$f" "$g"; then echo "[golden] $arch $name/$pn: $(wc -l < "$f") tokens byte-identical -> PASS"
            else echo "[golden] $arch $name/$pn: tokens differ from $g (first diff line $(cmp "$f" "$g" 2>&1 | sed -n 's/.*line \([0-9]*\).*/\1/p')) -> FAIL"; rc=1; fi
        done
    done
    return "$rc"
}

# ------------------------------------------------------------------------------------------------------ driver
run_arch() {  # <arch> -> sets verdict word in V
    local arch="$1" rc=0 r
    arch_setup "$arch"
    if ! need_model "$MODEL_VAR"; then echo "GOLDEN SKIP ($arch)"; V=SKIP; return 0; fi
    if [ "$arch" = inkling2 ] && [ ! -f "$MODEL_INK2_DSPARK" ]; then echo "SKIP MODEL_INK2_DSPARK: $MODEL_INK2_DSPARK not found (inkling2 dspark config not run)"; fi
    if [ "$UPDATE" -eq 1 ]; then
        [ "$TF" -eq 1 ] && [ "$KIND" != tok ] && { update_tf "$arch" || rc=1; }
        [ "$rc" -eq 0 ] && [ "$KIND" != tf ] && { tok_run "$arch" record || rc=1; }
        if [ $rc -eq 0 ]; then echo "GOLDEN UPDATED ($arch) - this is not a pass"; V=UPDATED; else echo "GOLDEN FAIL ($arch) - update refused/failed"; V=FAIL; fi
        return $rc
    fi
    if [ "$TF" -eq 1 ] && [ "$KIND" != tok ]; then check_tf "$arch"; r=$?; [ $r -gt $rc ] && rc=$r; fi
    if [ "$KIND" != tf ]; then tok_run "$arch" check || { [ $rc -lt 1 ] && rc=1; }; fi
    case $rc in 0) echo "GOLDEN PASS ($arch)"; V=PASS ;; 1) echo "GOLDEN FAIL ($arch)"; V=FAIL ;; *) echo "GOLDEN ERROR ($arch)"; V=ERROR ;; esac
    return $rc
}

case "$TARGET" in all) archs=("${ALL_ARCHS[@]}") ;; lfm25) archs=("${LFM_ARCHS[@]}") ;; *) archs=("$TARGET") ;; esac
overall=0; SUMMARY=()
for a in "${archs[@]}"; do
    V=?; run_arch "$a"; r=$?; [ "$r" -gt "$overall" ] && overall=$r
    SUMMARY+=("$a=$V")
done
if [ "${#archs[@]}" -gt 1 ]; then echo "golden summary: ${SUMMARY[*]}"; fi
exit "$overall"

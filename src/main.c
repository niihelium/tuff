#include "model.h"
#include "engine.h"
#include "gpu.h"
#include "tokenizer.h"
#include "tuff_exact.h"
#include "chat.h"
#include "drafter.h"
#include "cupti_profiler.h"
#include "tuff_vtable.h"
#include "lfm25.h"
#include "qwen4.h"
#include "qwen4_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <omp.h>
#include <sys/resource.h>
#include <unistd.h>
#include <fcntl.h>
#include <ctype.h>
#include <limits.h>
#include "lfm25_model.h"
#include "lfm25_engine.h"
#include "inkling2_model.h"
#include "inkling2_engine.h"
#include "dflash.h"
#include "inkling2_dspark.h"
#include "inkling2_spec_policy.h"
#include "qwen35.h"

#define TF_MAX_BATCH 8   // == LFM25_MAX_BATCH

// --prompt-file: read the whole prompt into a heap buffer (the process is a CLI; the buffer
// lives for the rest of the run, exactly like argv).
static char *read_prompt_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[Tuff] ERROR: cannot open --prompt-file %s\n", path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char*)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = 0;
    return buf;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model <path_to_gguf> [options]\n"
        "\n"
        "Options:\n"
        "  --model <path>              model GGUF path\n"
        "  --prompt, -p <str>          prompt string for single generation\n"
        "  --prompt-file <path>        read the prompt from a UTF-8 file (avoids the ARG_MAX limit)\n"
        "  -c, --ctx-size, --max-seq   maximum context sequence length (default: 4096)\n"
        "  --fill-ram, --fill-vram     inflate context to maximize VRAM utilization\n"
        "  -n <tokens>                 number of tokens to generate (default: 128)\n"
        "  --warmup <tokens>           warmup tokens (default: 32)\n"
        "  --runs <n>                  benchmark runs (default: 3)\n"
        "  --tf-batch <B>              with --teacher-force: feed the reference in chunks of B tokens (LFM2.5 batched forward)\n"
        "  --prefill-batch <N>         LFM2.5: feed the prompt through the batched forward in chunks of N (1..8, default 8; 1 = token by token;\n"
        "                              env LFM25_PREFILL_BATCH sets the default). Byte-identical. TUFF_TIMING=1 prints the prefill tok/s\n"
        "  --tf-rollback               with --tf-batch B>=2: roll back to 1+(chunk%%B) tokens after every chunk and re-feed\n"
        "\n"
        "Job runner (LFM2.5 engines): load the model once, run many jobs\n"
        "  --jobs <file>               one job per line: [NAME=value ...] <tuff arguments> [--out <f>] [--err <f>] [--status <f>];\n"
        "                              other arguments on this command line are defaults for every job; reloads the model only when\n"
        "                              the model path or LFM25_FORCE_EXPERT_CACHE (on <=32-expert MoE) changes. Env: TUFF_TIMING=1\n"
        "                              prints per-phase wall times.\n"
"\n"
        "Interactive TUI Chat Options:\n"
        "  --chat, -i, --interactive   launch interactive terminal chat mode\n"
        "  --system <prompt>           system prompt\n"
        "  --log, --log-file <path>    log conversation to markdown file\n"
        "\n"
        "Speculative Decoding Options:\n"
        "  --spec-draft <mode>         speculation draft: ngram, mtp, ngram+mtp, external\n"
        "  --spec-ngram <n>            n-gram order for ngram draft (default: 3)\n"
        "  --spec-ngram-min <n>        minimum n-gram fallback order (default: 2)\n"
        "  --spec-k <K>                LFM engines: max draft tokens per verify step, 1..7 (default: 4; LFM25_SPEC_K=<k> fixes k)\n"
        "  --spec-mtp                  enable MTP head speculation\n"
        "  --spec <N>                  Qwen4 MTP verify-window drafts per check (1..4; enables --spec-mtp)\n"
        "Memory / KV Cache Options:\n"
        "  --kv-quant <mode>           KV cache quant mode: f32 (native), q8_0/int8, q4_0\n"
        "  --ple-io <mode>             PLE/ngram table I/O: lazy (default), mmap, ram (prefault)\n"
        "\n"
        "Diagnostic / Benchmark Options:\n"
        "  --inspect                   print model/hparam inventory and exit\n"
        "  --bench-dense-batch         time dense Q8_0 projections\n"
        "  --dump-tokens               oracle mode: print token IDs to stdout\n"
        "  --dump-logits <path>        numeric-gate mode: dump final logit vectors\n"
        "  --teacher-force <file>      feed reference token IDs, report per-step top-1 agreement\n"
        "                              (with --dump-logits: also dump every step's logits)\n"
        "\n"
        "Environment:\n"
        "  TUFF_KV_QUANT=<mode>     KV cache quant: f32, q8_0 (default), q4_0\n"
        "  TUFF_EXACT=1             force bit-exact reference kernels; unset/0 uses fast path\n"
        "  TUFF_EXPERT_SLOTS=<n>    override expert cache pool slot count\n"
        "  TUFF_VRAM_MARGIN_MB=<n>  safety headroom in MiB (default: 256)\n",
        prog);
}

// ---------------------------------------------------------------------------
// P0: cached TUFF_EXACT flag (declared in include/tuff_exact.h).
// getenv() is a linear scan of environ, so it is read exactly once and cached. The benign
// race on first touch is harmless: every racing reader computes the same value.
static int g_tuff_exact = -1;
static int g_tuff_chunk_prefill = -1;
// --jobs mode re-reads TUFF_EXACT / TUFF_CHUNK_PREFILL for every job (the job may set it).
static void tuff_exact_reset(void) {
    g_tuff_exact = -1;
    g_tuff_chunk_prefill = -1;
}

static int chunk_prefill_enabled(void) {
    int v = g_tuff_chunk_prefill;
    if (v < 0) {
        const char *e = getenv("TUFF_CHUNK_PREFILL");
        v = (!e || e[0] == '\0' || strcmp(e, "0") != 0) ? 1 : 0;
        g_tuff_chunk_prefill = v;
    }
    return v;
}

int tuff_exact(void) {
    int v = g_tuff_exact;
    if (v < 0) {
        const char *e = getenv("TUFF_EXACT");
        v = (e && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
        g_tuff_exact = v;
    }
    return v;
}

// ---------------------------------------------------------------------------
// P0: final-logit capture sink (declared in include/tuff_exact.h).
// Disarmed by default; tuff_logit_capture() then costs a single predicate.
static float   *g_logit_buf = NULL;   // NULL => capture disabled
static uint32_t g_logit_cap = 0;      // allocated floats
static uint32_t g_logit_n   = 0;      // floats in the last captured vector (0 => none pending)
static int      g_logit_on  = 0;

int tuff_logit_capture_enable(int on) {
    g_logit_on = on ? 1 : 0;
    g_logit_n = 0;
    if (!g_logit_on) {
        free(g_logit_buf);
        g_logit_buf = NULL;
        g_logit_cap = 0;
    }
    return 0;
}

int tuff_logit_capture_is_enabled(void) {
    return g_logit_on;
}

void tuff_logit_capture(const float *logits, uint32_t n) {
    if (!g_logit_on || !logits || n == 0) return;
    if (n > g_logit_cap) {
        float *nb = (float*)realloc(g_logit_buf, (size_t)n * sizeof(float));
        if (!nb) {
            fprintf(stderr, "[Tuff] FATAL: out of memory capturing %u logits\n", n);
            exit(EXIT_FAILURE);
        }
        g_logit_buf = nb;
        g_logit_cap = n;
    }
    memcpy(g_logit_buf, logits, (size_t)n * sizeof(float));
    g_logit_n = n;
}

// Consumes the pending vector: returns NULL if no capture happened since the previous take,
// which is how --dump-logits detects a missing engine-side hook instead of writing zeros.
const float* tuff_logit_capture_take(uint32_t *n_out) {
    uint32_t n = g_logit_n;
    g_logit_n = 0;
    if (n_out) *n_out = n;
    return n ? g_logit_buf : NULL;
}

// getrusage ru_maxrss is in KB on Linux.
static double rss_mib(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1.0;
    return (double)ru.ru_maxrss / 1024.0;
}

// Read current VmRSS from /proc/self/status (MiB). -1 if unavailable.
static double vmrss_mib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char line[256];
    double vmrss = -1.0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %lf kB", &vmrss) == 1) {
            vmrss /= 1024.0;
            break;
        }
    }
    fclose(f);
    return vmrss;
}

// ---------------------------------------------------------------------------------------------------------------
// Job runner infrastructure (`tuff --jobs <file>`): one process loads the model once and runs many jobs.
// ---------------------------------------------------------------------------------------------------------------
static int         g_in_jobs = 0;        // 1 while inside the --jobs runner (exit() must not take the runner down silently)
static const char *g_cur_status = NULL;  // --status path of the running job

// exit() for fatal conditions inside a run: in jobs mode the job's exit code is recorded (last stderr line + status file)
// before the whole runner terminates (a fatal engine error leaves CUDA state we do not trust for the next job).
static void job_exit(int code) {
    if (g_in_jobs) {
        fflush(stdout);
        fprintf(stderr, "JOB_EXIT=%d\n", code);
        if (g_cur_status) { FILE *f = fopen(g_cur_status, "w"); if (f) { fprintf(f, "%d\n", code); fclose(f); } }
    }
    exit(code);
}

// TUFF_TIMING=1: one line per phase on stderr, "[Tuff timing] <phase>: <seconds since the previous mark> (t=<seconds since job start>)".
static int    g_tm_on = 0;
static double g_tm_last = 0.0, g_tm_start = 0.0;

static double tm_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void tm_reset(void) {
    const char *e = getenv("TUFF_TIMING");
    g_tm_on = e && e[0] == '1';
    g_tm_start = g_tm_last = tm_mono();
}

static void tm_mark(const char *what) {
    if (!g_tm_on) return;
    double now = tm_mono();
    fprintf(stderr, "[Tuff timing] %s: %.3f s (t=%.3f)\n", what, now - g_tm_last, now - g_tm_start);
    g_tm_last = now;
}

// Seconds since this process was started (dynamic loading + static init + CUDA runtime load happen before main()).
static double proc_age_sec(void) {
    FILE *f = fopen("/proc/self/stat", "r");
    if (!f) return -1.0;
    char buf[1024];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = 0;
    const char *p = strrchr(buf, ')');
    if (!p) return -1.0;
    unsigned long long start = 0;
    int field = 3;   // fields after "(comm)" start at 3 (state)
    for (p += 2; *p && field < 22; ++p) if (*p == ' ') field++;
    if (sscanf(p, "%llu", &start) != 1) return -1.0;
    FILE *u = fopen("/proc/uptime", "r");
    if (!u) return -1.0;
    double up = 0.0;
    int ok = fscanf(u, "%lf", &up);
    fclose(u);
    if (ok != 1) return -1.0;
    return up - (double)start / (double)sysconf(_SC_CLK_TCK);
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt prefill (Task 7.1). Feeds toks[0..n) at positions pos0.. and returns what the LAST engine_forward_token of the
// plain loop would have returned (the argmax after the last prompt token), or -1 on error. With a batched forward
// (LFM2.5) the prompt goes through engine_forward_batch in chunks of up to `chunk` (<= 8) tokens; that path is
// byte-identical per token to engine_forward_token (same per-(row, column) accumulation order, sequential conv
// recurrence), and leaves the same KV/conv state. Qwen4 has a dedicated engine_prefill that batches every prompt token
// except the last through the trunk without the LM head, then runs the final token normally; it is used even for short
// prompts and is not subject to the generic chunk<=8 cap. When the logit sink is armed, the logits of the last prompt
// position are delivered to it exactly as the single-token path does (forward_batch itself does not capture), so the
// dedicated prefill is bypassed and the batched path still captures the last row. A one-token prompt and engines without
// forward_batch use the plain single-token loop (which is also the CUDA-graphed path).
// TUFF_TIMING=1 prints one line with the time and tok/s.
// ---------------------------------------------------------------------------------------------------------------
static int32_t prefill(const engine_vtable_t *vt, void *eng, const int32_t *toks, int n, int pos0, int chunk, bool prefill_batch_explicit, uint32_t vocab) {
    double t0 = tm_mono();
    int32_t last = toks[0];
    const int cap = tuff_logit_capture_is_enabled() && vocab > 0;
    const bool qwen4 = (vt->arch == TUFF_ARCH_QWEN4_MOE || vt->arch == TUFF_ARCH_QWEN4EXP_MOE);
    const int engine_prefill_min_n = qwen4 ? 2 : 16;
    if (!prefill_batch_explicit && n >= engine_prefill_min_n && vt->engine_prefill != NULL && !cap && !tuff_exact() && chunk_prefill_enabled()) {
        last = vt->engine_prefill(eng, toks, n, pos0);
        if (last < 0) {
            fprintf(stderr, "[Tuff] FATAL: engine_prefill failed (n=%d, pos0=%d)\n", n, pos0);
            return -1;
        }
        if (g_tm_on) {
            double dt = tm_mono() - t0;
            fprintf(stderr, "[Tuff timing] prefill: %d tokens, chunked, %.3f s (%.1f tok/s)\n", n, dt, dt > 0 ? n / dt : 0.0);
        }
        return last;
    }
    // The generic chunked path is capped at 8 rows; Qwen4_engine_forward_batch applies
    // its own (much larger, env-tunable) max_batch and splits safely, so do not clamp it.
    if (!qwen4 && chunk > 8) chunk = 8;
    if (chunk < 2 || n < 2 || !vt->engine_forward_batch) {
        for (int i = 0; i < n; ++i) {
            last = vt->engine_forward_token(eng, toks[i], pos0 + i);
            if (last < 0) { fprintf(stderr, "[Tuff] FATAL: engine_forward_token failed at position %d\n", pos0 + i); return -1; }
        }
        chunk = 1;
    } else {
        float *rows = cap ? (float*)malloc((size_t)chunk * vocab * sizeof(float)) : NULL;
        if (cap && !rows) { fprintf(stderr, "[Tuff] FATAL: out of memory for prefill logits\n"); return -1; }
        int32_t am[8];
        for (int p = 0; p < n; p += chunk) {
            int c = n - p < chunk ? n - p : chunk;
            int is_last = (p + c == n);
            if (vt->engine_forward_batch(eng, toks + p, c, pos0 + p, am, (cap && is_last) ? rows : NULL) != 0) {
                fprintf(stderr, "[Tuff] FATAL: engine_forward_batch failed at prefill position %d (n=%d)\n", pos0 + p, c);
                free(rows);
                return -1;
            }
            if (c > 1 && inkling2_dspark_active()) {
                inkling2_dspark_commit_stage(c, pos0 + p, 0);
            }
            last = am[c - 1];
            if (cap && is_last) tuff_logit_capture(rows + (size_t)(c - 1) * vocab, vocab);
        }
        free(rows);
    }
    if (g_tm_on) {
        double dt = tm_mono() - t0;
        fprintf(stderr, "[Tuff timing] prefill: %d tokens, batch %d, %.3f s (%.1f tok/s)\n", n, chunk, dt, dt > 0 ? n / dt : 0.0);
    }
    return last;
}

// ---------------------------------------------------------------------------------------------------------------
// Lossless n-gram (prompt-lookup) speculative decoding for the LFM2.5 engines (Task 5.2). Greedy only.
// Draft = continuation of the most recent earlier occurrence of the last n tokens (n = nmax..nmin) of the token
// history; verification = one engine_forward_batch([t, d1..dk]) whose per-position argmax is bit-identical to k+1
// consecutive forward_token calls, so the emitted stream equals the non-speculative one exactly. A step without a
// draft uses the (CUDA-graphed) engine_forward_token, never forward_batch(1).
// Adaptive-k policy (LFM25_SPEC_K=<1..7> fixes k instead): with a draft of length dl and a per-position acceptance
// estimate p (EMA of accepted/attempted per match-length bucket, with a prior), choose k in 0..dl maximising
//   throughput(k) = (1 + p + p^2 + ... + p^k) / cost(k+1 tokens in one batch)      (k >= 1)
//   throughput(0) = 1 / cost(one graphed single token)
// where cost() is a table measured once at startup. Ties and no-gain cases choose k = 0 (no speculation).
// ---------------------------------------------------------------------------------------------------------------

#define SPEC_KMAX 7
#define SPEC_NBUCKET 6
#define SPEC_DECAY 0.85
#define SPEC_PRIOR_W 2.0
static const double SPEC_PRIOR_P[SPEC_NBUCKET] = {0.35, 0.45, 0.55, 0.70, 0.85, 0.92};

// Qwen-MoE DFlash profitability policy (no CLI flags or environment switches by design). It compares the measured
// full-step cost of the ordinary forward with the measured full-step cost of one exact DFlash verification step
// (draft + verify + commit + rollback), both in seconds per emitted token, and bypasses verification when it does
// not pay. Only full-capacity DFlash steps are timing samples: a shortened final draft or a step without output/
// context room to use the whole configured cap is never folded into an estimate.
#define QWEN_CAL_SINGLE_STEPS 4     // initial calibration: ordinary single-token steps
#define QWEN_CAL_SPEC_STEPS   4     // initial calibration: full-capacity speculative steps
#define QWEN_WINDOW_STEPS     4     // enabled mode: disjoint speculative timing window
#define QWEN_PROBE_SINGLE     2     // enabled mode: ordinary probe steps per 128 emitted tokens
#define QWEN_PROBE_SPEC       4     // bypass mode: speculative probe steps per 128 emitted tokens
#define QWEN_PROBE_TOKENS   128     // emitted tokens outside a probe that trigger the next probe
#define QWEN_EMA_WINDOW    0.25     // EMA weight of a folded 4-step window (speculative estimate)
#define QWEN_EMA_SINGLE    0.05     // EMA weight of one bypassed ordinary step (single estimate)
#define QWEN_CAL_MARGIN    0.03     // calibration enables only if spec seconds/token is >= 3% lower
#define QWEN_DISABLE_RATIO 1.02     // enabled mode disables above this x single seconds/token
#define QWEN_ENABLE_RATIO  0.97     // bypass mode re-enables below this x single seconds/token
#define QWEN_PHASE_CAL_SINGLE  1    // 4 ordinary steps
#define QWEN_PHASE_CAL_SPEC    2    // 4 full-capacity speculative steps
#define QWEN_PHASE_READY       3    // calibrated: steady-state enable/bypass decision
#define QWEN_PHASE_PROBE_SINGLE 4   // enabled-mode probe: 2 ordinary steps
#define QWEN_PHASE_PROBE_SPEC   5   // bypass-mode probe: 4 full-capacity speculative steps

static double g_spec_cost[SPEC_KMAX + 2];   // [1] = graphed single token, [n] = forward_batch(n), seconds
static int    g_spec_cost_measured = 0;

typedef struct {
    const engine_vtable_t *vt;
    void *eng;
    int32_t *hist;
    int n_hist, cap;
    int nmax, nmin, kmax, k_fixed, ctx;
    double acc[SPEC_NBUCKET], att[SPEC_NBUCKET];
    double gain, t_first;   // guard: seconds saved (+) / lost (-) by batch steps vs single-token decoding
    unsigned long long guarded, n_single;
    double m1, mb;   // live cost scales (EMA): m1 = measured/table single-token time; mb = measured batch time / (table batch time x m1)
    unsigned long long steps, drafted, accepted, no_spec_with_draft, hist_k[SPEC_KMAX + 1];
    // Phase Q3: Dynamic Long Block & Sticky Hold
    int copy_full_accept_streak;
    int copy_sticky_hold;
    int k_long;
    int k_cap;   // hard cap on k from the engine (-1 none): Qwen's lossless verify is two tokens
    // Qwen-MoE DFlash profitability policy. Scoped to TUFF_ARCH_QWEN35MOE with the DFlash drafter active, exact
    // verify available and k_fixed == 0; every other architecture/branch keeps its existing policy untouched.
    int qwen_arch;                     // 1 = spec_set_engine_cap identified TUFF_ARCH_QWEN35MOE
    int qwen_adaptive;                 // 1 = the adaptive DFlash policy drives this run's steps
    int qwen_phase;                    // calibration / probe phase (QWEN_PHASE_*)
    int qwen_probe_left;               // samples the current calibration/probe phase still owes
    int qwen_enabled;                  // policy decision: 1 = speculative steps, 0 = bypass verification
    int qwen_single_valid;             // a single-token estimate exists
    int qwen_spec_valid;               // a speculative estimate exists (calibration supplied one)
    double qwen_single_spt;            // single-step mean elapsed seconds per emitted token
    double qwen_spec_spt;              // speculative mean seconds per emitted token = accumulated elapsed / emitted
    double qwen_cal_t;                 // single-sample accumulator: elapsed seconds
    unsigned long long qwen_cal_n;     // single-sample accumulator: emitted tokens
    double qwen_win_t;                 // bounded window: speculative seconds
    unsigned long long qwen_win_n;     // bounded window: emitted tokens
    int qwen_win_steps;                // bounded window: speculative steps
    int qwen_since_probe;              // emitted tokens outside a probe since the last probe started
    unsigned long long qwen_bypass;    // ordinary steps taken by the policy while a full-capacity draft existed
    unsigned long long qwen_switches;  // enable/disable transitions of the policy decision
    // Inkling-2 H74 cost-aware adaptive DSpark + suffix lookup policy.
    int ink_adapt;
    inkling2_spec_policy_t *ink_policy;
} spec_t;

static int spec_cmp_double(const void *a, const void *b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

// Static cost table (also the fallback whenever measuring fails): batch(n) = 0.9 n single-token times (the measured
// 8B/24B MoE verify cost, where experts run per token and only the trunk is shared), single = 1 unit, scaled to a
// nominal ~30 ms/token (only ratios matter; the live cost scale corrects the absolute level).
static void spec_static_costs(tuff_arch_t arch) {
    if (arch == TUFF_ARCH_QWEN35MOE) {
        // Measured verify costs for Qwen 35b-a3b with expert union (Task Q1.2 / Q1.3):
        // N=1: 1.00x, N=2: 1.75x, N=3: 2.55x, N=4: 3.35x, N=5: 4.10x, N=6: 4.75x, N=7: 5.30x, N=8: 5.80x
        static const double qwen_cost_ratios[SPEC_KMAX + 2] = {
            0.0, 1.00, 1.75, 2.55, 3.35, 4.10, 4.75, 5.30, 5.80
        };
        for (int n = 1; n <= SPEC_KMAX + 1; ++n) {
            g_spec_cost[n] = (n <= 8) ? qwen_cost_ratios[n] : (5.80 + 0.6 * (n - 8));
        }
    } else {
        for (int n = 1; n <= SPEC_KMAX + 1; ++n) g_spec_cost[n] = 0.9 * n;
        g_spec_cost[1] = 1.0;
    }
    for (int n = 1; n <= SPEC_KMAX + 1; ++n) g_spec_cost[n] *= 0.030;
    g_spec_cost_measured = 0;
}

// Measure the verify-cost table on a scratch engine (the real engine's state stays untouched). Dense engines measure
// the real table; MoE engines keep the static one (measuring on a scratch engine perturbs the 24B expert cache) and
// rely on the live cost scale. Any failure (context too small, engine init / forward error, non-positive timing)
// falls back to the static table, so no cost is ever zero (the policy divides by them).
static void spec_measure_costs(tuff_arch_t arch, const engine_vtable_t *vt, void *model, int ctx, const sampler_params_t *sp,
                               const int32_t *prompt, int n_prompt, int kmax, int do_measure) {
    spec_static_costs(arch);
    if (!do_measure) return;
    int sum_n = 0;
    for (int n = 2; n <= kmax + 1; ++n) sum_n += n;
    int reps = 5;
    while (reps >= 1 && n_prompt + 12 + (reps + 1) * sum_n + 8 > ctx) reps--;
    if (reps < 1) {
        fprintf(stderr, "[Tuff] spec: context too small to measure the cost table; using the static table\n");
        return;
    }
    void *e = vt->engine_init(model, ctx);
    if (!e) {
        fprintf(stderr, "[Tuff] spec: scratch engine init failed; using the static cost table\n");
        return;
    }
    vt->engine_set_sampler(e, sp);
    double cost[SPEC_KMAX + 2] = {0};
    int ok = 1;
    int pos = 0;
    int32_t t = prompt[0];
    for (int i = 0; ok && i < n_prompt; ++i) { t = vt->engine_forward_token(e, prompt[i], pos++); if (t < 0) ok = 0; }
    int32_t toks[SPEC_KMAX + 1], am[SPEC_KMAX + 1];
    for (int i = 0; ok && i < 3; ++i) { t = vt->engine_forward_token(e, prompt[i % n_prompt], pos++); if (t < 0) ok = 0; }   // untimed warm-up
    double t0 = omp_get_wtime();
    for (int i = 0; ok && i < 8; ++i) { t = vt->engine_forward_token(e, prompt[i % n_prompt], pos++); if (t < 0) ok = 0; }
    cost[1] = (omp_get_wtime() - t0) / 8.0;
    for (int n = 2; ok && n <= kmax + 1; ++n) {
        double ts[5] = {0};
        for (int r = 0; ok && r < reps + 1; ++r) {
            for (int j = 0; j < n; ++j) toks[j] = prompt[(r + j) % n_prompt];
            double a = omp_get_wtime();
            if (vt->engine_forward_batch(e, toks, n, pos, am, NULL) != 0) { ok = 0; break; }
            double b = omp_get_wtime();
            pos += n;
            if (r > 0) ts[r - 1] = b - a;   // first call per n is untimed
        }
        if (!ok) break;
        qsort(ts, (size_t)reps, sizeof(double), spec_cmp_double);
        cost[n] = ts[reps / 2];
    }
    vt->engine_free(e);
    for (int n = 1; ok && n <= kmax + 1; ++n) if (!(cost[n] > 0.0)) ok = 0;
    if (!ok) {
        fprintf(stderr, "[Tuff] spec: cost-table measurement failed; using the static cost table\n");
        return;
    }
    for (int n = 1; n <= kmax + 1; ++n) g_spec_cost[n] = cost[n];
    g_spec_cost_measured = 1;
}

static void spec_print_policy(const spec_t *s) {
    if (s->ink_adapt) {
        fprintf(stderr, "[Tuff] spec: lossless Inkling2 DSpark+suffix speculation, k_max %d, H74 adaptive policy\n",
                s->k_cap > 0 ? s->k_cap : s->kmax);
        return;
    }
    fprintf(stderr, "[Tuff] spec: lossless n-gram speculation, orders %d..%d, k_max %d, %s\n", s->nmax, s->nmin, s->kmax,
            s->k_fixed ? "FIXED k (LFM25_SPEC_K)" : "adaptive k");
    if (!s->k_fixed) {
        fprintf(stderr, "[Tuff] spec policy: per step pick k in 0..draft_len maximising (1+p+..+p^k)/cost(k+1) vs 1/cost(1 graphed token); "
                        "p = acceptance EMA (decay %.2f, prior weight %.0f) per match-length bucket; costs = startup table x live measured/table scale (EMA) for single and batch steps\n", SPEC_DECAY, SPEC_PRIOR_W);
        fprintf(stderr, "[Tuff] spec cost table (%s, ms): single %.3f", g_spec_cost_measured ? "measured" : "static, nominal ms",
                g_spec_cost[1] * 1e3);
        for (int n = 2; n <= s->kmax + 1; ++n) fprintf(stderr, ", batch%d %.3f (%.2fx single-token time)", n, g_spec_cost[n] * 1e3,
                                                     g_spec_cost[n] / (g_spec_cost[1] * n));
        fprintf(stderr, "\n");
        if (s->k_long > s->kmax) {
            fprintf(stderr, "[Tuff] spec policy (Q3): dynamic long-block trigger (k=%d on 2x full accept, sticky hold 3)\n", s->k_long);
        }
    }
}

static void spec_init(spec_t *s, const engine_vtable_t *vt, int ctx, int nmax, int nmin, int kmax, int k_fixed) {
    memset(s, 0, sizeof(*s));
    s->vt = vt; s->ctx = ctx; s->nmax = nmax; s->nmin = nmin; s->kmax = kmax; s->k_fixed = k_fixed;
    s->cap = ctx + 16;
    s->hist = (int32_t*)malloc((size_t)s->cap * sizeof(int32_t));
    s->copy_full_accept_streak = 0;
    s->copy_sticky_hold = 0;
    const char *env_kl = getenv("TUFF_LONG_BLOCK");
    s->k_long = (env_kl && env_kl[0]) ? atoi(env_kl) : SPEC_KMAX;
    if (s->k_long < 1 || s->k_long > SPEC_KMAX) s->k_long = SPEC_KMAX;
    s->k_cap = -1;
    s->qwen_arch = 0;
    s->qwen_adaptive = 0;
    s->qwen_phase = QWEN_PHASE_CAL_SINGLE;
    s->qwen_probe_left = QWEN_CAL_SINGLE_STEPS;
    s->qwen_enabled = 0;
    s->qwen_single_valid = 0;
    s->qwen_spec_valid = 0;
    s->qwen_single_spt = 0.0;
    s->qwen_spec_spt = 0.0;
    s->qwen_cal_t = 0.0;
    s->qwen_cal_n = 0;
    s->qwen_win_t = 0.0;
    s->qwen_win_n = 0;
    s->qwen_win_steps = 0;
    s->qwen_since_probe = 0;
    s->qwen_bypass = 0;
    s->qwen_switches = 0;
}

static int spec_drafter_active(void) {
    return dflash_active() || inkling2_dspark_active();
}

static int spec_drafter_draft(int32_t t, int pos, int k_req, int32_t *out) {
    if (inkling2_dspark_active()) return inkling2_dspark_draft(t, pos, k_req, out);
    return dflash_draft(t, pos, k_req, out);
}

static void spec_drafter_commit_stage(int n_keep, int pos0) {
    if (inkling2_dspark_active()) inkling2_dspark_commit_stage(n_keep, pos0, 0);
    else if (dflash_active()) dflash_commit_stage(n_keep, pos0);
}

// Qwen: speculation is lossless only through the engine's exact two-token verify. Without it
// (TUFF_GRAPHS=0, TUFF_EXACT=1, TUFF_GPU_ROUTER=1, TUFF_QWEN_BITID=1, ...) the batch path's
// numerics differ from plain decode, so speculation is switched off rather than run lossy.
static void spec_set_engine_cap(spec_t *s, tuff_arch_t arch, void *eng) {
    if (arch == TUFF_ARCH_INKLING2_LOOP) {
        if (inkling2_dspark_active()) {
            const char *ek = getenv("INKLING2_SPEC_K");
            if (ek && ek[0]) {
                int k = atoi(ek);
                if (k < 1) k = 1;
                if (k > SPEC_KMAX) k = SPEC_KMAX;
                s->k_cap = k;
                s->k_fixed = k;
                s->ink_adapt = 0;
                if (s->kmax < k) s->kmax = k;
            } else {
                const char *ea = getenv("INKLING2_ADAPT_K");
                int adapt = (ea && ea[0] && strcmp(ea, "0") == 0) ? 0 : 1;
                if (adapt) {
                    const char *emk = getenv("INKLING2_ADAPT_MAX_K");
                    int adapt_mk = (emk && emk[0]) ? atoi(emk) : 4;
                    if (adapt_mk < 1) adapt_mk = 1;
                    if (adapt_mk > SPEC_KMAX) adapt_mk = SPEC_KMAX;
                    s->ink_adapt = 1;
                    s->k_cap = adapt_mk;
                    s->k_fixed = 0;
                    if (s->kmax < adapt_mk) s->kmax = adapt_mk;
                    if (!s->ink_policy) {
                        s->ink_policy = (inkling2_spec_policy_t*)calloc(1, sizeof(inkling2_spec_policy_t));
                    }
                    if (s->ink_policy) {
                        inkling2_spec_policy_init(s->ink_policy, adapt_mk);
                    } else {
                        // OOM fallback: deterministic fixed K=1
                        s->ink_adapt = 0;
                        s->k_cap = 1;
                        s->k_fixed = 1;
                    }
                } else {
                    s->ink_adapt = 0;
                    s->k_cap = 1;
                    s->k_fixed = 1;
                }
            }
        }
        return;
    }
    if (arch != TUFF_ARCH_QWEN35MOE) return;
    s->qwen_arch = 1;
    static int warned = 0;
    if (engine_exact_verify_available((const engine_t*)eng)) {
        s->k_cap = dflash_active() ? 3 : 1;
        // Adaptive DFlash profitability policy: only Qwen-MoE with the DFlash drafter, exact verify and free k.
        s->qwen_adaptive = (s->qwen_arch && s->k_cap > 0 && dflash_active() && s->k_fixed == 0);
        return;
    }
    s->k_cap = 0;
    s->qwen_adaptive = 0;
    if (!warned) {
        fprintf(stderr, "[Tuff] spec: exact verify unavailable in this configuration; speculation disabled (output stays lossless)\n");
        warned = 1;
    }
}

// Reset per-run state for a fresh engine.
static void spec_begin_run(spec_t *s, void *eng) {
    s->eng = eng; s->n_hist = 0; s->m1 = 1.0;
    s->mb = g_spec_cost_measured ? 1.0 : 0.6;   // static table: optimistic start, the live scale corrects it
    s->gain = 0.0; s->t_first = -1.0; s->guarded = 0; s->n_single = 0;
    for (int b = 0; b < SPEC_NBUCKET; ++b) { s->acc[b] = 0.0; s->att[b] = 0.0; }
    s->steps = s->drafted = s->accepted = s->no_spec_with_draft = 0;
    memset(s->hist_k, 0, sizeof(s->hist_k));
    s->copy_full_accept_streak = 0;
    s->copy_sticky_hold = 0;
    const char *env_kl = getenv("TUFF_LONG_BLOCK");
    s->k_long = (env_kl && env_kl[0]) ? atoi(env_kl) : SPEC_KMAX;
    if (s->k_long < 1 || s->k_long > SPEC_KMAX) s->k_long = SPEC_KMAX;
    // Fresh timing evidence for every run: a previous prompt/engine never calibrates this one. The architecture
    // marker and the adaptive-policy scope come from spec_set_engine_cap (which runs after this reset).
    s->qwen_phase = QWEN_PHASE_CAL_SINGLE;
    s->qwen_probe_left = QWEN_CAL_SINGLE_STEPS;
    s->qwen_enabled = 0;
    s->qwen_single_valid = 0;
    s->qwen_spec_valid = 0;
    s->qwen_single_spt = 0.0;
    s->qwen_spec_spt = 0.0;
    s->qwen_cal_t = 0.0;
    s->qwen_cal_n = 0;
    s->qwen_win_t = 0.0;
    s->qwen_win_n = 0;
    s->qwen_win_steps = 0;
    s->qwen_since_probe = 0;
    s->qwen_bypass = 0;
    s->qwen_switches = 0;
    s->ink_adapt = 0;
    if (s->ink_policy) inkling2_spec_policy_reset(s->ink_policy);
}

static void spec_push(spec_t *s, int32_t t) {
    if (s->n_hist < s->cap) s->hist[s->n_hist++] = t;
    if (s->ink_adapt && s->ink_policy) inkling2_suffix_observe(s->ink_policy, &t, 1);
}

static int spec_bucket(int ml) {
    return ml <= 2 ? 0 : ml == 3 ? 1 : ml <= 5 ? 2 : ml <= 8 ? 3 : ml <= 16 ? 4 : 5;
}

// Prompt lookup (Phase Q2): longest match with recency tie-break, up to nmax cap (HyperQwen: 12),
// with overlap support for periodic repetition (list markers, code indentation).
// Returns the number of draft tokens written to d (0 = no match); *ml_out = match length.
static int spec_lookup(const spec_t *s, int32_t *d, int kcap, int *ml_out) {
    const int32_t *h = s->hist;
    const int L = s->n_hist;
    const int nmin = s->nmin > 0 ? s->nmin : 2;
    const int nmax = s->nmax >= nmin ? s->nmax : 12;
    if (L < nmin + 2 || kcap <= 0) return 0;

    const int search_max = 8192;
    const int lo = (L - search_max > nmin - 1) ? (L - search_max) : (nmin - 1);
    const int hi = L - 1;

    int best_ml = 0;
    int best_e = -1;

    const int32_t last_tok = h[L - 1];
    const int32_t min_tok = h[L - nmin];

    for (int e = hi - 1; e >= lo; --e) {
        // Fast early rejection on 2 anchor tokens
        if (h[e] != last_tok || h[e - (nmin - 1)] != min_tok) continue;

        // Verify remaining NMIN prefix
        int match = 1;
        for (int j = 1; j < nmin - 1; ++j) {
            if (h[e - j] != h[L - 1 - j]) { match = 0; break; }
        }
        if (!match) continue;

        // Extension loop from NMIN up to NMAX
        int ml = nmin;
        while (ml < nmax && (e - ml >= 0) && (h[e - ml] == h[L - 1 - ml])) {
            ml++;
        }

        // Longest match with recency tie-break:
        // Iterating backwards from hi-1 down to lo with strict '>' ensures the newest candidate wins ties.
        if (ml > best_ml) {
            best_ml = ml;
            best_e = e;
            if (best_ml >= nmax) break; // Reached cap
        }
    }

    if (best_ml < nmin || best_e < 0) return 0;

    // Period-p repetition handling (Task Q2.2): allow overlap
    const int p = L - 1 - best_e;
    const int k = kcap;
    for (int q = 0; q < k; ++q) {
        if (best_e + 1 + q < L) {
            d[q] = h[best_e + 1 + q];
        } else if (p > 0) {
            d[q] = d[q - p];
        } else {
            d[q] = h[best_e];
        }
    }
    *ml_out = best_ml;
    return k;
}

static double spec_p(const spec_t *s, int b) {
    return (s->acc[b] + SPEC_PRIOR_P[b] * SPEC_PRIOR_W) / (s->att[b] + SPEC_PRIOR_W);
}

static int spec_choose_k(const spec_t *s, int dl, int b) {
    if (s->k_fixed) return dl < s->k_fixed ? dl : s->k_fixed;
    const double p = spec_p(s, b);
    int best = 0;
    double best_rate = 1.0 / (g_spec_cost[1] * s->m1);
    double pw = 1.0, sum = 1.0;
    for (int k = 1; k <= dl; ++k) {
        pw *= p; sum += pw;
        double rate = sum / (g_spec_cost[k + 1] * s->m1 * s->mb);
        if (rate > best_rate) { best_rate = rate; best = k; }
    }
    return best;
}

// --- Qwen-MoE DFlash profitability policy ---------------------------------------------------------------------
// The policy measures both schedules end to end in seconds per emitted token: one ordinary forward_token step
// (including the DFlash tap collection and single-position commit it already performs) versus one full-capacity
// DFlash step (draft + exact verify + accepted-stage commit + rollback). It is the only thing that decides whether
// a step drafts; the drafter itself stays loaded and its tap/commit state stays consistent in both schedules.

// Start a calibration/probe phase: the per-phase accumulators and the probe cadence start empty, and a partially
// filled speculative window never straddles a probe.
static void spec_qwen_start_phase(spec_t *s, int phase, int samples) {
    s->qwen_phase = phase;
    s->qwen_probe_left = samples;
    s->qwen_cal_t = 0.0; s->qwen_cal_n = 0;
    s->qwen_win_t = 0.0; s->qwen_win_n = 0; s->qwen_win_steps = 0;
    s->qwen_since_probe = 0;
}

// Record a policy decision; every transition counts as a switch (including the initial calibration verdict).
static void spec_qwen_decide(spec_t *s, int on) {
    on = on ? 1 : 0;
    if (s->qwen_enabled != on) { s->qwen_enabled = on; s->qwen_switches++; }
}

// Gate, evaluated BEFORE drafting: returns 1 when this step runs the speculative verify path, 0 when it runs the
// ordinary forward instead (adaptive bypass). *sample = the step's full-step duration feeds a policy timing sample;
// *full = the whole configured verify capacity fits in the remaining output/context room (the only shape used as a
// speculative timing sample).
static int spec_qwen_gate(spec_t *s, int kcap, int *sample, int *full) {
    *sample = 0;
    *full = s->k_cap > 0 && kcap >= s->k_cap;
    switch (s->qwen_phase) {
    case QWEN_PHASE_CAL_SINGLE:
    case QWEN_PHASE_PROBE_SINGLE:
        *sample = 1;
        s->qwen_probe_left--;
        return 0;
    case QWEN_PHASE_CAL_SPEC:
    case QWEN_PHASE_PROBE_SPEC:
        if (!*full) {   // no room left for a full-capacity sample: finish through ordinary decode, never extend
            s->qwen_phase = QWEN_PHASE_READY;
            s->qwen_probe_left = 0;
            s->qwen_since_probe = 0;
            s->qwen_win_t = 0.0; s->qwen_win_n = 0; s->qwen_win_steps = 0;
            return 0;
        }
        *sample = 1;
        s->qwen_probe_left--;
        return 1;
    default:   // QWEN_PHASE_READY
        if (s->qwen_enabled) {
            if (s->qwen_since_probe >= QWEN_PROBE_TOKENS) {   // periodic single-token probe
                spec_qwen_start_phase(s, QWEN_PHASE_PROBE_SINGLE, QWEN_PROBE_SINGLE);
                s->qwen_probe_left--;
                *sample = 1;
                return 0;
            }
            *sample = *full;
            return (*full || kcap > 0) ? 1 : 0;   // a tail-shortened draft is allowed but is not a timing sample
        }
        if (s->qwen_since_probe >= QWEN_PROBE_TOKENS) {   // bypass mode: periodic speculative probe
            if (*full) {
                spec_qwen_start_phase(s, QWEN_PHASE_PROBE_SPEC, QWEN_PROBE_SPEC);
                s->qwen_probe_left--;   // this step is the probe's first speculative sample
                *sample = 1;
                return 1;
            }
            s->qwen_since_probe = 0;   // no room to probe: stay bypassed
            return 0;
        }
        *sample = 1;   // bypassed ordinary step: feeds the single-token estimate
        if (*full) s->qwen_bypass++;
        return 0;
    }
}

// Fold a finished adaptive step into the policy state: timing accumulation, phase transitions and the enable/disable
// verdicts. `spec` = the step ran the verify path, `sample` = its duration is a policy timing sample, `emitted` = the
// tokens actually committed (m + 1 for a speculative step) and `sec` = the dedicated full-step duration.
static void spec_qwen_fold(spec_t *s, int spec, int sample, int emitted, double sec) {
    if (emitted < 1) emitted = 1;
    const double spt = sec > 0.0 ? sec / (double)emitted : 0.0;
    switch (s->qwen_phase) {
    case QWEN_PHASE_CAL_SINGLE:
        if (sample && !spec) { s->qwen_cal_t += sec; s->qwen_cal_n += (unsigned long long)emitted; }
        if (s->qwen_probe_left <= 0) {
            if (s->qwen_cal_t > 0.0 && s->qwen_cal_n > 0) {
                s->qwen_single_spt = s->qwen_cal_t / (double)s->qwen_cal_n;
                s->qwen_single_valid = 1;
            }
            spec_qwen_start_phase(s, QWEN_PHASE_CAL_SPEC, QWEN_CAL_SPEC_STEPS);
        }
        break;
    case QWEN_PHASE_CAL_SPEC:
        if (sample && spec) { s->qwen_win_t += sec; s->qwen_win_n += (unsigned long long)emitted; s->qwen_win_steps++; }
        if (s->qwen_probe_left <= 0) {
            if (s->qwen_win_t > 0.0 && s->qwen_win_n > 0) {
                s->qwen_spec_spt = s->qwen_win_t / (double)s->qwen_win_n;
                s->qwen_spec_valid = 1;
            }
            spec_qwen_decide(s, s->qwen_single_valid && s->qwen_spec_valid &&
                                s->qwen_spec_spt <= (1.0 - QWEN_CAL_MARGIN) * s->qwen_single_spt);
            s->qwen_phase = QWEN_PHASE_READY;
            s->qwen_win_t = 0.0; s->qwen_win_n = 0; s->qwen_win_steps = 0;
            s->qwen_since_probe = 0;
        }
        break;
    case QWEN_PHASE_PROBE_SINGLE:
        if (sample && !spec) { s->qwen_cal_t += sec; s->qwen_cal_n += (unsigned long long)emitted; }
        if (s->qwen_probe_left <= 0) {
            if (s->qwen_cal_t > 0.0 && s->qwen_cal_n > 0) {
                const double x = s->qwen_cal_t / (double)s->qwen_cal_n;
                if (s->qwen_single_valid) s->qwen_single_spt += QWEN_EMA_WINDOW * (x - s->qwen_single_spt);
                else { s->qwen_single_spt = x; s->qwen_single_valid = 1; }
            }
            s->qwen_phase = QWEN_PHASE_READY;
            s->qwen_cal_t = 0.0; s->qwen_cal_n = 0;
        }
        break;
    case QWEN_PHASE_PROBE_SPEC:
        if (sample && spec) { s->qwen_win_t += sec; s->qwen_win_n += (unsigned long long)emitted; s->qwen_win_steps++; }
        if (s->qwen_probe_left <= 0) {
            if (s->qwen_win_t > 0.0 && s->qwen_win_n > 0) {
                const double x = s->qwen_win_t / (double)s->qwen_win_n;
                if (s->qwen_spec_valid) s->qwen_spec_spt += QWEN_EMA_WINDOW * (x - s->qwen_spec_spt);
                else { s->qwen_spec_spt = x; s->qwen_spec_valid = 1; }
            }
            spec_qwen_decide(s, s->qwen_single_valid && s->qwen_spec_valid &&
                                s->qwen_spec_spt < QWEN_ENABLE_RATIO * s->qwen_single_spt);
            s->qwen_phase = QWEN_PHASE_READY;
            s->qwen_win_t = 0.0; s->qwen_win_n = 0; s->qwen_win_steps = 0;
        }
        break;
    default:   // QWEN_PHASE_READY
        if (spec) {
            if (sample) {
                s->qwen_win_t += sec; s->qwen_win_n += (unsigned long long)emitted; s->qwen_win_steps++;
                if (s->qwen_win_steps >= QWEN_WINDOW_STEPS) {
                    if (s->qwen_win_t > 0.0 && s->qwen_win_n > 0) {
                        const double x = s->qwen_win_t / (double)s->qwen_win_n;
                        if (s->qwen_spec_valid) s->qwen_spec_spt += QWEN_EMA_WINDOW * (x - s->qwen_spec_spt);
                        else { s->qwen_spec_spt = x; s->qwen_spec_valid = 1; }
                    }
                    s->qwen_win_t = 0.0; s->qwen_win_n = 0; s->qwen_win_steps = 0;
                    if (s->qwen_enabled && s->qwen_single_valid && s->qwen_spec_valid &&
                        s->qwen_spec_spt > QWEN_DISABLE_RATIO * s->qwen_single_spt) {
                        spec_qwen_decide(s, 0);   // verification stopped paying
                        s->qwen_since_probe = 0;
                    }
                }
            }
            if (s->qwen_enabled) s->qwen_since_probe += emitted;
        } else if (s->qwen_enabled) {
            s->qwen_since_probe += emitted;   // tail ordinary step while enabled: not a probe
        } else {
            if (s->qwen_single_valid) s->qwen_single_spt += QWEN_EMA_SINGLE * (spt - s->qwen_single_spt);
            else { s->qwen_single_spt = spt; s->qwen_single_valid = 1; }
            s->qwen_since_probe += emitted;
        }
        break;
    }
}

// One decoding step from token t at position pos with rem >= 1 tokens still wanted. Writes 1..rem tokens to out
// (out[0] follows t); the state afterwards is "t and out[0..n-2] processed", out[n-1] is the next input token.
static int spec_step(spec_t *s, int32_t t, int pos, int rem, int32_t *out) {
    const engine_vtable_t *vt = s->vt;
    if (s->t_first < 0.0) s->t_first = omp_get_wtime();

    // Phase Q3: Dynamic Long-Block Trigger & Sticky Hold
    int eff_kmax = s->kmax;
    int is_copying = 0;
    if (!s->k_fixed) {
        if (s->copy_full_accept_streak >= 2) {
            is_copying = 1;
            s->copy_sticky_hold = 3;
        } else if (s->copy_sticky_hold > 0) {
            is_copying = 1;
            s->copy_sticky_hold--;
        }
        if (is_copying && s->k_long > eff_kmax) {
            eff_kmax = s->k_long;
        }
    }

    if (s->k_cap >= 0 && eff_kmax > s->k_cap) eff_kmax = s->k_cap;
    int kcap = eff_kmax < rem - 1 ? eff_kmax : rem - 1;
    if (kcap > s->ctx - 1 - pos) kcap = s->ctx - 1 - pos;
    int32_t d[SPEC_KMAX];
    int ml = 0, dl = 0, k = 0, b = 0;
    // Qwen-MoE adaptive DFlash policy: pick ordinary vs speculative BEFORE the draft branch and start the dedicated
    // full-step timer here, so a speculative sample covers draft + verify + accepted-stage commit + rollback.
    const int qwen_adaptive = s->qwen_adaptive;
    int qwen_spec = 0, qwen_sample = 0, qwen_full = 0;
    double qwen_t0 = 0.0;
    // Inkling-2 H74 adaptive policy state for this step.
    const int ink_adapt = (s->ink_adapt && s->ink_policy != NULL);
    int ink_use_suffix = 0;
    int ink_suf_match_len = 0;
    int ink_draft_steps = 0;
    int ink_conf_valid = 0;
    float ink_draft_ms = 0.0f;
    float ink_confs[SPEC_KMAX];

    if (qwen_adaptive) {
        qwen_spec = spec_qwen_gate(s, kcap, &qwen_sample, &qwen_full);
        qwen_t0 = omp_get_wtime();
    }
    if (qwen_adaptive) {
        if (qwen_spec) {   // DFlash2 drafter + exact verifier; the downstream path below is unchanged
            dl = dflash_draft(t, pos, kcap, d);
            k = dl;
            ml = 6;
            // Only a draft that used the whole configured capacity may time the policy; a shortened or empty draft
            // still runs (losslessly) but is dropped from the estimate instead of corrupting it.
            if (qwen_sample && (dl <= 0 || (qwen_full && dl != kcap))) qwen_sample = 0;
        }
    } else if (ink_adapt) {
        if (kcap > 0) {
            inkling2_spec_policy_t *pol = s->ink_policy;
            pol->step_max_k = kcap;
            int32_t suf_toks[SPEC_KMAX];
            const int suf_len = inkling2_suffix_propose(pol, t, NULL, 0, suf_toks, kcap);
            ink_suf_match_len = pol->suffix.last_match_len;
            const int k_plan = inkling2_spec_policy_choose_k(pol, suf_len > 0, suf_len, &ink_use_suffix);
            if (k_plan <= 0) {
                k = 0;
                if (suf_len > 0) s->no_spec_with_draft++;
            } else if (ink_use_suffix) {
                k = k_plan < suf_len ? k_plan : suf_len;
                for (int i = 0; i < k; ++i) d[i] = suf_toks[i];
                ml = 6;
            } else {
                const float stop_thresh = inkling2_spec_policy_stop_threshold(pol);
                const double dt0 = omp_get_wtime();
                dl = inkling2_dspark_draft_ex(t, pos, k_plan, d, ink_confs,
                                              (stop_thresh > 0.0f) ? &stop_thresh : NULL);
                ink_draft_ms = (float)((omp_get_wtime() - dt0) * 1e3);
                ink_draft_steps = dl;
                ink_conf_valid = dl;
                if (dl > 0 && dl < k_plan) pol->early_stops++;

                // Extend past DSpark's accepted prefix when context repeats identically.
                if (dl > 0 && dl < kcap && suf_len > dl &&
                    memcmp(d, suf_toks, (size_t)dl * sizeof(int32_t)) == 0) {
                    const float q_suf = inkling2_spec_policy_suffix_rate(pol, ink_suf_match_len);
                    for (int j = dl; j < suf_len; ++j) {
                        d[j] = suf_toks[j];
                        ink_confs[j] = q_suf;
                    }
                    dl = suf_len;
                }

                if (dl > 0) {
                    k = inkling2_spec_policy_pick_verified_k(pol, ink_confs, dl);
                    if (k == 0) s->no_spec_with_draft++;
                } else {
                    k = 0;
                }
                ml = 6;
            }
        }
    } else if (kcap > 0 && (spec_drafter_active() || g_spec_cost_measured || s->k_fixed || is_copying || s->n_single >= 8)) {   // static table: calibrate m1 on 8 single steps first
        if (spec_drafter_active()) {   // DFlash2 / DSpark block drafter: always has a draft
            const int k_req = (s->k_fixed && s->k_fixed < kcap) ? s->k_fixed : kcap;
            dl = spec_drafter_draft(t, pos, k_req, d);
            k = dl;
            ml = 6;
        } else {
            dl = spec_lookup(s, d, kcap, &ml);
            if (dl > 0) {
                b = spec_bucket(ml);
                k = (is_copying && !s->k_fixed) ? dl : spec_choose_k(s, dl, b);
                // Loss guard: the worst case of a batch step (every draft rejected: one token for cost(k+1)) must fit in the
                // budget  net gain so far + 0.5% of the elapsed time + one single-token time;  k shrinks until it does, so
                // probing is rate-limited to ~0.5% of the run when drafts keep failing and free when they pay.
                // Bypassed during active copying (Phase Q3).
                if (k > 0 && !s->k_fixed && !is_copying) {
                    const double c1 = g_spec_cost[1] * s->m1;
                    const double budget = s->gain + 0.005 * (omp_get_wtime() - s->t_first) + 1.0 * c1;
                    while (k > 0 && g_spec_cost[k + 1] * s->m1 * s->mb - c1 > budget) k--;
                    if (k == 0) s->guarded++;
                }
                if (k == 0) {   // draft skipped: let the evidence fade toward the prior so the bucket gets re-probed
                    s->acc[b] *= 0.9; s->att[b] *= 0.9;
                    s->no_spec_with_draft++;
                }
            }
        }
    }
    s->steps++;
    s->hist_k[k]++;
    const double t0 = omp_get_wtime();
    if (k == 0) {
        s->copy_full_accept_streak = 0;
        out[0] = vt->engine_forward_token(s->eng, t, pos);
        if (out[0] < 0) {
            fprintf(stderr, "[Tuff] FATAL: engine_forward_token failed at position %d\n", pos);
            job_exit(3);
        }
        const float verify_ms = (float)((omp_get_wtime() - t0) * 1e3);
        spec_push(s, out[0]);
        if (ink_adapt) {
            inkling2_spec_policy_observe(s->ink_policy, 0, 0, 0, 0,
                                         ink_draft_steps, ink_draft_ms, verify_ms, NULL, 0);
        } else if (!s->k_fixed && !qwen_adaptive) {
            const double x = (omp_get_wtime() - t0) / g_spec_cost[1];
            if (!g_spec_cost_measured && s->n_single == 0) s->m1 = x;   // static table is in nominal units: adopt the first reading
            else { const double a = s->n_single < 19 ? 1.0 / (double)(s->n_single + 1) : 0.05; s->m1 += a * (x - s->m1); }
            if (s->m1 < 1e-9) s->m1 = 1e-9;   // the policy divides by it
            s->n_single++;
        }
        if (qwen_adaptive) spec_qwen_fold(s, 0, qwen_sample, 1, omp_get_wtime() - qwen_t0);
        return 1;
    }
    int32_t toks[SPEC_KMAX + 1], am[SPEC_KMAX + 1];
    toks[0] = t;
    for (int i = 0; i < k; ++i) toks[1 + i] = d[i];
    if (vt->engine_forward_batch(s->eng, toks, k + 1, pos, am, NULL) != 0) {
        fprintf(stderr, "[Tuff] FATAL: speculative engine_forward_batch failed at position %d (k=%d)\n", pos, k);
        job_exit(1);
    }
    int m = 0;
    while (m < k && d[m] == am[m]) m++;
    for (int i = 0; i <= m; ++i) { out[i] = am[i]; spec_push(s, am[i]); }
    if (spec_drafter_active()) spec_drafter_commit_stage(m + 1, pos);
    if (m < k && vt->engine_rollback(s->eng, m + 1) != 0) {
        fprintf(stderr, "[Tuff] FATAL: speculative engine_rollback(%d) failed at position %d\n", m + 1, pos);
        job_exit(1);
    }
    const double dt = omp_get_wtime() - t0;
    // Phase Q3: Track full block acceptance streak
    if (k > 0 && m == k) {
        s->copy_full_accept_streak++;
    } else {
        s->copy_full_accept_streak = 0;
    }
    if (ink_adapt) {
        inkling2_spec_policy_observe(s->ink_policy, k, m, ink_use_suffix, ink_suf_match_len,
                                     ink_draft_steps, ink_draft_ms, (float)(dt * 1e3),
                                     ink_use_suffix ? NULL : ink_confs, ink_conf_valid);
    } else if (!s->k_fixed && !qwen_adaptive) {
        s->mb = 0.8 * s->mb + 0.2 * (dt / (g_spec_cost[k + 1] * s->m1));
        s->gain += (double)(m + 1) * g_spec_cost[1] * s->m1 - dt;
    }
    s->drafted += (unsigned)k;
    s->accepted += (unsigned)m;
    s->acc[b] = s->acc[b] * SPEC_DECAY + m;
    s->att[b] = s->att[b] * SPEC_DECAY + m + (m < k ? 1 : 0);
    // Adaptive policy: m + 1 is the token count actually emitted; the sample is the whole draft+verify+commit step.
    if (qwen_adaptive) spec_qwen_fold(s, 1, qwen_sample, m + 1, omp_get_wtime() - qwen_t0);
    return m + 1;
}

static void spec_print_stats(const spec_t *s, unsigned long long tokens) {
    fprintf(stderr, "[Tuff] spec stats: steps=%llu drafted=%llu accepted=%llu acceptance=%.1f%% tokens/step=%.3f "
                    "(draft available but skipped: %llu) k-hist:",
            s->steps, s->drafted, s->accepted, s->drafted ? 100.0 * (double)s->accepted / (double)s->drafted : 0.0,
            s->steps ? (double)tokens / (double)s->steps : 0.0, s->no_spec_with_draft);
    for (int k = 0; k <= s->kmax; ++k) fprintf(stderr, " k%d=%llu", k, s->hist_k[k]);
    if (s->ink_adapt && s->ink_policy) {
        const inkling2_spec_policy_t *pol = s->ink_policy;
        fprintf(stderr, " | H74 adaptive: T(1)=%.2f ms, draft=%.2f ms/step, suffix=%llu steps (%llu/%llu acc), early_stops=%llu, probes=%llu, k0_skips=%llu",
                inkling2_spec_policy_verify_ms(pol, 1), pol->draft_ms,
                pol->suffix_chosen, pol->suffix_accepted, pol->suffix_drafted,
                pol->early_stops, pol->probe_count, pol->plain_skips);
    } else if (s->qwen_adaptive) {
        char single[80], spec[80];
        if (s->qwen_single_valid) snprintf(single, sizeof(single), "%.2f ms/emitted token", s->qwen_single_spt * 1e3);
        else snprintf(single, sizeof(single), "unavailable (calibration incomplete)");
        if (s->qwen_spec_valid) snprintf(spec, sizeof(spec), "%.2f ms/emitted token", s->qwen_spec_spt * 1e3);
        else snprintf(spec, sizeof(spec), "unavailable (calibration incomplete)");
        fprintf(stderr, " | adaptive DFlash policy: %s, measured single %s, speculative %s, adaptive bypasses %llu, policy switches %llu",
                s->qwen_enabled ? "ENABLED" : "BYPASSED", single, spec, s->qwen_bypass, s->qwen_switches);
    } else if (!s->k_fixed) {
        fprintf(stderr, " | live cost scale single=%.3f batch/single=%.2f, net gain %.1f ms, loss-guard skips %llu", s->m1, s->mb, s->gain * 1e3, s->guarded);
    }
    fprintf(stderr, "\n");
}

static int arch_is_lfm(tuff_arch_t a) { return a == TUFF_ARCH_LFM2 || a == TUFF_ARCH_LFM2MOE; }

// The context window must hold every position a run will feed: `need` positions into a window of `ctx`.
static int ctx_fits(const char *what, long need, int ctx) {
    if (need <= (long)ctx) return 1;
    fprintf(stderr, "[Tuff] ERROR: %s needs %ld context positions but the context window (-c) is %d; "
                    "raise -c to at least %ld or reduce the prompt/-n\n", what, need, ctx, need);
    return 0;
}

// A forward step that returned an error (-1) must abort the run, never feed garbage tokens onward.
static void fwd_check(int is_lfm, int32_t t, int pos) {
    if (is_lfm && t < 0) {
        fprintf(stderr, "[Tuff] FATAL: engine_forward_token failed at position %d\n", pos);
        job_exit(3);
    }
}


// ---------------------------------------------------------------------------------------------------------------
// Job configuration: everything the command line (or a job line) can say.
// ---------------------------------------------------------------------------------------------------------------
typedef struct job_cfg {
    const char *model_path, *prompt, *system_prompt, *log_filepath, *spec_draft_model, *dump_logits_path, *teacher_force_path;
    bool prompt_specified, chat_mode, fill_ram, inspect_mode, bench_dense_batch, dump_tokens_mode;
    bool spec_mtp_mode, spec_measure_mode, spec_ngram_requested, tf_rollback;
    int max_context_len, max_gen_tokens, spec_k_max, n_predict, n_warmup, n_runs, n_gpu_expert_layers, tf_batch, prefill_batch;
    bool prefill_batch_explicit;
    bool spec_explicit;   // any of --spec-* / --no-spec given
    sampler_params_t sampler_params;
    float default_temp;
    int kv_quant;
    bool kv_quant_explicit;
    int qwen4_spec;
    // process-wide knobs of the Qwen/draft machinery, applied by cfg_apply_globals()
    int g_spec_mtp, g_spec_draft, g_spec_draft_len, g_spec_ngram_n, g_spec_ngram_min;
    // job-only options (--jobs mode)
    const char *jobs_path, *out_path, *err_path, *status_path;
    // Plato key capture & residual injection modes
    const char *plato_extract_jobs, *plato_extract_hidden, *plato_extract_eval;
    const char *plato_swap_spec, *plato_swap_vecs, *plato_swap_eval;
    const char *plato_tok_in, *plato_tok_out;
    const char *plato_fs_extract_seqs, *plato_fs_extract_hidden, *plato_fs_extract_ppl;
    int plato_fs_extract_layer;
    const char *plato_fs_eval_seqs, *plato_fs_eval_vecs, *plato_fs_eval_ppl;
    int plato_fs_eval_layer;
    // derived by job_prepare()
    tuff_arch_t arch;
    const engine_vtable_t *vtable;
    int is_lfm;
    bool lfm_spec;
    int spec_nmax, spec_nmin, spec_kfix;
} job_cfg_t;

// Defaults of the process-wide knobs, captured once before any job touches them.
static struct { int mtp, draft, draft_len, ngram_n, ngram_min; } g_glob_def;

static void cfg_init(job_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->model_path = "/run/media/nii/pohjola/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf";
    cfg->prompt = "Hello";
    cfg->system_prompt = "You are a helpful, respectful and honest AI assistant.";
    cfg->max_context_len = 131072;
    cfg->max_gen_tokens = 1024;
    cfg->spec_mtp_mode = false;   // speculation is opt-in (see g_spec_mtp in engine.c)
    cfg->spec_k_max = 4;
    cfg->n_predict = -1;
    cfg->n_warmup = 32;
    cfg->n_runs = 3;
    cfg->tf_batch = 1;
    cfg->prefill_batch = 8;
    {
        const char *pb = getenv("LFM25_PREFILL_BATCH");
        if (pb && pb[0]) { int v = atoi(pb); if (v >= 1 && v <= TF_MAX_BATCH) { cfg->prefill_batch = v; cfg->prefill_batch_explicit = true; } }
    }
    cfg->sampler_params = sampler_params_default();
    cfg->default_temp = cfg->sampler_params.temp;
    cfg->kv_quant = KV_QUANT_Q8_0;
    cfg->kv_quant_explicit = false;
    cfg->qwen4_spec = 0;
    cfg->g_spec_mtp = g_glob_def.mtp; cfg->g_spec_draft = g_glob_def.draft; cfg->g_spec_draft_len = g_glob_def.draft_len;
    cfg->g_spec_ngram_n = g_glob_def.ngram_n; cfg->g_spec_ngram_min = g_glob_def.ngram_min;
    const char *kvq_env = getenv("TUFF_KV_QUANT");
    if (kvq_env && kvq_env[0] != '\0') {
        if (strcmp(kvq_env, "f32") == 0 || strcmp(kvq_env, "fp32") == 0) cfg->kv_quant = KV_QUANT_F32;
        else if (strcmp(kvq_env, "q8_0") == 0 || strcmp(kvq_env, "q8") == 0 || strcmp(kvq_env, "int8") == 0) cfg->kv_quant = KV_QUANT_Q8_0;
        else if (strcmp(kvq_env, "q4_0") == 0 || strcmp(kvq_env, "q4") == 0) cfg->kv_quant = KV_QUANT_Q4_0;
        cfg->kv_quant_explicit = true;
    }
}

static void cfg_apply_globals(const job_cfg_t *cfg) {
    gpu_set_kv_quant(cfg->kv_quant);
    // Qwen4 has its own int8/q8_0 KV switch (TUFF_QWEN4_Q8KV); honor an explicit
    // --kv-quant / TUFF_KV_QUANT selection for it without changing the default
    // (fp16) path used by existing Qwen4 golden runs.
    if (cfg->kv_quant_explicit) {
        setenv("TUFF_QWEN4_Q8KV", cfg->kv_quant == KV_QUANT_Q8_0 ? "1" : "0", 1);
    }
    g_spec_mtp = cfg->g_spec_mtp; g_spec_draft = cfg->g_spec_draft; g_spec_draft_len = cfg->g_spec_draft_len;
    g_spec_ngram_n = cfg->g_spec_ngram_n; g_spec_ngram_min = cfg->g_spec_ngram_min;
}

// Returns 1 to continue, 0 to stop with exit code *rc (usage errors, --help).
static int parse_args(int argc, char **argv, job_cfg_t *cfg, int *rc) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            cfg->model_path = argv[++i];
        } else if (strcmp(argv[i], "--chat") == 0 || strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--interactive") == 0) {
            cfg->chat_mode = true;
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            cfg->system_prompt = argv[++i];
        } else if ((strcmp(argv[i], "--log") == 0 || strcmp(argv[i], "--log-file") == 0) && i + 1 < argc) {
            cfg->log_filepath = argv[++i];
        } else if ((strcmp(argv[i], "--max-seq") == 0 || strcmp(argv[i], "-c") == 0 ||
                    strcmp(argv[i], "--ctx-size") == 0 || strcmp(argv[i], "--ctx") == 0 ||
                    strcmp(argv[i], "--context-size") == 0) && i + 1 < argc) {
            cfg->max_context_len = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fill-ram") == 0 || strcmp(argv[i], "--fill-vram") == 0 ||
                   strcmp(argv[i], "--fill_ram") == 0 || strcmp(argv[i], "--fill_vram") == 0) {
            cfg->fill_ram = true;
        } else if (strcmp(argv[i], "--max-gen") == 0 && i + 1 < argc) {
            cfg->max_gen_tokens = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--prompt") == 0 || strcmp(argv[i], "-p") == 0) && i + 1 < argc) {
            cfg->prompt = argv[++i];
            cfg->prompt_specified = true;
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            char *buf = read_prompt_file(argv[++i]);
            if (!buf) { *rc = 2; return 0; }
            cfg->prompt = buf;
            cfg->prompt_specified = true;
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            cfg->n_predict = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            cfg->n_warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            cfg->n_runs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dflash") == 0 && i + 1 < argc) {
            const char *dfp = argv[++i];
            setenv("TUFF_DFLASH", dfp, 1);   // read by gpu_prepare (before the expert pool is sized)
            setenv("TUFF_DSPARK", dfp, 1);
        } else if (strcmp(argv[i], "--spec-draft-model") == 0 && i + 1 < argc) {
            cfg->spec_explicit = true;
            cfg->spec_draft_model = argv[++i];
            cfg->spec_mtp_mode = true;
            cfg->g_spec_mtp = 1;
            cfg->g_spec_draft = SPEC_DRAFT_EXTERNAL;
            setenv("TUFF_QWEN4_CKPTS", "1", 0);
        } else if (strcmp(argv[i], "--spec-mtp") == 0) {
            cfg->spec_explicit = true;
            cfg->spec_mtp_mode = true;
            cfg->g_spec_mtp = 1;
            if (cfg->g_spec_draft == SPEC_DRAFT_NONE) cfg->g_spec_draft = SPEC_DRAFT_NGRAM;   // the pre-opt-in default
            setenv("TUFF_QWEN4_MTP", "1", 0);
            setenv("TUFF_QWEN4_CKPTS", "1", 0);
        } else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
            int n = atoi(argv[++i]);
            if (n < 1 || n > 4) {
                fprintf(stderr, "Error: --spec must be between 1 and 4 (got %d)\n", n);
                { *rc = 2; return 0; }
            }
            cfg->spec_explicit = true;
            cfg->spec_mtp_mode = true;
            cfg->g_spec_mtp = 1;
            cfg->qwen4_spec = n;
            if (cfg->g_spec_draft == SPEC_DRAFT_NONE) cfg->g_spec_draft = SPEC_DRAFT_MTP;
            {
                char nb[16];
                snprintf(nb, sizeof(nb), "%d", n);
                setenv("TUFF_QWEN4_SPEC", nb, 1);
            }
            setenv("TUFF_QWEN4_MTP", "1", 0);
            setenv("TUFF_QWEN4_CKPTS", "1", 0);
        } else if (strncmp(argv[i], "--spec-draft=", 13) == 0) {
            cfg->spec_explicit = true;
            cfg->spec_mtp_mode = true;
            cfg->g_spec_mtp = 1;
            const char *s = argv[i] + 13;
            cfg->spec_ngram_requested = (strcmp(s, "ngram") == 0);
            if (strcmp(s, "ngram") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_NGRAM;
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "ngram+mtp") == 0 || strcmp(s, "mtp+ngram") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_NGRAM_MTP;
                setenv("TUFF_QWEN4_MTP", "1", 0);
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "mtp") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_MTP;
                setenv("TUFF_QWEN4_MTP", "1", 0);
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "external") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_EXTERNAL;
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "none") == 0 || strcmp(s, "off") == 0 || strcmp(s, "0") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_NONE;
                cfg->spec_mtp_mode = false;
                cfg->g_spec_mtp = 0;
            } else {
                fprintf(stderr, "Error: --spec-draft must be ngram, mtp, ngram+mtp, external or none (got '%s')\n", s);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--no-spec") == 0) {
            cfg->spec_explicit = true;
            cfg->spec_ngram_requested = false;
            cfg->g_spec_draft = SPEC_DRAFT_NONE;
            cfg->spec_mtp_mode = false;
            cfg->g_spec_mtp = 0;
        } else if (strcmp(argv[i], "--spec-draft") == 0 && i + 1 < argc) {
            cfg->spec_explicit = true;
            cfg->spec_mtp_mode = true;
            cfg->g_spec_mtp = 1;
            const char *s = argv[++i];
            cfg->spec_ngram_requested = (strcmp(s, "ngram") == 0);
            if (strcmp(s, "ngram") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_NGRAM;
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "ngram+mtp") == 0 || strcmp(s, "mtp+ngram") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_NGRAM_MTP;
                setenv("TUFF_QWEN4_MTP", "1", 0);
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "mtp") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_MTP;
                setenv("TUFF_QWEN4_MTP", "1", 0);
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "external") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_EXTERNAL;
                setenv("TUFF_QWEN4_CKPTS", "1", 0);
            } else if (strcmp(s, "none") == 0 || strcmp(s, "off") == 0 || strcmp(s, "0") == 0) {
                cfg->g_spec_draft = SPEC_DRAFT_NONE;
                cfg->spec_mtp_mode = false;
                cfg->g_spec_mtp = 0;
            } else {
                fprintf(stderr, "Error: --spec-draft must be ngram, mtp, ngram+mtp, external or none (got '%s')\n", s);
                { *rc = 2; return 0; }
            }
        } else if ((strcmp(argv[i], "--spec-ngram") == 0 || strcmp(argv[i], "--spec-ngram-max") == 0) && i + 1 < argc) {
            cfg->g_spec_ngram_n = atoi(argv[++i]);
            if (cfg->g_spec_ngram_n < 1 || cfg->g_spec_ngram_n > 16) {
                fprintf(stderr, "Error: --spec-ngram must be between 1 and 16 (got %d)\n", cfg->g_spec_ngram_n);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--spec-ngram-min") == 0 && i + 1 < argc) {
            cfg->g_spec_ngram_min = atoi(argv[++i]);
            if (cfg->g_spec_ngram_min < 1 || cfg->g_spec_ngram_min > 16) {
                fprintf(stderr, "Error: --spec-ngram-min must be between 1 and 16 (got %d)\n", cfg->g_spec_ngram_min);
                { *rc = 2; return 0; }
            }
        } else if ((strcmp(argv[i], "--spec-draft-len") == 0 || strcmp(argv[i], "--draft-len") == 0) && i + 1 < argc) {
            cfg->g_spec_draft_len = atoi(argv[++i]);
            if (cfg->g_spec_draft_len < 1 || cfg->g_spec_draft_len > SPEC_KMAX) {
                fprintf(stderr, "Error: --spec-draft-len must be between 1 and %d (got %d)\n", SPEC_KMAX, cfg->g_spec_draft_len);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--spec-k") == 0 && i + 1 < argc) {
            cfg->spec_k_max = atoi(argv[++i]);
            if (cfg->spec_k_max < 1 || cfg->spec_k_max > SPEC_KMAX) {
                fprintf(stderr, "Error: --spec-k must be between 1 and %d (got %d)\n", SPEC_KMAX, cfg->spec_k_max);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--spec-measure") == 0) {
            cfg->spec_mtp_mode = true;
            cfg->spec_measure_mode = true;
            cfg->g_spec_mtp = 1;
        } else if (strcmp(argv[i], "--n-gpu-expert-layers") == 0 && i + 1 < argc) {
            cfg->n_gpu_expert_layers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--inspect") == 0) {
            cfg->inspect_mode = true;
        } else if (strcmp(argv[i], "--bench-dense-batch") == 0) {
            cfg->bench_dense_batch = true;
        } else if (strcmp(argv[i], "--dump-tokens") == 0) {
            cfg->dump_tokens_mode = true;
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            cfg->dump_logits_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-logits") == 0) {
            fprintf(stderr, "Error: --dump-logits requires a path argument\n");
            print_usage(argv[0]);
        } else if (strcmp(argv[i], "--plato-extract") == 0 && i + 3 < argc) {
            cfg->plato_extract_jobs = argv[++i];
            cfg->plato_extract_hidden = argv[++i];
            cfg->plato_extract_eval = argv[++i];
        } else if (strcmp(argv[i], "--plato-swap") == 0 && i + 3 < argc) {
            cfg->plato_swap_spec = argv[++i];
            cfg->plato_swap_vecs = argv[++i];
            cfg->plato_swap_eval = argv[++i];
        } else if (strcmp(argv[i], "--plato-tokenize") == 0 && i + 2 < argc) {
            cfg->plato_tok_in = argv[++i];
            cfg->plato_tok_out = argv[++i];
        } else if (strcmp(argv[i], "--plato-fs-extract") == 0 && i + 4 < argc) {
            cfg->plato_fs_extract_seqs = argv[++i];
            cfg->plato_fs_extract_layer = atoi(argv[++i]);
            cfg->plato_fs_extract_hidden = argv[++i];
            cfg->plato_fs_extract_ppl = argv[++i];
        } else if (strcmp(argv[i], "--plato-fs-eval") == 0 && i + 4 < argc) {
            cfg->plato_fs_eval_seqs = argv[++i];
            cfg->plato_fs_eval_layer = atoi(argv[++i]);
            cfg->plato_fs_eval_vecs = argv[++i];
            cfg->plato_fs_eval_ppl = argv[++i];
        } else if (strncmp(argv[i], "--kv-quant=", 11) == 0) {
            const char *s = argv[i] + 11;
            if (strcmp(s, "f32") == 0 || strcmp(s, "fp32") == 0) {
                cfg->kv_quant = KV_QUANT_F32;
            } else if (strcmp(s, "q8_0") == 0 || strcmp(s, "q8") == 0 || strcmp(s, "int8") == 0) {
                cfg->kv_quant = KV_QUANT_Q8_0;
            } else if (strcmp(s, "q4_0") == 0 || strcmp(s, "q4") == 0) {
                cfg->kv_quant = KV_QUANT_Q4_0;
            } else {
                fprintf(stderr, "Error: --kv-quant must be f32, q8_0, int8, or q4_0 (got '%s')\n", s);
                { *rc = 2; return 0; }
            }
            cfg->kv_quant_explicit = true;
        } else if (strcmp(argv[i], "--kv-quant") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "f32") == 0 || strcmp(s, "fp32") == 0) {
                cfg->kv_quant = KV_QUANT_F32;
            } else if (strcmp(s, "q8_0") == 0 || strcmp(s, "q8") == 0 || strcmp(s, "int8") == 0) {
                cfg->kv_quant = KV_QUANT_Q8_0;
            } else if (strcmp(s, "q4_0") == 0 || strcmp(s, "q4") == 0) {
                cfg->kv_quant = KV_QUANT_Q4_0;
            } else {
                fprintf(stderr, "Error: --kv-quant must be f32, q8_0, int8, or q4_0 (got '%s')\n", s);
                { *rc = 2; return 0; }
            }
            cfg->kv_quant_explicit = true;
        } else if (strcmp(argv[i], "--ple-io") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "ram") == 0) setenv("TUFF_PLE_IO", "ram", 1);
            else if (strcmp(s, "mmap") == 0 || strcmp(s, "lazy") == 0) setenv("TUFF_PLE_IO", "mmap", 1);
            else {
                fprintf(stderr, "Error: --ple-io must be ram, mmap, or lazy (got '%s')\n", s);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--tf-batch") == 0 && i + 1 < argc) {
            cfg->tf_batch = atoi(argv[++i]);
            if (cfg->tf_batch < 1 || cfg->tf_batch > TF_MAX_BATCH) {
                fprintf(stderr, "Error: --tf-batch must be 1..%d\n", TF_MAX_BATCH);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--prefill-batch") == 0 && i + 1 < argc) {
            cfg->prefill_batch = atoi(argv[++i]);
            cfg->prefill_batch_explicit = true;
            if (cfg->prefill_batch < 1 || cfg->prefill_batch > TF_MAX_BATCH) {
                fprintf(stderr, "Error: --prefill-batch must be 1..%d\n", TF_MAX_BATCH);
                { *rc = 2; return 0; }
            }
        } else if (strcmp(argv[i], "--tf-rollback") == 0) {
            cfg->tf_rollback = true;
        } else if (strcmp(argv[i], "--teacher-force") == 0 && i + 1 < argc) {
            cfg->teacher_force_path = argv[++i];
        } else if (strcmp(argv[i], "--teacher-force") == 0) {
            fprintf(stderr, "Error: --teacher-force requires a path argument\n");
            print_usage(argv[0]);
            { *rc = 2; return 0; }
        } else if ((strcmp(argv[i], "--temp") == 0 || strcmp(argv[i], "--temperature") == 0) && i + 1 < argc) {
            cfg->sampler_params.temp = (float)atof(argv[++i]);
        } else if ((strcmp(argv[i], "--top-p") == 0 || strcmp(argv[i], "--top_p") == 0) && i + 1 < argc) {
            cfg->sampler_params.top_p = (float)atof(argv[++i]);
        } else if ((strcmp(argv[i], "--top-k") == 0 || strcmp(argv[i], "--top_k") == 0) && i + 1 < argc) {
            cfg->sampler_params.top_k = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--min-p") == 0 || strcmp(argv[i], "--min_p") == 0) && i + 1 < argc) {
            cfg->sampler_params.min_p = (float)atof(argv[++i]);
        } else if ((strcmp(argv[i], "--repeat-penalty") == 0 || strcmp(argv[i], "--repeat_penalty") == 0) && i + 1 < argc) {
            cfg->sampler_params.repeat_penalty = (float)atof(argv[++i]);
        } else if ((strcmp(argv[i], "--repeat-last-n") == 0 || strcmp(argv[i], "--repeat_last_n") == 0) && i + 1 < argc) {
            cfg->sampler_params.repeat_last_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            cfg->sampler_params.seed = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--jobs") == 0 && i + 1 < argc) {
            cfg->jobs_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            cfg->out_path = argv[++i];
        } else if (strcmp(argv[i], "--err") == 0 && i + 1 < argc) {
            cfg->err_path = argv[++i];
        } else if (strcmp(argv[i], "--status") == 0 && i + 1 < argc) {
            cfg->status_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            { *rc = 0; return 0; }
        }
    }
    return 1;
}

// Argument validation + everything that happens before the model is loaded (architecture, sampler/spec policy).
// Returns -1 to continue, else the exit code.
static int job_prepare(job_cfg_t *cfg) {
    cfg_apply_globals(cfg);
    if (cfg->max_context_len < 1 || cfg->max_context_len > 262144) {
        fprintf(stderr, "Error: --max-seq must be between 1 and 262144 (got %d)\n", cfg->max_context_len);
        return 2;
    }

    if (!cfg->prompt_specified && !cfg->inspect_mode && !cfg->bench_dense_batch &&
        !cfg->dump_tokens_mode && !cfg->dump_logits_path && !cfg->teacher_force_path &&
        !cfg->plato_extract_jobs && !cfg->plato_swap_spec &&
        !cfg->plato_tok_in &&
        !cfg->plato_fs_extract_seqs && !cfg->plato_fs_eval_seqs) {
        cfg->chat_mode = true;
    }

    if (cfg->n_predict < 0) cfg->n_predict = (cfg->dump_tokens_mode || cfg->dump_logits_path) ? 32 : 128;
    if (cfg->n_runs < 1 || cfg->n_warmup < 0) {
        fprintf(stderr, "Error: --runs must be >= 1 and --warmup >= 0 (got --runs %d --warmup %d)\n", cfg->n_runs, cfg->n_warmup);
        return 2;
    }
    if (cfg->n_predict <= 0) {
        fprintf(stderr, "Error: -n must be >= 1 (got %d)\n", cfg->n_predict);
        return 2;
    }

    // Resolve TUFF_EXACT once, before any worker thread exists, and state it up front so
    // every log line is attributable to a path (parity.md sec.3).
    fprintf(stderr, "[Tuff] TUFF_EXACT=%d (%s)\n", tuff_exact(),
            tuff_exact() ? "bit-exact reference kernels" : "fast paths permitted");

    // Iteration-12 static expert split: --n-gpu-expert-layers N pre-fills the full expert sets
    // of the first N layers into VRAM (guaranteed resident, never miss). Default 0 = no prefill;
    // the engine still overlaps resident/LFRU-hit experts on the GPU with miss experts on the CPU
    // within each layer. Negative/absent = 0.
    g_n_gpu_expert_layers = cfg->n_gpu_expert_layers < 0 ? 0 : cfg->n_gpu_expert_layers; // extern in gpu.h
    fprintf(stderr, "[Tuff] expert split: %d layers pre-resident on GPU "
                    "(0 = none, hit/miss CPU overlap on)\n", g_n_gpu_expert_layers);

    cfg->arch = tuff_detect_arch(cfg->model_path);
    // qwen35 (dense) shares the qwen35 hybrid family but is a distinct architecture.
    // tuff_detect_arch() lives in lfm25_model.c (off-limits for this change), so the
    // dense-architecture probe happens here through the new engine's GGUF reader.
    if (cfg->arch == TUFF_ARCH_UNKNOWN && q35_model_is_arch(cfg->model_path)) {
        cfg->arch = TUFF_ARCH_QWEN35;
    }
    cfg->vtable = tuff_get_vtable(cfg->arch);
    if (!cfg->vtable) {
        fprintf(stderr, "[Tuff] ERROR: Unsupported or unrecognized architecture in %s\n", cfg->model_path);
        return 1;
    }
    fprintf(stderr, "[Tuff] Detected architecture: %s (%s engine)\n",
            tuff_arch_to_string(cfg->arch), cfg->vtable->name);

    cfg->is_lfm = arch_is_lfm(cfg->arch);

    // Qwen: lossless DFlash2 speculation (k=3, 4-col lockstep verify, Q8_0 drafter) is the default
    // for greedy generation when the DFlash2 drafter GGUF is present (falls back to n-gram spec
    // otherwise). --no-spec / any --spec-* flag overrides; TUFF_NO_SPEC=1 or --dflash none too.
    if (cfg->arch == TUFF_ARCH_QWEN35MOE && !cfg->spec_explicit && !getenv("TUFF_NO_SPEC") &&
        cfg->sampler_params.temp <= 0.0f && !cfg->teacher_force_path && !cfg->dump_logits_path && !cfg->chat_mode &&
        !cfg->plato_extract_jobs && !cfg->plato_swap_spec &&
        !cfg->plato_tok_in &&
        !cfg->plato_fs_extract_seqs && !cfg->plato_fs_eval_seqs) {
        if (!tuff_exact() && !getenv("TUFF_DFLASH")) {
            const char *def_df = "/run/media/nii/pohjola/models/incoai/Qwen3.6-35B-A3B-DFlash2/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf";
            if (access(def_df, R_OK) == 0) setenv("TUFF_DFLASH", def_df, 0);
        }
        cfg->spec_ngram_requested = true;
        cfg->spec_mtp_mode = true;
        cfg->g_spec_mtp = 1;
        cfg->g_spec_draft = SPEC_DRAFT_NGRAM;
        cfg_apply_globals(cfg);
    }

    // Inkling2: lossless DSpark speculation is the default for greedy generation when the DSpark
    // drafter GGUF is present. --no-spec / any --spec-* flag overrides; TUFF_NO_SPEC=1 or --dflash none too.
    if (cfg->arch == TUFF_ARCH_INKLING2_LOOP && !cfg->spec_explicit && !getenv("TUFF_NO_SPEC") &&
        cfg->sampler_params.temp <= 0.0f && !cfg->teacher_force_path && !cfg->dump_logits_path && !cfg->chat_mode) {
        if (!tuff_exact() && !getenv("TUFF_DSPARK") && !getenv("TUFF_DFLASH")) {
            const char *def_ds = "/run/media/nii/pohjola/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";
            if (access(def_ds, R_OK) == 0) setenv("TUFF_DSPARK", def_ds, 0);
        }
        const char *ds_env = getenv("TUFF_DSPARK");
        const char *df_env = getenv("TUFF_DFLASH");
        if ((ds_env && ds_env[0] && strcmp(ds_env, "none") != 0) ||
            (df_env && df_env[0] && strcmp(df_env, "none") != 0)) {
            cfg->spec_ngram_requested = true;
            cfg->spec_mtp_mode = true;
            cfg->g_spec_mtp = 1;
            cfg->g_spec_draft = SPEC_DRAFT_NGRAM;
            cfg_apply_globals(cfg);
        }
    }

    // The LFM2.5 engines decode greedily only (the sampler is stored but never consulted).
    if (cfg->is_lfm && cfg->sampler_params.temp > 0.0f) {
        if (cfg->default_temp <= 0.0f) {
            fprintf(stderr, "[Tuff] ERROR: sampling not implemented for LFM2.5 (--temp %g); use --temp 0\n", (double)cfg->sampler_params.temp);
            return 2;
        }
        fprintf(stderr, "[Tuff] WARNING: LFM2.5 decodes greedily; --temp %g (default %g) is ignored\n",
                (double)cfg->sampler_params.temp, (double)cfg->default_temp);
    }

    // LFM engines: lossless n-gram speculation is opt-in via an explicit --spec-draft ngram (greedy only).
    cfg->lfm_spec = false;
    cfg->spec_nmax = cfg->g_spec_ngram_n; cfg->spec_nmin = cfg->g_spec_ngram_min; cfg->spec_kfix = 0;
    if (cfg->spec_ngram_requested && cfg->vtable->engine_forward_batch && cfg->vtable->engine_rollback) {
        {
            cfg->lfm_spec = true;
            if (cfg->spec_nmin > cfg->spec_nmax) cfg->spec_nmin = cfg->spec_nmax;
            const char *ks = getenv("LFM25_SPEC_K");
            if (ks && ks[0]) {
                cfg->spec_kfix = atoi(ks);
                if (cfg->spec_kfix < 1 || cfg->spec_kfix > SPEC_KMAX) {
                    fprintf(stderr, "Error: LFM25_SPEC_K must be between 1 and %d (got '%s')\n", SPEC_KMAX, ks);
                    return 2;
                }
                if (cfg->spec_kfix > cfg->spec_k_max) cfg->spec_k_max = cfg->spec_kfix;
            }
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// Model lifetime: loaded once, reused by every job whose "model key" matches.
// Model key = (model path, LFM25_FORCE_EXPERT_CACHE=1 on an LFM2.5 MoE with <= 32 experts). Reasons: the path picks the
// weights; lfm25_gpu_prepare() uploads the expert tensors of a <=32-expert MoE only when the expert cache is NOT forced
// (src/lfm25_gpu.cu), and the VRAM they occupy would otherwise be missing / wasted for the other mode. Everything else
// read from the environment (LFM25_*, TUFF_*) is read per engine_init()/per run, not at model-load time.
// ---------------------------------------------------------------------------------------------------------------
typedef struct {
    void *model;
    const engine_vtable_t *vt;
    char *path;
    int prepared;
    int force_matters;   // LFM25_FORCE_EXPERT_CACHE changes the weight upload (MoE with <= 32 experts)
    int force;           // value of the flag the weights were uploaded with
} loaded_model_t;

static int env_force_expert_cache(void) {
    const char *f = getenv("LFM25_FORCE_EXPERT_CACHE");
    return f && f[0] == '1';
}

static int model_reusable(const loaded_model_t *lm, const job_cfg_t *cfg) {
    if (!lm->model || lm->vt != cfg->vtable) return 0;
    if (strcmp(lm->path, cfg->model_path) != 0) return 0;
    if (lm->force_matters && lm->force != env_force_expert_cache()) return 0;
    return 1;
}

// Returns -1 on success, else the exit code. `prepare` = upload the weights to VRAM (everything but --inspect).
static int load_model(job_cfg_t *cfg, int prepare, loaded_model_t *lm) {
    const engine_vtable_t *vtable = cfg->vtable;
    memset(lm, 0, sizeof(*lm));
    fprintf(stderr, "[Tuff] Loading GGUF model from: %s\n", cfg->model_path);
    void *model = vtable->model_load(cfg->model_path);
    if (!model) {
        fprintf(stderr, "Failed to load model from %s\n", cfg->model_path);
        return 1;
    }
    tm_mark("model_load (gguf parse + mmap)");

    // Iteration 11: warm the model weight bytes (especially the lazy expert region) into
    // RAM before any timed decode, so miss-fill reads hit the page cache instead of disk.
    {
        double rss_before = vmrss_mib();
        double tw0 = omp_get_wtime();
        tuff_gguf_warmup_memory(vtable->model_get_gguf(model));
        double tw1 = omp_get_wtime();
        double rss_after = vmrss_mib();
        fprintf(stderr, "[Tuff] Page-warmup: %.2f s (one-time, pre-decode); VmRSS %.0f MiB -> %.0f MiB\n",
                tw1 - tw0, rss_before, rss_after);
    }
    tm_mark("page_warmup");

    lm->model = model; lm->vt = vtable; lm->path = strdup(cfg->model_path);
    if (cfg->is_lfm) {
        const lfm25_model_t *lmod = (const lfm25_model_t*)model;
        lm->force_matters = lmod->is_moe && lmod->expert_count <= 32;
        lm->force = env_force_expert_cache();
    }
    if (!prepare) return -1;

    // M2: upload dense weights to VRAM once, before any decode.
    if (vtable->gpu_prepare(model, &cfg->max_context_len, cfg->fill_ram ? 1 : 0) != 0) {
        fprintf(stderr, "[Tuff] ERROR: GPU preparation failed for %s (model not supported by the %s engine)\n", cfg->model_path, vtable->name);
        vtable->model_free(model);
        free(lm->path);
        memset(lm, 0, sizeof(*lm));
        return 1;
    }
    lm->prepared = 1;
    tm_mark("gpu_prepare (cuda init + weight upload)");
    return -1;
}

static void unload_model(loaded_model_t *lm) {
    if (!lm->model) return;
    if (lm->prepared) lm->vt->gpu_shutdown(lm->model);
    lm->vt->model_free(lm->model);
    free(lm->path);
    memset(lm, 0, sizeof(*lm));
}


static void plato_eval_logits(const float *logits, uint32_t V, int32_t target_id,
                              int *top1_hit, int *top5_hit, double *logp, int32_t *top1_id) {
    float top5_val[5] = { -1e30f, -1e30f, -1e30f, -1e30f, -1e30f };
    int32_t top5_idx[5] = { -1, -1, -1, -1, -1 };
    float max_v = -1e30f;
    for (uint32_t v = 0; v < V; ++v) {
        float x = logits[v];
        if (x > max_v) max_v = x;
        if (x > top5_val[4]) {
            int pos = 4;
            while (pos > 0 && x > top5_val[pos - 1]) {
                top5_val[pos] = top5_val[pos - 1];
                top5_idx[pos] = top5_idx[pos - 1];
                pos--;
            }
            top5_val[pos] = x;
            top5_idx[pos] = (int32_t)v;
        }
    }
    double sum_exp = 0.0;
    for (uint32_t v = 0; v < V; ++v) {
        sum_exp += exp((double)logits[v] - (double)max_v);
    }
    double lse = (double)max_v + log(sum_exp);
    *top1_id = top5_idx[0];
    *top1_hit = (top5_idx[0] == target_id) ? 1 : 0;
    int hit5 = 0;
    for (int k = 0; k < 5; ++k) if (top5_idx[k] == target_id) hit5 = 1;
    *top5_hit = hit5;
    *logp = (target_id >= 0 && (uint32_t)target_id < V) ? ((double)logits[target_id] - lse) : -1e9;
}

static void plato_get_dims(const job_cfg_t *cfg, void *model, uint32_t *n_layers_out, uint32_t *dim_out, uint32_t *vocab_out) {
    if (cfg->arch == TUFF_ARCH_QWEN35MOE) {
        model_t *m = (model_t*)model;
        *n_layers_out = m->block_count - m->nextn_predict_layers;
        *dim_out = m->embedding_length;
        *vocab_out = m->vocab_size;
    } else if (cfg->arch == TUFF_ARCH_LFM2 || cfg->arch == TUFF_ARCH_LFM2MOE) {
        lfm25_model_t *m = (lfm25_model_t*)model;
        *n_layers_out = m->block_count;
        *dim_out = m->embedding_length;
        *vocab_out = m->vocab_size;
    } else {
        inkling2_model_t *m = (inkling2_model_t*)model;
        *n_layers_out = m->n_slots;
        *dim_out = m->embedding_length;
        *vocab_out = m->vocab_size_unpadded;
    }
}

static void plato_reset_ctx(const job_cfg_t *cfg, void *eng) {
    if (cfg->arch == TUFF_ARCH_QWEN35MOE) engine_reset_context((engine_t*)eng);
    else if (cfg->arch == TUFF_ARCH_LFM2 || cfg->arch == TUFF_ARCH_LFM2MOE) lfm25_engine_reset_context((lfm25_engine_t*)eng);
    else if (cfg->arch == TUFF_ARCH_INKLING2_LOOP) inkling2_engine_reset_context((inkling2_engine_t*)eng);
}

static void plato_set_cap(const job_cfg_t *cfg, int active, float *dst) {
    if (cfg->arch == TUFF_ARCH_QWEN35MOE) engine_plato_set_capture(active, dst);
    else if (cfg->arch == TUFF_ARCH_LFM2 || cfg->arch == TUFF_ARCH_LFM2MOE) lfm25_plato_set_capture(active, dst);
    else if (cfg->arch == TUFF_ARCH_INKLING2_LOOP) inkling2_plato_set_capture(active, dst);
}

static void plato_set_inj(const job_cfg_t *cfg, int layer_0idx, const float *src) {
    if (cfg->arch == TUFF_ARCH_QWEN35MOE) engine_plato_set_inject(layer_0idx, src);
    else if (cfg->arch == TUFF_ARCH_LFM2 || cfg->arch == TUFF_ARCH_LFM2MOE) lfm25_plato_set_inject(layer_0idx, src);
    else if (cfg->arch == TUFF_ARCH_INKLING2_LOOP) inkling2_plato_set_inject(layer_0idx, src);
}

static int run_plato_extract(const engine_vtable_t *vtable, void *model, const job_cfg_t *cfg) {
    if (cfg->arch != TUFF_ARCH_QWEN35MOE && cfg->arch != TUFF_ARCH_LFM2 &&
        cfg->arch != TUFF_ARCH_LFM2MOE && cfg->arch != TUFF_ARCH_INKLING2_LOOP) {
        fprintf(stderr, "[Plato] ERROR: --plato-extract unsupported arch %d\n", (int)cfg->arch);
        return 2;
    }
    uint32_t n_layers = 0, dim = 0, vocab_size = 0;
    plato_get_dims(cfg, model, &n_layers, &dim, &vocab_size);

    FILE *fj = fopen(cfg->plato_extract_jobs, "r");
    FILE *fh = fopen(cfg->plato_extract_hidden, "wb");
    FILE *fe = fopen(cfg->plato_extract_eval, "w");
    if (!fj || !fh || !fe) {
        fprintf(stderr, "[Plato] ERROR: failed to open extract I/O files\n");
        if (fj) fclose(fj);
        if (fh) fclose(fh);
        if (fe) fclose(fe);
        return 3;
    }
    fprintf(fe, "job_idx\ttop1_hit\ttop5_hit\tlogp\ttop1_id\n");

    int ctx_len = cfg->max_context_len < 256 ? cfg->max_context_len : 256;
    if (ctx_len < 64) ctx_len = 64;
    void *eng = vtable->engine_init(model, ctx_len);
    if (!eng) { fclose(fj); fclose(fh); fclose(fe); return 3; }
    sampler_params_t sp = cfg->sampler_params;
    sp.temp = 0.0f;
    vtable->engine_set_sampler(eng, &sp);

    float *hidden_buf = (float*)malloc((size_t)n_layers * dim * sizeof(float));
    char line[4096];
    int job_idx = 0;
    double t0 = omp_get_wtime();

    while (fgets(line, sizeof(line), fj)) {
        if (line[0] == '\n' || line[0] == '\0' || line[0] == '#') continue;
        char *p = line;
        int subj_pos = (int)strtol(p, &p, 10);
        int32_t target_id = (int32_t)strtol(p, &p, 10);
        int n_toks = (int)strtol(p, &p, 10);
        if (n_toks <= 0 || n_toks > 256 || subj_pos <= 0 || subj_pos >= n_toks) {
            fprintf(stderr, "[Plato] ERROR: invalid extract job %d (subj_pos=%d, n_toks=%d)\n", job_idx, subj_pos, n_toks);
            free(hidden_buf); vtable->engine_free(eng); fclose(fj); fclose(fh); fclose(fe);
            return 2;
        }
        int32_t toks[256];
        for (int i = 0; i < n_toks; ++i) toks[i] = (int32_t)strtol(p, &p, 10);

        plato_reset_ctx(cfg, eng);
        int run_len = (target_id >= 0) ? n_toks : (subj_pos + 1);
        for (int pos = 0; pos < run_len; ++pos) {
            plato_set_cap(cfg, pos == subj_pos ? 1 : 0, pos == subj_pos ? hidden_buf : NULL);
            int want_logits = (target_id >= 0 && pos == run_len - 1);
            tuff_logit_capture_enable(want_logits);
            int32_t next = vtable->engine_forward_token(eng, toks[pos], pos);
            if (next < 0) { fprintf(stderr, "[Plato] ERROR: forward failed\n"); return 3; }
            if (want_logits) {
                uint32_t nv = 0;
                const float *lg = tuff_logit_capture_take(&nv);
                if (!lg || nv != vocab_size) {
                    fprintf(stderr, "[Plato] ERROR: logit capture failed (%u vs %u)\n", nv, vocab_size);
                    return 3;
                }
                int h1 = 0, h5 = 0;
                double lp = 0.0;
                int32_t t1 = -1;
                plato_eval_logits(lg, vocab_size, target_id, &h1, &h5, &lp, &t1);
                fprintf(fe, "%d\t%d\t%d\t%.6f\t%d\n", job_idx, h1, h5, lp, t1);
            }
        }
        plato_set_cap(cfg, 0, NULL);
        if (fwrite(hidden_buf, sizeof(float), (size_t)n_layers * dim, fh) != (size_t)n_layers * dim) {
            fprintf(stderr, "[Plato] ERROR: failed writing hidden_buf\n");
            return 3;
        }
        job_idx++;
        if (job_idx % 100 == 0) {
            fprintf(stderr, "[Plato] --plato-extract: %d jobs (%.1fs)\n", job_idx, omp_get_wtime() - t0);
        }
    }
    tuff_logit_capture_enable(0);
    fprintf(stderr, "[Plato] --plato-extract done: %d jobs in %.2fs\n", job_idx, omp_get_wtime() - t0);
    free(hidden_buf);
    vtable->engine_free(eng);
    fclose(fj); fclose(fh); fclose(fe);
    return 0;
}

static int run_plato_swap(const engine_vtable_t *vtable, void *model, const job_cfg_t *cfg) {
    if (cfg->arch != TUFF_ARCH_QWEN35MOE && cfg->arch != TUFF_ARCH_LFM2 &&
        cfg->arch != TUFF_ARCH_LFM2MOE && cfg->arch != TUFF_ARCH_INKLING2_LOOP) {
        fprintf(stderr, "[Plato] ERROR: --plato-swap unsupported arch %d\n", (int)cfg->arch);
        return 2;
    }
    uint32_t n_layers_unused = 0, dim = 0, vocab_size = 0;
    plato_get_dims(cfg, model, &n_layers_unused, &dim, &vocab_size);

    FILE *fs = fopen(cfg->plato_swap_spec, "r");
    FILE *fv = fopen(cfg->plato_swap_vecs, "rb");
    FILE *fe = fopen(cfg->plato_swap_eval, "w");
    if (!fs || !fv || !fe) {
        fprintf(stderr, "[Plato] ERROR: failed to open swap I/O files\n");
        if (fs) fclose(fs);
        if (fv) fclose(fv);
        if (fe) fclose(fe);
        return 3;
    }
    char line[4096];
    if (!fgets(line, sizeof(line), fs)) {
        fprintf(stderr, "[Plato] ERROR: empty spec file\n");
        return 2;
    }
    char *p = line;
    int placeholder_pos = (int)strtol(p, &p, 10);
    int n_toks = (int)strtol(p, &p, 10);
    if (n_toks <= 0 || n_toks > 256 || placeholder_pos <= 0 || placeholder_pos >= n_toks) {
        fprintf(stderr, "[Plato] ERROR: invalid header (placeholder_pos=%d, n_toks=%d)\n", placeholder_pos, n_toks);
        return 2;
    }
    int32_t toks[256];
    for (int i = 0; i < n_toks; ++i) toks[i] = (int32_t)strtol(p, &p, 10);

    fprintf(fe, "config_id\trow_idx\ttop1_hit\ttop5_hit\tlogp\ttop1_id\n");

    int ctx_len = cfg->max_context_len < 256 ? cfg->max_context_len : 256;
    if (ctx_len < 64) ctx_len = 64;
    void *eng = vtable->engine_init(model, ctx_len);
    if (!eng) { fclose(fs); fclose(fv); fclose(fe); return 3; }
    sampler_params_t sp = cfg->sampler_params;
    sp.temp = 0.0f;
    vtable->engine_set_sampler(eng, &sp);

    float *vec = (float*)malloc((size_t)dim * sizeof(float));
    int count = 0;
    double t0 = omp_get_wtime();

    while (fgets(line, sizeof(line), fs)) {
        if (line[0] == '\n' || line[0] == '\0' || line[0] == '#') continue;
        char config_id[128];
        int row_idx = 0, layer_0idx = -1;
        int32_t target_id = -1;
        if (sscanf(line, "%127s %d %d %d", config_id, &row_idx, &layer_0idx, &target_id) != 4) {
            fprintf(stderr, "[Plato] ERROR: bad swap spec line: %s", line);
            return 2;
        }
        if (fread(vec, sizeof(float), dim, fv) != dim) {
            fprintf(stderr, "[Plato] ERROR: short read from vecs.f32 at row %d\n", count);
            return 3;
        }

        plato_reset_ctx(cfg, eng);
        for (int pos = 0; pos < n_toks; ++pos) {
            plato_set_inj(cfg, pos == placeholder_pos ? layer_0idx : -1,
                          pos == placeholder_pos ? vec : NULL);
            int want_logits = (pos == n_toks - 1);
            tuff_logit_capture_enable(want_logits);
            int32_t next = vtable->engine_forward_token(eng, toks[pos], pos);
            if (next < 0) { fprintf(stderr, "[Plato] ERROR: swap forward failed\n"); return 3; }
            if (want_logits) {
                uint32_t nv = 0;
                const float *lg = tuff_logit_capture_take(&nv);
                if (!lg || nv != vocab_size) {
                    fprintf(stderr, "[Plato] ERROR: swap logit capture failed\n");
                    return 3;
                }
                int h1 = 0, h5 = 0;
                double lp = 0.0;
                int32_t t1 = -1;
                plato_eval_logits(lg, vocab_size, target_id, &h1, &h5, &lp, &t1);
                fprintf(fe, "%s\t%d\t%d\t%d\t%.6f\t%d\n", config_id, row_idx, h1, h5, lp, t1);
            }
        }
        plato_set_inj(cfg, -1, NULL);
        count++;
        if (count % 500 == 0) {
            fprintf(stderr, "[Plato] --plato-swap: %d rows (%.1fs)\n", count, omp_get_wtime() - t0);
        }
    }
    tuff_logit_capture_enable(0);
    fprintf(stderr, "[Plato] --plato-swap done: %d rows in %.2fs\n", count, omp_get_wtime() - t0);
    free(vec);
    vtable->engine_free(eng);
    fclose(fs); fclose(fv); fclose(fe);
    return 0;
}

static int run_plato_fs_extract(const engine_vtable_t *vtable, void *model, const job_cfg_t *cfg) {
    if (cfg->arch != TUFF_ARCH_QWEN35MOE) {
        fprintf(stderr, "[PlatoFS] ERROR: requires qwen35moe\n");
        return 2;
    }
    model_t *m = (model_t*)model;
    uint32_t dim = m->embedding_length;
    uint32_t vocab_size = m->vocab_size;

    FILE *fs = fopen(cfg->plato_fs_extract_seqs, "r");
    FILE *fh = fopen(cfg->plato_fs_extract_hidden, "wb");
    FILE *fp = fopen(cfg->plato_fs_extract_ppl, "w");
    if (!fs || !fh || !fp) {
        fprintf(stderr, "[PlatoFS] ERROR: failed opening files\n");
        if (fs) fclose(fs);
        if (fh) fclose(fh);
        if (fp) fclose(fp);
        return 3;
    }
    fprintf(fp, "seq_id\tn_eval\tmean_nll\tppl\ttop1_acc\telapsed_s\n");

    int ctx_len = cfg->max_context_len < 512 ? cfg->max_context_len : 512;
    if (ctx_len < 128) ctx_len = 128;
    void *eng = vtable->engine_init(model, ctx_len);
    if (!eng) { fclose(fs); fclose(fh); fclose(fp); return 3; }
    sampler_params_t sp = cfg->sampler_params;
    sp.temp = 0.0f;
    vtable->engine_set_sampler(eng, &sp);

    float *vec = (float*)malloc((size_t)dim * sizeof(float));
    char line[16384];
    double tot_nll = 0.0, tot_time = 0.0;
    long tot_eval = 0, tot_hits = 0, tot_toks = 0;

    while (fgets(line, sizeof(line), fs)) {
        if (line[0] == '\n' || line[0] == '\0' || line[0] == '#') continue;
        char *p = line;
        int seq_id = (int)strtol(p, &p, 10);
        int n_toks = (int)strtol(p, &p, 10);
        if (n_toks < 2 || n_toks > 512) {
            fprintf(stderr, "[PlatoFS] ERROR: invalid n_toks=%d\n", n_toks);
            return 2;
        }
        int32_t toks[512];
        for (int i = 0; i < n_toks; ++i) toks[i] = (int32_t)strtol(p, &p, 10);

        engine_reset_context((engine_t*)eng);
        double seq_nll = 0.0;
        int seq_hits = 0;
        double t0 = omp_get_wtime();

        for (int pos = 0; pos < n_toks; ++pos) {
            engine_plato_set_single_capture(cfg->plato_fs_extract_layer, vec);
            int want_logits = (pos + 1 < n_toks);
            tuff_logit_capture_enable(want_logits);
            int32_t next = engine_forward_token((engine_t*)eng, toks[pos], pos);
            if (next < 0) return 3;
            if (fwrite(vec, sizeof(float), dim, fh) != dim) return 3;
            if (want_logits) {
                uint32_t nv = 0;
                const float *lg = tuff_logit_capture_take(&nv);
                if (!lg || nv != vocab_size) return 3;
                int h1 = 0, h5 = 0;
                double lp = 0.0;
                int32_t t1 = -1;
                plato_eval_logits(lg, vocab_size, toks[pos + 1], &h1, &h5, &lp, &t1);
                seq_nll += -lp;
                seq_hits += h1;
            }
        }
        double dt = omp_get_wtime() - t0;
        engine_plato_set_single_capture(-1, NULL);
        int n_eval = n_toks - 1;
        double mnll = seq_nll / (double)n_eval;
        fprintf(fp, "%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\n",
                seq_id, n_eval, mnll, exp(mnll), (double)seq_hits / (double)n_eval, dt);
        tot_nll += seq_nll;
        tot_hits += seq_hits;
        tot_eval += n_eval;
        tot_toks += n_toks;
        tot_time += dt;
    }
    tuff_logit_capture_enable(0);
    double g_nll = tot_nll / (double)tot_eval;
    fprintf(stderr, "[PlatoFS-Extract L%d] toks=%ld eval=%ld PPL=%.4f top1=%.4f time=%.2fs (%.2f tok/s)\n",
            cfg->plato_fs_extract_layer, tot_toks, tot_eval, exp(g_nll),
            (double)tot_hits / (double)tot_eval, tot_time, (double)tot_toks / tot_time);

    free(vec);
    vtable->engine_free(eng);
    fclose(fs); fclose(fh); fclose(fp);
    return 0;
}

static int run_plato_fs_eval(const engine_vtable_t *vtable, void *model, const job_cfg_t *cfg) {
    if (cfg->arch != TUFF_ARCH_QWEN35MOE) {
        fprintf(stderr, "[PlatoFS] ERROR: requires qwen35moe\n");
        return 2;
    }
    model_t *m = (model_t*)model;
    uint32_t dim = m->embedding_length;
    uint32_t vocab_size = m->vocab_size;

    FILE *fs = fopen(cfg->plato_fs_eval_seqs, "r");
    FILE *fv = fopen(cfg->plato_fs_eval_vecs, "rb");
    FILE *fp = fopen(cfg->plato_fs_eval_ppl, "w");
    if (!fs || !fv || !fp) {
        fprintf(stderr, "[PlatoFS] ERROR: failed opening eval files\n");
        if (fs) fclose(fs);
        if (fv) fclose(fv);
        if (fp) fclose(fp);
        return 3;
    }
    fprintf(fp, "seq_id\tn_eval\tmean_nll\tppl\ttop1_acc\telapsed_s\n");

    int ctx_len = cfg->max_context_len < 512 ? cfg->max_context_len : 512;
    if (ctx_len < 128) ctx_len = 128;
    void *eng = vtable->engine_init(model, ctx_len);
    if (!eng) { fclose(fs); fclose(fv); fclose(fp); return 3; }
    sampler_params_t sp = cfg->sampler_params;
    sp.temp = 0.0f;
    vtable->engine_set_sampler(eng, &sp);

    float *vec = (float*)malloc((size_t)dim * sizeof(float));
    char line[16384];
    double tot_nll = 0.0, tot_time = 0.0;
    long tot_eval = 0, tot_hits = 0, tot_toks = 0;

    while (fgets(line, sizeof(line), fs)) {
        if (line[0] == '\n' || line[0] == '\0' || line[0] == '#') continue;
        char *p = line;
        int seq_id = (int)strtol(p, &p, 10);
        int n_toks = (int)strtol(p, &p, 10);
        if (n_toks < 2 || n_toks > 512) return 2;
        int32_t toks[512];
        for (int i = 0; i < n_toks; ++i) toks[i] = (int32_t)strtol(p, &p, 10);

        engine_reset_context((engine_t*)eng);
        double seq_nll = 0.0;
        int seq_hits = 0;
        double t0 = omp_get_wtime();

        for (int pos = 0; pos < n_toks; ++pos) {
            if (fread(vec, sizeof(float), dim, fv) != dim) {
                fprintf(stderr, "[PlatoFS] ERROR: short read vecs\n");
                return 3;
            }
            engine_plato_set_skip_inject(cfg->plato_fs_eval_layer, vec);
            int want_logits = (pos + 1 < n_toks);
            tuff_logit_capture_enable(want_logits);
            int32_t next = engine_forward_token((engine_t*)eng, toks[pos], pos);
            if (next < 0) return 3;
            if (want_logits) {
                uint32_t nv = 0;
                const float *lg = tuff_logit_capture_take(&nv);
                if (!lg || nv != vocab_size) return 3;
                int h1 = 0, h5 = 0;
                double lp = 0.0;
                int32_t t1 = -1;
                plato_eval_logits(lg, vocab_size, toks[pos + 1], &h1, &h5, &lp, &t1);
                seq_nll += -lp;
                seq_hits += h1;
            }
        }
        double dt = omp_get_wtime() - t0;
        engine_plato_set_skip_inject(0, NULL);
        int n_eval = n_toks - 1;
        double mnll = seq_nll / (double)n_eval;
        fprintf(fp, "%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\n",
                seq_id, n_eval, mnll, exp(mnll), (double)seq_hits / (double)n_eval, dt);
        tot_nll += seq_nll;
        tot_hits += seq_hits;
        tot_eval += n_eval;
        tot_toks += n_toks;
        tot_time += dt;
    }
    tuff_logit_capture_enable(0);
    double g_nll = tot_nll / (double)tot_eval;
    fprintf(stderr, "[PlatoFS-Eval startL=%d] toks=%ld eval=%ld PPL=%.4f top1=%.4f time=%.2fs (%.2f tok/s)\n",
            cfg->plato_fs_eval_layer, tot_toks, tot_eval, exp(g_nll),
            (double)tot_hits / (double)tot_eval, tot_time, (double)tot_toks / tot_time);

    free(vec);
    vtable->engine_free(eng);
    fclose(fs); fclose(fv); fclose(fp);
    return 0;
}

static int run_job(const engine_vtable_t *vtable, void *model, job_cfg_t *cfg) {
    const char *prompt = cfg->prompt;
    const char *system_prompt = cfg->system_prompt;
    const char *log_filepath = cfg->log_filepath;
    const char *model_path = cfg->model_path;
    int max_context_len = cfg->max_context_len;
    int max_gen_tokens = cfg->max_gen_tokens;
    const bool chat_mode = cfg->chat_mode;
    const bool bench_dense_batch = cfg->bench_dense_batch;
    const bool dump_tokens_mode = cfg->dump_tokens_mode;
    const bool spec_mtp_mode = cfg->spec_mtp_mode;
    const bool spec_measure_mode = cfg->spec_measure_mode;
    const char *spec_draft_model = cfg->spec_draft_model;
    const char *dump_logits_path = cfg->dump_logits_path;
    const int n_warmup = cfg->n_warmup, n_runs = cfg->n_runs, n_predict = cfg->n_predict;
    sampler_params_t sampler_params = cfg->sampler_params;
    const char *teacher_force_path = cfg->teacher_force_path;
    const int tf_batch = cfg->tf_batch;
    // Qwen: the n>2 batched forward is not bit-identical to engine_forward_token (and its CPU-miss
    // path was measured non-deterministic run to run), so the prompt goes token by token unless
    // --prefill-batch / LFM25_PREFILL_BATCH asks for the batch explicitly.
    const int prefill_batch = (cfg->arch == TUFF_ARCH_QWEN35MOE && !cfg->prefill_batch_explicit) ? 1 : cfg->prefill_batch;
    const bool prefill_batch_explicit = cfg->prefill_batch_explicit;
    const bool tf_rollback = cfg->tf_rollback;
    const tuff_arch_t arch = cfg->arch;
    const int is_lfm = cfg->is_lfm;
    const bool lfm_spec = cfg->lfm_spec;
    const int spec_nmax = cfg->spec_nmax, spec_nmin = cfg->spec_nmin, spec_kfix = cfg->spec_kfix, spec_k_max = cfg->spec_k_max;
    (void)bench_dense_batch; (void)spec_draft_model;

    if (cfg->inspect_mode) {
        vtable->model_print_inspection(model);
        return 0;
    }
    if (cfg->plato_tok_in) {
        tokenizer_t *ptok = tokenizer_init(vtable->model_get_gguf(model));
        if (!ptok) { fprintf(stderr, "[Plato] ERROR: tokenizer_init failed\n"); return 3; }
        FILE *fi = fopen(cfg->plato_tok_in, "r");
        FILE *fo = fopen(cfg->plato_tok_out, "w");
        if (!fi || !fo) {
            fprintf(stderr, "[Plato] ERROR: failed to open tokenize I/O files\n");
            if (fi) fclose(fi);
            if (fo) fclose(fo);
            tokenizer_free(ptok);
            return 3;
        }
        char buf[4096];
        int32_t tids[512];
        while (fgets(buf, sizeof(buf), fi)) {
            size_t len = strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
            int n = tokenizer_tokenize(ptok, buf, tids, 512);
            for (int k = 0; k < n; ++k) {
                fprintf(fo, "%s%d", k ? " " : "", tids[k]);
            }
            fprintf(fo, "\n");
        }
        fclose(fi);
        fclose(fo);
        tokenizer_free(ptok);
        return 0;
    }
    if (cfg->plato_extract_jobs) {
        return run_plato_extract(vtable, model, cfg);
    }
    if (cfg->plato_swap_spec) {
        return run_plato_swap(vtable, model, cfg);
    }
    if (cfg->plato_fs_extract_seqs) {
        return run_plato_fs_extract(vtable, model, cfg);
    }
    if (cfg->plato_fs_eval_seqs) {
        return run_plato_fs_eval(vtable, model, cfg);
    }
    if (n_runs < 1 || n_warmup < 0 || n_predict < 1) return 2;   // job_prepare() rejects these already

    spec_static_costs(arch);   // the cost table is per-job state: never inherit a previous job's measurement

    if (arch == TUFF_ARCH_QWEN35MOE) {
        model_t *qm = (model_t*)model;
        // M4 sub-step A self-test for the Q4_K expert kernel (TUFF_EXPERT_SELFTEST=1).
        if (getenv("TUFF_EXPERT_SELFTEST")) gpu_selftest_q4k(qm);

        // H7 stage 1: is the second token free in a dense projection?
        if (bench_dense_batch) {
            for (uint32_t l = 0; l < qm->block_count; ++l) {
                model_layer_t *L = &qm->layers[l];
                if (L->type == LAYER_TYPE_ATTENTION || !L->attn_qkv.dev) continue;
                gpu_bench_dense_batch(&L->attn_qkv, (int)qm->embedding_length,
                                      (int)qm->ssm_qkv_dim, 200);
                break;
            }
            gpu_bench_head_batch(&qm->output_weight, (int)qm->embedding_length,
                                 (int)qm->vocab_size, 50);
            return 0;
        }
    }

    tokenizer_t *tok = tokenizer_init(vtable->model_get_gguf(model));
    tm_mark("tokenizer_init");

    if (chat_mode) {
        if (arch != TUFF_ARCH_QWEN35MOE) {
            fprintf(stderr, "[Tuff] Interactive chat is currently only supported for Qwen models.\n");
            tokenizer_free(tok);
            return 1;
        }
        chat_config_t cfg;
        cfg.model_path = model_path;
        cfg.system_prompt = system_prompt;
        cfg.log_filepath = log_filepath;
        cfg.max_context_len = max_context_len;
        cfg.max_gen_tokens = max_gen_tokens;
        cfg.spec_mtp = spec_mtp_mode;
        cfg.n_gpu_expert_layers = g_n_gpu_expert_layers;
        cfg.sampler = sampler_params;

        int rc = run_interactive_chat((model_t*)model, tok, &cfg);
        tokenizer_free(tok);
        return rc;
    }

    int32_t *prompt_tokens = (int32_t*)malloc((size_t)max_context_len * sizeof(int32_t));
    if (!prompt_tokens) {
        fprintf(stderr, "[Tuff] FATAL: failed to allocate prompt_tokens for context length %d\n", max_context_len);
        tokenizer_free(tok);
        return 1;
    }
    int n_prompt = tokenizer_tokenize(tok, prompt, prompt_tokens, max_context_len);
    if (n_prompt <= 0) {
        prompt_tokens[0] = tok->bos_id;
        n_prompt = 1;
    }

    fprintf(stderr, "[Tuff] Prompt tokens (%d): ", n_prompt);
    for (int i = 0; i < n_prompt; ++i) fprintf(stderr, "%d ", prompt_tokens[i]);
    fprintf(stderr, "\n");

    // LFM engines index a fixed KV window: refuse up front a run that would feed positions beyond -c (the engine also
    // rejects out-of-range positions, but failing here is immediate and covers every mode).
    if (is_lfm && !teacher_force_path) {
        long need;
        const char *what;
        if (dump_logits_path) { need = (long)n_prompt + n_predict; what = "--dump-logits (prompt + -n)"; }
        else if (dump_tokens_mode) { need = (long)n_prompt + n_predict; what = "--dump-tokens (prompt + -n)"; }
        else { need = (long)n_prompt + n_warmup + n_predict; what = "generation/bench (prompt + --warmup + -n)"; }
        if (!ctx_fits(what, need, max_context_len)) {
            free(prompt_tokens);
            tokenizer_free(tok);
            return 2;
        }
    }

    if (teacher_force_path) {
        FILE *tf = fopen(teacher_force_path, "r");
        if (!tf) {
            fprintf(stderr, "[Tuff] FATAL: cannot open teacher-force file: %s\n", teacher_force_path);
            tokenizer_free(tok);
            return 2;
        }
        // At most max_context_len reference tokens are ever used; heap-allocated (the default window is 131072).
        int32_t *ref_tokens = (int32_t*)malloc((size_t)max_context_len * sizeof(int32_t));
        const uint32_t tf_vocab_chk = vtable->model_get_vocab_size(model);
        int n_ref = 0, tf_bad = 0, tf_lineno = 0;
        char line[256];
        while (ref_tokens && fgets(line, sizeof(line), tf) && n_ref < max_context_len) {
            int t = 0;
            tf_lineno++;
            if (sscanf(line, "%d", &t) == 1) {
                if (t < 0 || (uint32_t)t >= tf_vocab_chk) {
                    fprintf(stderr, "[Tuff] FATAL: teacher-force file %s line %d: token id %d is outside the vocabulary [0, %u)\n",
                            teacher_force_path, tf_lineno, t, tf_vocab_chk);
                    tf_bad = 1;
                    break;
                }
                ref_tokens[n_ref++] = (int32_t)t;
            }
        }
        fclose(tf);
        if (!ref_tokens) {
            fprintf(stderr, "[Tuff] FATAL: out of memory for the teacher-force reference\n");
            free(prompt_tokens);
            tokenizer_free(tok);
            return 2;
        }
        if (tf_bad) {
            free(ref_tokens);
            free(prompt_tokens);
            tokenizer_free(tok);
            return 2;
        }
        if (n_ref == 0) {
            fprintf(stderr, "[Tuff] FATAL: teacher-force file contained 0 tokens\n");
            free(ref_tokens);
            free(prompt_tokens);
            tokenizer_free(tok);
            return 2;
        }

        int target_steps = (n_predict > 0 && n_predict < n_ref) ? n_predict : n_ref;
        fprintf(stderr, "[Tuff] --teacher-force: testing %d steps against %s\n",
                target_steps, teacher_force_path);
        if (is_lfm && !ctx_fits("--teacher-force (prompt + reference steps)", (long)n_prompt + target_steps, max_context_len)) {
            free(ref_tokens);
            free(prompt_tokens);
            tokenizer_free(tok);
            return 2;
        }

        // With --dump-logits, the teacher-forced pass also writes the logit vector of every
        // step (same CLBRLGT1 format as the free-running dump). Because every step is fed the
        // reference token, vector i lines up 1:1 with reference token i, so the dump can be
        // compared numerically against llama.cpp / an FP64 reference past the first divergence.
        FILE *tf_dump = NULL;
        uint32_t tf_vocab = vtable->model_get_vocab_size(model);
        uint32_t tf_written = 0;
        if (dump_logits_path) {
            tf_dump = fopen(dump_logits_path, "wb");
            uint32_t zero = 0;
            if (!tf_dump || fwrite("CLBRLGT1", 1, 8, tf_dump) != 8 ||
                fwrite(&zero, sizeof(uint32_t), 1, tf_dump) != 1 ||
                fwrite(&tf_vocab, sizeof(uint32_t), 1, tf_dump) != 1) {
                fprintf(stderr, "[Tuff] FATAL: cannot write %s\n", dump_logits_path);
                if (tf_dump) fclose(tf_dump);
                tokenizer_free(tok);
                return 3;
            }
        }

        void *eng = vtable->engine_init(model, max_context_len);
        tm_mark("engine_init");
        if (!eng) {
            fprintf(stderr, "[Tuff] FATAL: engine initialization failed\n");
            if (tf_dump) { fclose(tf_dump); remove(dump_logits_path); }
            free(ref_tokens);
            free(prompt_tokens);
            tokenizer_free(tok);
            return 3;
        }
        vtable->engine_set_sampler(eng, &sampler_params);

        if (tf_rollback && tf_batch < 2) {
            fprintf(stderr, "[Tuff] FATAL: --tf-rollback requires --tf-batch >= 2\n");
            vtable->engine_free(eng);
            tokenizer_free(tok);
            return 2;
        }
        if (tf_batch > 1) {
            if (!vtable->engine_forward_batch || (tf_rollback && !vtable->engine_rollback)) {
                fprintf(stderr, "[Tuff] FATAL: --tf-batch/--tf-rollback are not supported by the %s engine\n", vtable->name);
                vtable->engine_free(eng);
                if (tf_dump) { fclose(tf_dump); remove(dump_logits_path); }
                tokenizer_free(tok);
                return 2;
            }
            // Chunked teacher forcing. The token stream is prompt ++ reference[0..target_steps); the logits row computed
            // for stream position q selected reference step i = q - (n_prompt - 1), exactly as in the single-token loop.
            // Each chunk is run through forward_batch; with --tf-rollback the engine is then rolled back to
            // n_keep = 1 + (chunk_index % B) (clamped to the chunk length) and the next chunk starts at p + n_keep, so the
            // tail positions are computed again. Rows are consumed only for the n_keep accepted positions, i.e. every
            // dumped row is the one from the LAST time its position was computed, in stream order.
            int total = n_prompt + target_steps;
            int32_t *seq = (int32_t*)malloc((size_t)total * sizeof(int32_t));
            float *rows = (float*)malloc((size_t)tf_batch * tf_vocab * sizeof(float));
            if (!seq || !rows) { fprintf(stderr, "[Tuff] FATAL: out of memory\n"); free(seq); free(rows); vtable->engine_free(eng); return 2; }
            for (int q = 0; q < n_prompt; ++q) seq[q] = prompt_tokens[q];
            for (int q = 0; q < target_steps; ++q) seq[n_prompt + q] = ref_tokens[q];

            int matches = 0, first_divergence = -1, dump_ok = 1, n_batches = 0, n_rollbacks = 0;
            int p = 0, chunk = 0;
            while (p < total) {
                int n = total - p < tf_batch ? total - p : tf_batch;
                int32_t am[TF_MAX_BATCH];
                if (vtable->engine_forward_batch(eng, seq + p, n, p, am, rows) != 0) {
                    fprintf(stderr, "[Tuff] FATAL: engine_forward_batch failed at position %d (n=%d)\n", p, n);
                    vtable->engine_free(eng);
                    return 3;
                }
                n_batches++;
                int keep = n;
                if (tf_rollback) {
                    keep = 1 + (chunk % tf_batch);
                    if (keep > n) keep = n;
                    if (vtable->engine_rollback(eng, keep) != 0) {
                        fprintf(stderr, "[Tuff] FATAL: engine_rollback(%d) failed at position %d\n", keep, p);
                        vtable->engine_free(eng);
                        return 3;
                    }
                    if (keep < n) n_rollbacks++;
                }
                for (int j = 0; j < keep; ++j) {
                    int i = p + j - (n_prompt - 1);
                    if (i < 0 || i >= target_steps) continue;
                    const float *lg = rows + (size_t)j * tf_vocab;
                    int32_t expected = ref_tokens[i];
                    int32_t pred_token = am[j];
                    if (tf_dump && dump_ok) {
                        if (fwrite(lg, sizeof(float), tf_vocab, tf_dump) != tf_vocab) dump_ok = 0;
                        else tf_written++;
                    }
                    if (pred_token == expected) {
                        matches++;
                    } else {
                        if (first_divergence < 0) first_divergence = i;
                        char exp_piece[128];
                        snprintf(exp_piece, sizeof exp_piece, "%s", tokenizer_decode(tok, expected));
                        fprintf(stderr, "[TEACHER-FORCING] Mismatch at step %d: expected %d (%s, logit=%.4f), got %d (%s, logit=%.4f), diff=%.6f\n",
                                i, expected, exp_piece, lg[expected], pred_token, tokenizer_decode(tok, pred_token), lg[pred_token],
                                lg[pred_token] - lg[expected]);
                    }
                }
                p += keep;
                chunk++;
            }
            free(seq);
            free(rows);
            tm_mark("teacher-forced decode (tf-batch)");
            fprintf(stderr, "[Tuff] --tf-batch %d%s: %d batches, %d rollbacks\n", tf_batch, tf_rollback ? " --tf-rollback" : "",
                    n_batches, n_rollbacks);

            if (tf_dump) {
                if (dump_ok && (fseek(tf_dump, 8, SEEK_SET) != 0 ||
                                fwrite(&tf_written, sizeof(uint32_t), 1, tf_dump) != 1)) dump_ok = 0;
                if (fclose(tf_dump) != 0) dump_ok = 0;
                if (!dump_ok) {
                    fprintf(stderr, "[Tuff] FATAL: failed writing teacher-forced logits to %s; removing it\n", dump_logits_path);
                    remove(dump_logits_path);
                    vtable->engine_free(eng);
                    tokenizer_free(tok);
                    return 3;
                }
                fprintf(stderr, "[Tuff] wrote %u x %u teacher-forced logits to %s\n", tf_written, tf_vocab, dump_logits_path);
            }
            fprintf(stderr, "\n========================================================================\n");
            fprintf(stderr, " Teacher-Forced Verification Result: %d / %d (%.2f%%) top-1 agreement\n",
                    matches, target_steps, 100.0 * (double)matches / (double)target_steps);
            if (matches == target_steps) {
                fprintf(stderr, " [TEACHER-FORCING] PASS: 100%% per-step agreement over %d tokens\n", target_steps);
            } else {
                fprintf(stderr, " [TEACHER-FORCING] FAIL: first mismatch at step %d\n", first_divergence);
            }
            fprintf(stderr, "========================================================================\n");
            vtable->engine_free(eng);
            free(ref_tokens);
            free(prompt_tokens);
            tokenizer_free(tok);
            return (matches == target_steps) ? 0 : 1;
        }

        // Armed before the prompt so the vector that selected step 0 is captured too.
        tuff_logit_capture_enable(1);
        int pos = 0;
        int32_t pred_token = prompt_tokens[0];
        pred_token = prefill(vtable, eng, prompt_tokens, n_prompt, 0, prefill_batch, prefill_batch_explicit, vtable->model_get_vocab_size(model));
        if (pred_token < 0) job_exit(3);
        pos = n_prompt;

        tm_mark("prefill (prompt forward, incl. graph capture)");
        int matches = 0;
        int first_divergence = -1;
        int dump_ok = 1;
        for (int i = 0; i < target_steps; ++i) {
            int32_t expected = ref_tokens[i];
            uint32_t vn = 0;
            const float *lg = tuff_logit_capture_take(&vn);
            if (tf_dump && dump_ok) {
                if (!lg || vn != tf_vocab || fwrite(lg, sizeof(float), vn, tf_dump) != vn) dump_ok = 0;
                else tf_written++;
            }
            int match = (pred_token == expected);
            if (match) {
                matches++;
            } else {
                if (first_divergence < 0) first_divergence = i;
                float exp_logit = (lg && expected < (int32_t)vn) ? lg[expected] : 0.0f;
                float got_logit = (lg && pred_token < (int32_t)vn) ? lg[pred_token] : 0.0f;
                // tokenizer_decode returns a shared buffer: copy the first piece before the second call.
                char exp_piece[128];
                snprintf(exp_piece, sizeof exp_piece, "%s", tokenizer_decode(tok, expected));
                fprintf(stderr, "[TEACHER-FORCING] Mismatch at step %d: expected %d (%s, logit=%.4f), got %d (%s, logit=%.4f), diff=%.6f\n",
                        i, expected, exp_piece, exp_logit,
                        pred_token, tokenizer_decode(tok, pred_token), got_logit,
                        got_logit - exp_logit);
            }
            // Teacher-force: next step receives expected reference token instead of pred_token
            pred_token = vtable->engine_forward_token(eng, expected, pos++);
            fwd_check(is_lfm, pred_token, pos - 1);
        }
        tuff_logit_capture_enable(0);
        tm_mark("teacher-forced decode");

        if (tf_dump) {
            if (dump_ok && (fseek(tf_dump, 8, SEEK_SET) != 0 ||
                            fwrite(&tf_written, sizeof(uint32_t), 1, tf_dump) != 1)) dump_ok = 0;
            if (fclose(tf_dump) != 0) dump_ok = 0;
            if (!dump_ok) {
                fprintf(stderr, "[Tuff] FATAL: failed writing teacher-forced logits to %s; removing it\n",
                        dump_logits_path);
                remove(dump_logits_path);
                vtable->engine_free(eng);
                tokenizer_free(tok);
                return 3;
            }
            fprintf(stderr, "[Tuff] wrote %u x %u teacher-forced logits to %s\n",
                    tf_written, tf_vocab, dump_logits_path);
        }

        fprintf(stderr, "\n========================================================================\n");
        fprintf(stderr, " Teacher-Forced Verification Result: %d / %d (%.2f%%) top-1 agreement\n",
                matches, target_steps, 100.0 * (double)matches / (double)target_steps);
        if (matches == target_steps) {
            fprintf(stderr, " [TEACHER-FORCING] PASS: 100%% per-step agreement over %d tokens\n", target_steps);
        } else {
            fprintf(stderr, " [TEACHER-FORCING] FAIL: first mismatch at step %d\n", first_divergence);
        }
        fprintf(stderr, "========================================================================\n");

        vtable->engine_free(eng);
        free(ref_tokens);
        free(prompt_tokens);
        tokenizer_free(tok);
        return (matches == target_steps) ? 0 : 1;
    }

    if (dump_logits_path) {
        // Numeric-gate mode (parity.md P0). Same deterministic greedy pass as --dump-tokens
        // (no warmup, no timing protocol, diagnostics on stderr), but each generated token's
        // final logit vector is written to a binary file so two runs -- e.g. TUFF_EXACT=1
        // versus the fast path -- can be compared numerically by scripts/verify_tolerance.py.
        fprintf(stderr, "[Tuff] --dump-logits: generating %d tokens -> %s\n",
                n_predict, dump_logits_path);

        tuff_logit_capture_enable(1);

        void *eng = vtable->engine_init(model, max_context_len);
        tm_mark("engine_init");
        if (!eng) {
            fprintf(stderr, "[Tuff] FATAL: engine initialization failed\n");
            tuff_logit_capture_enable(0);
            tokenizer_free(tok);
            return 3;
        }
        vtable->engine_set_sampler(eng, &sampler_params);
        int pos = 0;
        int32_t curr_token = prompt_tokens[0];
        curr_token = prefill(vtable, eng, prompt_tokens, n_prompt, 0, prefill_batch, prefill_batch_explicit, vtable->model_get_vocab_size(model));
        if (curr_token < 0) job_exit(3);
        pos = n_prompt;

        // The vector left behind by the last prompt forward is the one that selected the
        // first generated token, so the i-th dumped vector lines up 1:1 with the i-th token
        // ID printed by --dump-tokens.
        tm_mark("prefill (prompt forward, incl. graph capture)");
        uint32_t vocab = 0;
        const float *lg = tuff_logit_capture_take(&vocab);
        if (!lg || vocab == 0) {
            fprintf(stderr,
                "[Tuff] FATAL: --dump-logits captured no logits.\n"
                "             The engine-side hook is missing. src/engine.c must call\n"
                "                 tuff_logit_capture(logits, vocab_size);\n"
                "             immediately after `mat_vec(logits, &m->output_weight, norm_x);`\n"
                "             (and #include \"tuff_exact.h\"). Refusing to write a file:\n"
                "             an empty or zero-filled dump would compare as a silent PASS.\n");
            vtable->engine_free(eng);
            tokenizer_free(tok);
            return 3;
        }
        if (vocab != vtable->model_get_vocab_size(model)) {
            fprintf(stderr, "[Tuff] FATAL: captured logit width %u != model vocab_size %u\n",
                    vocab, vtable->model_get_vocab_size(model));
            vtable->engine_free(eng);
            tokenizer_free(tok);
            return 3;
        }

        FILE *fp = fopen(dump_logits_path, "wb");
        if (!fp) {
            fprintf(stderr, "[Tuff] FATAL: cannot open %s for writing: ", dump_logits_path);
            perror(NULL);
            vtable->engine_free(eng);
            tokenizer_free(tok);
            return 3;
        }

        // Header: magic (8 B, no NUL) + uint32 n_tokens + uint32 vocab_size. n_tokens is
        // rewritten at close with the count actually produced.
        uint32_t n_tokens_hdr = 0;
        int hdr_ok = (fwrite("CLBRLGT1", 1, 8, fp) == 8) &&
                     (fwrite(&n_tokens_hdr, sizeof(uint32_t), 1, fp) == 1) &&
                     (fwrite(&vocab, sizeof(uint32_t), 1, fp) == 1);

        uint32_t n_written = 0;
        int io_ok = hdr_ok;
        for (int i = 0; io_ok && i < n_predict; ++i) {
            if (fwrite(lg, sizeof(float), vocab, fp) != vocab) { io_ok = 0; break; }
            n_written++;
            fprintf(stderr, "%s%d", i ? " " : "[Tuff] token IDs: ", curr_token);

            curr_token = vtable->engine_forward_token(eng, curr_token, pos++);
            fwd_check(is_lfm, curr_token, pos - 1);
            uint32_t vn = 0;
            lg = tuff_logit_capture_take(&vn);
            if (i + 1 < n_predict && (!lg || vn != vocab)) {
                fprintf(stderr, "\n[Tuff] FATAL: logit capture dropped out at token %d "
                                "(got width %u, expected %u)\n", i + 1, vn, vocab);
                io_ok = 0;
            }
        }
        fprintf(stderr, "\n");
        tm_mark("decode (dump-logits)");

        if (io_ok && n_written == (uint32_t)n_predict) {
            if (fseek(fp, 8, SEEK_SET) != 0 ||
                fwrite(&n_written, sizeof(uint32_t), 1, fp) != 1) {
                io_ok = 0;
            }
        } else {
            io_ok = 0;
        }
        if (fclose(fp) != 0) io_ok = 0;

        tuff_logit_capture_enable(0);
        vtable->engine_free(eng);
        tokenizer_free(tok);

        if (!io_ok) {
            fprintf(stderr, "[Tuff] FATAL: failed writing %s (%u/%d vectors); removing it "
                            "so nothing downstream reads a truncated dump.\n",
                    dump_logits_path, n_written, n_predict);
            remove(dump_logits_path);
            return 3;
        }
        fprintf(stderr, "[Tuff] wrote %u x %u float32 logits (%zu bytes payload) to %s\n",
                n_written, vocab, (size_t)n_written * vocab * sizeof(float), dump_logits_path);
        return 0;
    }

    if (dump_tokens_mode) {
        // Oracle mode: a single deterministic greedy pass. One token ID per line on stdout;
        // everything else on stderr, so scripts/verify_vs_llama.sh can diff pure token streams.
        fprintf(stderr, "[Tuff] --dump-tokens: generating %d tokens (%s reference oracle)...\n",
                n_predict, vtable->name);

        if (lfm_spec && !spec_kfix) spec_measure_costs(arch, vtable, model, max_context_len, &sampler_params, prompt_tokens, n_prompt, spec_k_max,
                                                   arch == TUFF_ARCH_LFM2 || getenv("LFM25_SPEC_MEASURE") != NULL);
        void *eng = vtable->engine_init(model, max_context_len);
        tm_mark("engine_init");
        if (!eng) {
            fprintf(stderr, "[Tuff] FATAL: engine initialization failed\n");
            tokenizer_free(tok);
            return 3;
        }
        vtable->engine_set_sampler(eng, &sampler_params);
        int pos = 0;
        int32_t curr_token = prompt_tokens[0];
        curr_token = prefill(vtable, eng, prompt_tokens, n_prompt, 0, prefill_batch, prefill_batch_explicit, vtable->model_get_vocab_size(model));
        if (curr_token < 0) job_exit(3);
        pos = n_prompt;
        tm_mark("prefill (prompt forward, incl. graph capture)");
        if (lfm_spec) {
            spec_t sp;
            spec_init(&sp, vtable, max_context_len, spec_nmax, spec_nmin, spec_k_max, spec_kfix);
            spec_begin_run(&sp, eng);
            spec_set_engine_cap(&sp, arch, eng);
            spec_print_policy(&sp);
            for (int i = 0; i < n_prompt; ++i) spec_push(&sp, prompt_tokens[i]);
            spec_push(&sp, curr_token);
            printf("%d\n", curr_token);
            fflush(stdout);
            int printed = 1;
            while (printed < n_predict) {
                int32_t out[SPEC_KMAX + 1];
                int n = spec_step(&sp, curr_token, pos, n_predict - printed, out);
                pos += n;
                for (int q = 0; q < n; ++q) printf("%d\n", out[q]);
                fflush(stdout);
                printed += n;
                curr_token = out[n - 1];
            }
            spec_print_stats(&sp, (unsigned long long)(printed - 1));
            free(sp.hist);
            free(sp.ink_policy);
        } else {
        for (int i = 0; i < n_predict; ++i) {
            printf("%d\n", curr_token);
            fflush(stdout);
            curr_token = vtable->engine_forward_token(eng, curr_token, pos++);
            fwd_check(is_lfm, curr_token, pos - 1);
        }
        }
        tm_mark("decode (dump-tokens)");
        vtable->engine_free(eng);
        tm_mark("engine_free");
        tokenizer_free(tok);
        return 0;
    }

    // Speed-measurement mode: CONTRIBUTING.md protocol — 32 warmup tokens discarded, then a
    // timed block, >=3 runs, report mean +/- spread. All diagnostics on stderr; only the
    // generated text streams to stdout, consistent with keeping stdout clean for the oracle.
    if (n_runs < 3) {
        fprintf(stderr, "[Tuff] WARNING: --runs %d < 3; CONTRIBUTING.md requires >=3 runs "
                        "for a reported number to be honest.\n", n_runs);
    }

    double *tok_per_sec = (double*)malloc((size_t)n_runs * sizeof(double));
    double *prefill_tps = (double*)malloc((size_t)n_runs * sizeof(double));

    drafter_t *drafter = NULL;
    if (spec_draft_model) {
        drafter = drafter_init(spec_draft_model, 8, 0);
    }

    spec_t lfm_sp;
    if (lfm_spec) {
        if (!spec_kfix) spec_measure_costs(arch, vtable, model, max_context_len, &sampler_params, prompt_tokens, n_prompt, spec_k_max,
                                                   arch == TUFF_ARCH_LFM2 || getenv("LFM25_SPEC_MEASURE") != NULL);
        spec_init(&lfm_sp, vtable, max_context_len, spec_nmax, spec_nmin, spec_k_max, spec_kfix);
        spec_print_policy(&lfm_sp);
    }

    for (int run = 0; run < n_runs; ++run) {
        void *eng = vtable->engine_init(model, max_context_len);
        tm_mark("engine_init");
        if (!eng) {
            fprintf(stderr, "[Tuff] FATAL: engine initialization failed (run %d)\n", run + 1);
            if (lfm_spec) { free(lfm_sp.hist); free(lfm_sp.ink_policy); }
            if (drafter) drafter_free(drafter);
            free(tok_per_sec);
            free(prefill_tps);
            tokenizer_free(tok);
            return 3;
        }
        vtable->engine_set_sampler(eng, &sampler_params);
        int pos = 0;
        int32_t curr_token = prompt_tokens[0];

        int32_t *warmup_seq = (int32_t*)malloc((size_t)(n_prompt + n_warmup + 1) * sizeof(int32_t));
        memcpy(warmup_seq, prompt_tokens, (size_t)n_prompt * sizeof(int32_t));

        double pf_t0 = omp_get_wtime();
        curr_token = prefill(vtable, eng, prompt_tokens, n_prompt, 0, prefill_batch, prefill_batch_explicit, vtable->model_get_vocab_size(model));
        double pf_t1 = omp_get_wtime();
        if (curr_token < 0) job_exit(3);
        double pf_dt = pf_t1 - pf_t0;
        prefill_tps[run] = (pf_dt > 0.0) ? (double)n_prompt / pf_dt : 0.0;
        pos = n_prompt;
        tm_mark("prefill (prompt forward, incl. graph capture)");
        if (lfm_spec) {
            spec_begin_run(&lfm_sp, eng);
            spec_set_engine_cap(&lfm_sp, arch, eng);
            for (int i = 0; i < n_prompt; ++i) spec_push(&lfm_sp, prompt_tokens[i]);
            spec_push(&lfm_sp, curr_token);
        }

        for (int i = 0; i < n_warmup; ++i) {
            warmup_seq[n_prompt + i] = curr_token;
            curr_token = vtable->engine_forward_token(eng, curr_token, pos++);
            fwd_check(is_lfm, curr_token, pos - 1);
            if (lfm_spec) spec_push(&lfm_sp, curr_token);
        }

        tm_mark("warmup");
        if (drafter && arch == TUFF_ARCH_QWEN35MOE) {
            drafter_prefill(drafter, warmup_seq, n_prompt + n_warmup);
            engine_set_drafter((engine_t*)eng, drafter);
        }
        free(warmup_seq);

        if (run == 0) fprintf(stderr, "[Tuff] Generated text (run 0, includes warmup+timed): ");
        if (getenv("TUFF_TRACE") && run == 0) {
            cupti_profiler_start();
        }
        double t0 = omp_get_wtime();
        int n_generated = 0;
        int n_drafts = 0, n_accepted = 0;
        // --spec-mtp now DECODES speculatively (H7). Each step verifies the draft in a
        // two-column trunk pass and emits one or two verified tokens; --spec-measure keeps
        // the old behaviour, which only compares the draft with the token the model chose
        // anyway and throws it away. Both emit only tokens the real trunk produced, so the
        // tok/s from either is comparable with the non-spec number.
        spec_stats_t sstat;
        memset(&sstat, 0, sizeof(sstat));
        int32_t pending_draft = -1;
        while (n_generated < n_predict) {
            if (run == 0) {
                fputs(tokenizer_decode(tok, curr_token), stdout);
                fflush(stdout);
            }

            if (lfm_spec) {
                int32_t out[SPEC_KMAX + 1];
                int n = spec_step(&lfm_sp, curr_token, pos, n_predict - n_generated, out);
                if (run == 0) {
                    for (int q = 0; q < n - 1; ++q) {
                        fputs(tokenizer_decode(tok, out[q]), stdout);
                        fflush(stdout);
                    }
                }
                curr_token = out[n - 1];
                pos += n;
                n_generated += n;
                continue;
            }

            if (spec_mtp_mode && !spec_measure_mode &&
                (arch == TUFF_ARCH_QWEN4_MOE || arch == TUFF_ARCH_QWEN4EXP_MOE)) {
                int32_t emitted[4];
                int d_inc = 0, a_inc = 0;
                int n = qwen4_engine_spec_step((qwen4_engine_t*)eng, curr_token, pos, emitted, &d_inc, &a_inc);
                sstat.steps++;
                sstat.drafted += d_inc;
                sstat.accepted += a_inc;
                sstat.tokens_emitted += n;
                if (run == 0) {
                    for (int k = 0; k < n - 1; ++k) {
                        fputs(tokenizer_decode(tok, emitted[k]), stdout);
                        fflush(stdout);
                    }
                }
                curr_token = emitted[n - 1];
                pos += n;
                n_generated += n;
                continue;
            }

            if (spec_mtp_mode && !spec_measure_mode && arch == TUFF_ARCH_QWEN35MOE) {
                int32_t emitted[4], next_tok = -1;
                int n = engine_spec_step((engine_t*)eng, curr_token, pos, emitted, &next_tok, &sstat);
                if (run == 0) {
                    for (int k = 0; k < n - 1; ++k) {
                        fputs(tokenizer_decode(tok, emitted[k]), stdout);
                        fflush(stdout);
                    }
                }
                curr_token = emitted[n - 1];
                pos += n;
                n_generated += n;
                continue;
            }

            int32_t next_tok = vtable->engine_forward_token(eng, curr_token, pos++);
            fwd_check(is_lfm, next_tok, pos - 1);
            n_generated++;

            if (spec_measure_mode && arch == TUFF_ARCH_QWEN35MOE) {
                if (pending_draft >= 0) {
                    n_drafts++;
                    if (pending_draft == next_tok) n_accepted++;
                }
                pending_draft = engine_get_last_draft_token((const engine_t*)eng);
            }
            curr_token = next_tok;
        }
        double t1 = omp_get_wtime();
        tm_mark("decode (timed)");
        if (run == 0) fprintf(stderr, "\n");
        if (getenv("TUFF_TRACE") && run == 0) {
            cupti_profiler_stop_and_print();
        }

        double elapsed = t1 - t0;
        tok_per_sec[run] = (elapsed > 0.0) ? (double)n_generated / elapsed : 0.0;

        if (spec_mtp_mode && !spec_measure_mode && sstat.drafted > 0) {
            const char *src = (g_spec_draft == SPEC_DRAFT_NGRAM) ? "ngram" :
                              (g_spec_draft == SPEC_DRAFT_NGRAM_MTP) ? "ngram+mtp" :
                              (g_spec_draft == SPEC_DRAFT_EXTERNAL) ? "external" : "mtp";
            fprintf(stderr, "[Tuff] run %d/%d: %d warmup + %llu timed tokens in %.3f s -> %.2f tok/s "
                            "[%s speculative: alpha=%.1f%% (%llu/%llu), %.3f tokens/step over %llu steps]\n",
                    run + 1, n_runs, n_warmup, sstat.tokens_emitted, elapsed, tok_per_sec[run],
                    src,
                    100.0 * (double)sstat.accepted / (double)sstat.drafted,
                    sstat.accepted, sstat.drafted,
                    (double)sstat.tokens_emitted / (double)sstat.steps, sstat.steps);
        } else if (spec_measure_mode && n_drafts > 0) {
            const char *src = (g_spec_draft == SPEC_DRAFT_NGRAM) ? "ngram" :
                              (g_spec_draft == SPEC_DRAFT_NGRAM_MTP) ? "ngram+mtp" :
                              (g_spec_draft == SPEC_DRAFT_EXTERNAL) ? "external" : "mtp";
            fprintf(stderr, "[Tuff] run %d/%d: %d warmup + %d timed tokens in %.3f s -> %.2f tok/s [%s draft acceptance (measured, not used): %.1f%% (%d/%d)]\n",
                    run + 1, n_runs, n_warmup, n_predict, elapsed, tok_per_sec[run],
                    src,
                    100.0 * (double)n_accepted / (double)n_drafts, n_accepted, n_drafts);
        } else {
            fprintf(stderr, "[Tuff] run %d/%d: %d warmup + %d timed tokens in %.3f s -> %.2f tok/s\n",
                    run + 1, n_runs, n_warmup, n_predict, elapsed, tok_per_sec[run]);
        }

        if (lfm_spec) spec_print_stats(&lfm_sp, (unsigned long long)n_generated);
        vtable->engine_free(eng);
        tm_mark("engine_free");
    }
    if (lfm_spec) { free(lfm_sp.hist); free(lfm_sp.ink_policy); }
    if (drafter) drafter_free(drafter);

    double mean = 0.0;
    for (int r = 0; r < n_runs; ++r) mean += tok_per_sec[r];
    mean /= n_runs;

    double min_v = tok_per_sec[0], max_v = tok_per_sec[0];
    for (int r = 1; r < n_runs; ++r) {
        if (tok_per_sec[r] < min_v) min_v = tok_per_sec[r];
        if (tok_per_sec[r] > max_v) max_v = tok_per_sec[r];
    }
    double spread = (max_v - min_v) / 2.0;

    double pf_mean = 0.0;
    for (int r = 0; r < n_runs; ++r) pf_mean += prefill_tps[r];
    pf_mean /= n_runs;

    double pf_min = prefill_tps[0], pf_max = prefill_tps[0];
    for (int r = 1; r < n_runs; ++r) {
        if (prefill_tps[r] < pf_min) pf_min = prefill_tps[r];
        if (prefill_tps[r] > pf_max) pf_max = prefill_tps[r];
    }
    double pf_spread = (pf_max - pf_min) / 2.0;

    fprintf(stderr, "\n========================================================================\n");
    fprintf(stderr, " Pipeline Prefill Speed: %.2f +/- %.2f tok/s (mean of %d runs, %d prompt tokens)\n",
            pf_mean, pf_spread, n_runs, n_prompt);
    fprintf(stderr, " Pipeline Generation Speed: %.2f +/- %.2f tok/s (mean of %d runs, %d warmup + %d timed)\n",
            mean, spread, n_runs, n_warmup, n_predict);
    fprintf(stderr, " RSS: %.1f MiB\n", rss_mib());
    fprintf(stderr, " VRAM: %.1f MiB used\n", gpu_vram_used_mb());
    if (arch == TUFF_ARCH_QWEN35MOE) {
        unsigned long long hits = 0, misses = 0;
        gpu_expert_cache_stats(&hits, &misses);
        double hr = (hits + misses) > 0 ? 100.0 * (double)hits / (double)(hits + misses) : 0.0;
        fprintf(stderr, " Expert-cache hit rate: %.1f%% (%llu hits / %llu misses)\n", hr, hits, misses);
    }
    fprintf(stderr, "========================================================================\n");

    free(tok_per_sec);
    free(prefill_tps);
    tokenizer_free(tok);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// --jobs <file>: one process, one model load, many jobs.
// A job line is: [NAME=value ...] <ordinary tuff arguments> [--out <file>] [--err <file>] [--status <file>]
// The effective command line of a job is  <arguments given to this tuff invocation, minus --jobs> + <job arguments>,
// run with the environment of this process + the job's NAME=value assignments (everything a previous job assigned is
// restored first, so no variable leaks from one job to the next). stdout/stderr of the job go to --out/--err (appended
// with a last stderr line "JOB_EXIT=<code>"); --status additionally gets the exit code. Blank lines and lines starting
// with '#' are skipped. Jobs run strictly in order; the process exits 0 iff every job exited 0 (else with the first
// nonzero job exit code); the per-job codes are what scripts should consult.
// ---------------------------------------------------------------------------------------------------------------
typedef struct { char *name; char *old; } env_save_t;   // old == NULL => was unset

// Shell-like split: whitespace separated, '...' literal, "..." with \" and \\ escapes. Returns token count or -1.
static int split_line(const char *s, char ***out) {
    int cap = 16, n = 0;
    char **v = (char**)malloc((size_t)cap * sizeof(char*));
    size_t len = strlen(s);
    char *cur = (char*)malloc(len + 1);
    for (const char *p = s; *p;) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        size_t k = 0;
        while (*p && !isspace((unsigned char)*p)) {
            if (*p == '\'') {
                p++;
                while (*p && *p != '\'') cur[k++] = *p++;
                if (!*p) { free(cur); for (int i = 0; i < n; ++i) free(v[i]); free(v); return -1; }
                p++;
            } else if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\' && (p[1] == '"' || p[1] == '\\')) p++;
                    cur[k++] = *p++;
                }
                if (!*p) { free(cur); for (int i = 0; i < n; ++i) free(v[i]); free(v); return -1; }
                p++;
            } else {
                cur[k++] = *p++;
            }
        }
        cur[k] = 0;
        if (n == cap) { cap *= 2; v = (char**)realloc(v, (size_t)cap * sizeof(char*)); }
        v[n++] = strdup(cur);
    }
    free(cur);
    *out = v;
    return n;
}

static int is_env_assignment(const char *t) {
    if (!(isalpha((unsigned char)t[0]) || t[0] == '_')) return 0;
    const char *p = t;
    while (isalnum((unsigned char)*p) || *p == '_') p++;
    return *p == '=';
}

static void env_restore(env_save_t *sv, int *n) {
    for (int i = 0; i < *n; ++i) {
        if (sv[i].old) setenv(sv[i].name, sv[i].old, 1); else unsetenv(sv[i].name);
        free(sv[i].name); free(sv[i].old);
    }
    *n = 0;
}

static const char* tok_after(char **v, int n, const char *opt) {   // value following the LAST occurrence of opt, or NULL
    const char *r = NULL;
    for (int i = 0; i + 1 < n; ++i) if (strcmp(v[i], opt) == 0) r = v[i + 1];
    return r;
}

static int run_jobs(const char *jobs_path, int cli_argc, char **cli_argv) {
    FILE *jf = fopen(jobs_path, "r");
    if (!jf) { fprintf(stderr, "[Tuff] FATAL: cannot open jobs file %s\n", jobs_path); return 2; }
    g_in_jobs = 1;
    int saved_out = dup(STDOUT_FILENO), saved_err = dup(STDERR_FILENO);
    loaded_model_t lm; memset(&lm, 0, sizeof(lm));
    env_save_t *sv = (env_save_t*)calloc(256, sizeof(env_save_t));
    int nsv = 0, overall = 0, njob = 0, nfail = 0;
    char *line = NULL; size_t lcap = 0;
    while (getline(&line, &lcap, jf) >= 0) {
        char **tk = NULL;
        int nt = split_line(line, &tk);
        if (nt == 0 || (nt > 0 && tk[0][0] == '#')) { for (int i = 0; i < nt; ++i) free(tk[i]); free(tk); continue; }
        njob++;
        int rc = 0;
        const char *out_path = NULL, *err_path = NULL;
        char **av = NULL; int ac = 0;
        if (nt < 0) {
            fprintf(stderr, "[Tuff] jobs: line %d: unterminated quote\n", njob);
            rc = 2;
        } else {
            // environment: back to the runner's own, then this job's assignments
            env_restore(sv, &nsv);
            int ia = 0;
            while (ia < nt && is_env_assignment(tk[ia]) && nsv < 256) {
                char *eq = strchr(tk[ia], '=');
                size_t nl = (size_t)(eq - tk[ia]);
                char *name = strndup(tk[ia], nl);
                const char *old = getenv(name);
                sv[nsv].name = name; sv[nsv].old = old ? strdup(old) : NULL; nsv++;
                setenv(name, eq + 1, 1);
                ia++;
            }
            av = (char**)malloc((size_t)(1 + cli_argc + nt) * sizeof(char*));
            av[ac++] = (char*)"tuff";
            for (int i = 0; i < cli_argc; ++i) av[ac++] = cli_argv[i];
            for (int i = ia; i < nt; ++i) av[ac++] = tk[i];
            out_path = tok_after(av, ac, "--out");
            err_path = tok_after(av, ac, "--err");
            g_cur_status = tok_after(av, ac, "--status");
        }
        int fo = -1, fe = -1;
        fflush(stdout); fflush(stderr);
        if (out_path) { fo = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644); if (fo >= 0) dup2(fo, STDOUT_FILENO); }
        if (err_path) { fe = open(err_path, O_WRONLY | O_CREAT | O_TRUNC, 0644); if (fe >= 0) dup2(fe, STDERR_FILENO); }

        if (rc == 0) {
            job_cfg_t cfg;
            cfg_init(&cfg);
            int prc = 0;
            tuff_exact_reset();
            tuff_logit_capture_enable(0);   // a previous job that failed mid-capture must not leave the sink armed
            tm_reset();
            if (!parse_args(ac, av, &cfg, &prc)) rc = prc;
            else if ((prc = job_prepare(&cfg)) >= 0) rc = prc;
            else if (!arch_is_lfm(cfg.arch)) {
                fprintf(stderr, "[Tuff] ERROR: --jobs supports the LFM2.5 engines only (got %s)\n", tuff_arch_to_string(cfg.arch));
                rc = 2;
            } else {
                if (lm.model && !model_reusable(&lm, &cfg)) {
                    fprintf(stderr, "[Tuff] jobs: model key changed (%s, force-expert-cache=%d) -> reloading the model\n",
                            cfg.model_path, env_force_expert_cache());
                    unload_model(&lm);
                    tm_mark("model_unload");
                }
                if (!lm.model) {
                    prc = load_model(&cfg, 1, &lm);
                    if (prc >= 0) rc = prc;
                } else {
                    fprintf(stderr, "[Tuff] jobs: reusing the loaded model %s\n", lm.path);
                }
                if (rc == 0) {
                    rc = run_job(cfg.vtable, lm.model, &cfg);
                    fflush(stdout);
                }
            }
        }
        fflush(stdout);
        fprintf(stderr, "JOB_EXIT=%d\n", rc);
        if (g_cur_status) { FILE *f = fopen(g_cur_status, "w"); if (f) { fprintf(f, "%d\n", rc); fclose(f); } }
        fflush(stderr);
        if (fo >= 0) { dup2(saved_out, STDOUT_FILENO); close(fo); }
        if (fe >= 0) { dup2(saved_err, STDERR_FILENO); close(fe); }
        fprintf(stderr, "[Tuff] job %d: exit %d%s%s\n", njob, rc, err_path ? " err=" : "", err_path ? err_path : "");
        if (rc != 0) { nfail++; if (!overall) overall = rc; }
        g_cur_status = NULL;
        free(av);
        for (int i = 0; i < nt; ++i) free(tk[i]);
        free(tk);
    }
    free(line);
    fclose(jf);
    env_restore(sv, &nsv);
    free(sv);
    unload_model(&lm);
    close(saved_out); close(saved_err);
    fprintf(stderr, "[Tuff] jobs: %d job(s), %d failed\n", njob, nfail);
    return overall;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest-quant") == 0) {
            return qwen4_gpu_quant_selftest();
        }
    }
    g_glob_def.mtp = g_spec_mtp; g_glob_def.draft = g_spec_draft; g_glob_def.draft_len = g_spec_draft_len;
    g_glob_def.ngram_n = g_spec_ngram_n; g_glob_def.ngram_min = g_spec_ngram_min;
    tm_reset();
    if (g_tm_on) fprintf(stderr, "[Tuff timing] process start -> main(): %.3f s\n", proc_age_sec());

    job_cfg_t cfg;
    cfg_init(&cfg);
    int rc = 0;
    if (!parse_args(argc, argv, &cfg, &rc)) return rc;

    if (cfg.jobs_path) {
        // Arguments other than --jobs act as defaults for every job line.
        char **rest = (char**)malloc((size_t)argc * sizeof(char*));
        int nr = 0;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--jobs") == 0 && i + 1 < argc) { i++; continue; }
            rest[nr++] = argv[i];
        }
        int jrc = run_jobs(cfg.jobs_path, nr, rest);
        free(rest);
        return jrc;
    }

    if ((rc = job_prepare(&cfg)) >= 0) return rc;
    tm_mark("args + arch detect");

    loaded_model_t lm;
    if ((rc = load_model(&cfg, !cfg.inspect_mode, &lm)) >= 0) return rc;
    rc = run_job(cfg.vtable, lm.model, &cfg);
    unload_model(&lm);
    tm_mark("gpu_shutdown + model_free");
    if (g_tm_on) fprintf(stderr, "[Tuff timing] total main(): %.3f s (process age %.3f s)\n", tm_mono() - g_tm_start, proc_age_sec());
    return rc;
}

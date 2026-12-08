# Running

One binary, `build/tuff`, runs every supported model: the GGUF's `general.architecture` picks the engine at
load ([architecture](architecture.md)). `build/tuff-server` serves the same engines over an OpenAI-compatible
API.

## CLI

```bash
build/tuff --model model.gguf --prompt "Hello" -n 128                 # generate and time
build/tuff --model model.gguf --prompt-file prompt.txt -c 16384 -n 256
build/tuff --model model.gguf --chat --system "You are terse."         # terminal chat
build/tuff --model model.gguf --inspect                                # tensors, hparams, VRAM plan; exits
```

A run prints the generated text, prefill and decode tok/s over `--runs` (default 3) after `--warmup` tokens
(default 32), and, for MoE models, the expert-cache hit rate and the speculation acceptance.

| Option | Meaning |
|---|---|
| `-c, --ctx-size N` | maximum context (default 4096) |
| `--fill-vram` | grow the context until VRAM is used up |
| `-n N` | tokens to generate (default 128) |
| `--spec-draft ngram\|mtp\|ngram+mtp\|external` | speculation draft source (lossless: output is token-identical to plain decode) |
| `--spec-ngram N`, `--spec-ngram-min N` | n-gram order and its fallback (defaults 3 and 2) |
| `--spec-k K` | LFM engines: max draft tokens per verify step (1–7, default 4) |
| `--no-spec` | plain decode |
| `--kv-quant f32\|q8_0\|q4_0` | KV-cache type (default `q8_0`) |
| `--prefill-batch N` | LFM2.5: batched prompt prefill chunk (1–8, default 8; byte-identical to 1) |
| `--jobs FILE` | LFM2.5: load the model once and run one job per line |

Diagnostic modes used by the gates: `--dump-tokens` (token IDs to stdout), `--dump-logits PATH`,
`--teacher-force FILE` (feed reference tokens, report per-step top-1 agreement).

### Environment

Qwen MoE engines (Qwen3.6, Qwen4):

| Variable | Default | Meaning |
|---|---|---|
| `TUFF_EXPERT_SLOTS` | as many as free VRAM holds | expert-cache slot count |
| `TUFF_VRAM_MARGIN_MB` | 224 | VRAM left free when sizing the cache |
| `TUFF_MOE_WORKERS` | 7 | CPU threads computing cache misses |
| `TUFF_FILL_BUDGET` | 1 | background expert fills per layer per token (higher buys hit rate but loses speed to PCIe contention) |
| `TUFF_KV_QUANT` | `q8_0` | same as `--kv-quant` |

All engines:

| Variable | Default | Meaning |
|---|---|---|
| `TUFF_EXACT` | 0 | `1` forces the bit-exact reference kernels (bisection only) |
| `TUFF_PROFILE`, `TUFF_TRACE`, `TUFF_TIMING` | off | stage timers, CUPTI kernel trace, per-phase wall times ([performance](performance.md)) |

LFM2.5 and Inkling 2 have their own `LFM25_*` and `INKLING2_*` knobs, listed on their [model pages](models/).

## Server

```bash
build/tuff-server --model model.gguf --port 8080 -c 32768
scripts/serve.sh                      # same, model from tests/models.sh (MODEL_PATH, PORT, HOST, CTX_SIZE override)
```

Endpoints: `GET /health`, `/v1/models`, `/props`; `POST /v1/completions`, `/v1/chat/completions`
(`"stream": true` for SSE), `/tokenize`, `/detokenize`, `/apply-template`. The server is plain C11 on POSIX
sockets and binds to 127.0.0.1 unless `--host` says otherwise.

One request path serves every engine: the Qwen chat template, tool-call and reasoning parsing
(`--reasoning-format deepseek|none`), an exact-prefix prompt cache, SSE, and the llama.cpp sampling chain
(penalties, top-k/top-p/min-p, temperature, seed) with `logprobs`/`top_logprobs`. Grammar and JSON-schema
requests return 400; DRY/XTC/typical/mirostat fields are ignored and listed in an `X-Tuf-Ignored` header.

Dense Qwen3.5 has a multi-slot engine: `-np N` runs N slots with continuous batching, the context split evenly
between them, like llama-server. Every other engine runs one slot (`-np > 1` is a startup error).

```bash
build/tuff-server --model Qwen3.5-2B-Q8_0.gguf -np 4 -c 65536 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

LFM2.5 and Inkling 2 ship Jinja templates the renderer cannot execute, so their chat prompts are rendered
ChatML-shaped; `/v1/completions` passes the prompt verbatim.

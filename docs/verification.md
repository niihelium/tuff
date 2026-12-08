# Verification

tuff has one entry point per kind of check. Model paths live only in [`tests/models.sh`](../tests/models.sh)
(`MODELS_ROOT`, or one `MODEL_*` variable per model); a missing model file is reported as `SKIP`, listed
in the summary, and never counted as a pass.

| Gate | Command | Proves |
|---|---|---|
| Golden | `tests/golden.sh all` | the build reproduces the recorded outputs byte for byte |
| Oracle | `tests/oracle.sh all` | the outputs agree with llama.cpp (the external reference) |
| A/B | `scripts/bench.py --arm ... --arm ...` | a change is faster, slower or noise, with a 95 % interval |
| Unit | `build/*-test` | single kernels and engine pieces against fixtures |

Run the golden gate on every change; run the oracle when numerics change; run the A/B for every
claim about speed.

## Golden: `tests/golden.sh`

Byte-identity against goldens committed in `tests/golden/`. Two kinds, both by default:

- **`--kind tok`** — every architecture: greedy tokens (`--temp 0 --dump-tokens -c 1024 -n 64`) for a
  short and a code prompt, in each configuration the engine ships (speculation on and off, drafter on and
  off), `cmp`-identical to `tests/golden/tok/*.tok`.
- **`--kind tf`** — Qwen3.6 and LFM2.5: 128 teacher-forced steps, the greedy tokens plus the sha256 of every
  logit row (`tests/golden/{qwen35,lfm25_*}.json`, written by `tools/lfm25_golden.py`). Every
  configuration of an architecture must reproduce the same golden: expert-cache sizes, CPU-miss path,
  graph on/off.

```bash
tests/golden.sh all                  # every architecture
tests/golden.sh qwen36               # one: qwen36 qwen4 qwen35-0.8b qwen35-2b inkling2 lfm25-moe8 lfm25-moe
tests/golden.sh lfm25                # the LFM2.5 group
```

A golden changes only with `--update --reason "<why>"`; for LFM2.5 the oracle must pass first. Goldens are
tied to the GPU and the nvcc version (the environment block in each golden); on another machine the
environment check fails before any comparison.

The dense LFM2.5 engines (`lfm25-dense`, `lfm25-dense26`) keep their goldens and code but are not in `all`
or `lfm25`; they run by name.

## Oracle: `tests/oracle.sh`

Agreement with llama.cpp, per architecture:

| Architectures | Kind | Criterion |
|---|---|---|
| `qwen35-0.8b`, `qwen35-2b` | G2 | greedy continuation of six chat-templated prompts equals llama.cpp's for an exact 32-token prefix; a divergence only where llama.cpp's own top-2 margin is below 0.15 |
| `lfm25-moe8`, `lfm25-moe` | three-stage | exact prefix up to the first near-tie, teacher-forced top-1 agreement (near-ties adjudicated in FP64), logit error vs FP64 no worse than llama.cpp's own |
| `qwen36`, `qwen4`, `inkling2` | tokens | `--dump-tokens` equals llama-server's greedy token IDs (32 tokens) |

LFM2.5 thresholds are locked in [`tests/lfm25_gate_thresholds.txt`](../tests/lfm25_gate_thresholds.txt).
Overriding one from the environment makes the run exploratory (exit 3, "NOT A GATE RESULT"). Why the gate is
three-staged and not a long exact match: two correct Q8_1-activation runtimes carry different rounding
noise, and greedy decoding meets FP64 margins of 0.014 within 20 tokens, so a long exact match measures luck
([`tools/lfm25_gate.py`](../tools/lfm25_gate.py)).

The oracle needs a llama.cpp build (`LLAMA_BIN`); reference tokens are cached in `~/.cache/tuff-oracle`, so
only the first run per model loads llama.cpp. `tests/lfm25_negative_controls.sh` injects realistic bugs into
a scratch copy of the tree and requires every LFM2.5 gate to catch them.

## A/B: `scripts/bench.py`

Paired, order-randomized throughput comparison over the prompt corpus
([`tests/prompts_corpus.json`](../tests/prompts_corpus.json)). The unit of the interval is one prompt (the ratio of
the two arms' means on it); the verdict is `FASTER`, `SLOWER` or `NOISE`, and `INVALID` if any run failed.

```bash
scripts/bench.py --arm "old:BIN=/a/build/tuff" --arm "new:BIN=/b/build/tuff" --model qwen36 --passes 3
scripts/bench.py --flag TUFF_KV_QUANT=f32 --model qwen36           # env flag off/on
scripts/bench.py --arm base --arm "ng3:--spec-draft ngram --spec-ngram 3" --model lfm25-moe
```

It refuses to run when `scripts/check_power_state.sh` fails (`--force` runs anyway and marks the numbers as not
admissible). `GPU_LOCK=<file>` serializes GPU processes through `flock` when several jobs share the GPU.

## Unit and component tests

Built with the default target. Each compares against llama.cpp fixtures or a CPU reference:

| Binary | Checks |
|---|---|
| `qwen-cpu-expert-test` | CPU expert chain byte-identical to the GPU one, all 40 trunk layers |
| `qwen-batch-test` | batched / speculative verify engine, N = 1, 2, 4, 8 and rollback |
| `qwen-tokenizer-test` | tokenizer against the Qwen fixtures |
| `lfm25-router-test`, `lfm25-moe-ffn-test` | LFM2.5 router and expert FFN kernels vs llama.cpp fixtures |
| `lfm25-cpu-expert-test` | LFM2.5 CPU-miss expert path byte-identical to the all-GPU path, every miss mask |
| `inkling2-kvq-test` | WHT-rotated quantized KV for Inkling 2 |
| `tuff-vmm-test` | the CUDA VMM range allocator |

`tests/verify_lfm25_all.sh` runs every LFM2.5 gate in one go (golden, oracle, prefill, router, FFN, CPU expert;
`--spec` adds the speculative-decoding losslessness check). The dense Qwen3.5 server has its own gates (G1–G12)
under [`tests/qwen35/`](../tests/qwen35/), described in the [Qwen3.5 report](models/qwen35-megakernel-report.md).

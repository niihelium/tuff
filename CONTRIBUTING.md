# Contributing to tuff

tuff is built for one class of machine: an **NVIDIA Ampere GPU (sm_86) with 8 GB of VRAM**, a
many-core AVX2 CPU and enough system RAM to hold the experts of a mixture-of-experts model. Every
rule below exists because breaking it once produced a wrong number or a wrong token.

## Scope

- One target architecture: Ampere `sm_86`. No code paths, flags or `#if`s for other GPUs.
- The supported models are the ones in the [README](README.md#models). A new model comes with its
  goldens, an oracle gate and a page under [`docs/models/`](docs/models/).
- Model families are dispatched once, at load, through the engine vtable
  ([architecture](docs/architecture.md)). No `if (arch == ...)` inside a decode step or a kernel.
- Read shapes and hyperparameters from the GGUF. No hardcoded layer counts or widths.

## Correctness first

1. **Correctness gates performance.** No optimization lands before the gates pass again.
2. **Every CUDA call goes through `CUDA_CHECK` / `CUDA_CHECK_LAST()`.** A silent sticky error is
   how a bogus speed number once got recorded.
3. **Never report a number the code did not measure.** No fallback constants, no synthetic figures;
   a missing metric is a hard error.
4. **The gate and the benchmark run the same build in the same configuration.** A gate that does
   not exercise the benchmarked path is not a gate.
5. **Quote the verdict, not the favourable line.** If a gate's criterion is wrong, change the
   criterion in its own commit, with the reason, before looking at the result it would flip.

The gates, what each one proves and how to run them: [verification](docs/verification.md).

## Measuring speed

- One variable per experiment.
- `scripts/check_power_state.sh` must pass (AC power, `performance` profile, uncapped GPU power).
  On battery the same binary measures a third of its AC speed and the profile shape inverts.
- Compare **paired and order-balanced** with `scripts/bench.py`, never against a recorded number:
  a laptop drifts ~0.6–0.8 %/min while it heats, so whichever tree runs second loses.
- Treat any single-change claim above ~5 % as provisional until it survives a second
  order-balanced run; treat any |change| below 2 % as noise until it survives four.

Methodology and tools: [performance](docs/performance.md).

## Every change

- `tests/golden.sh all` passes (byte-identical goldens). A golden changes only with
  `--update --reason "..."`, and for LFM2.5 only after `tests/oracle.sh` passes.
- A speed change carries its `scripts/bench.py` verdict in the commit message.
- A landed experiment gets an entry in the [experiment log](docs/experiment-log.md), failures
  included.
- Docs that describe the changed behaviour are updated in the same commit.

## Commits

- Imperative subject line, body says *why* and quotes the gate/benchmark verdict.
- New commits only: no amends, no force-pushes on shared branches.

#!/usr/bin/env python3
"""bench.py - the one A/B / multi-config throughput tool for tuff (stdlib only).

Replaces ab_interleaved.sh, marginal_ab.sh, run_corpus_benchmark.py, bench_ngram_suite.sh, lfm25_bench_{cfg,moe,spec}.sh, sweep_p1.sh
(generalised from the ALASIN ab_alasin.py). Every arm is a full configuration; arm 1 is the baseline, every other arm is compared to it.

  arm spec = [name:]TOKENS, tokens separated by spaces:
      BIN=/path/tuff        binary for this arm (default: --bin / $TUFF_BIN / ./build/tuff)
      MODEL=<path|name>     model for this arm (default: --model; names are tests/models.sh keys: qwen36 qwen4 inkling2 lfm25-moe8 ...)
      KEY=VAL | KEY         environment variable (bare KEY means KEY=1)
      --flag [value ...]    anything else is passed to tuff (e.g. --spec-draft ngram --spec-ngram 3, --no-spec)
      base                  no change (baseline)

  Examples
    A/B of two binaries (same model, corpus, interleaved, randomized):
        scripts/bench.py --arm "old:BIN=/tmp/a/tuff" --arm "new:BIN=/tmp/b/tuff" --model qwen36 --passes 3
    env flag on/off (old marginal_ab.sh):          scripts/bench.py --flag TUFF_ROUTER_Q8 --prompt Hello --passes 4
    spec configs (old bench_ngram_suite.sh):       scripts/bench.py --arm base --arm "ng3:--spec-draft ngram --spec-ngram 3 --spec-ngram-min 3" --model lfm25-moe
    tuning grid (old sweep_p1.sh):                 for b in 0 1 2; do args+=(--arm "b$b:TUFF_FILL_BUDGET=$b"); done; scripts/bench.py "${args[@]}" --prompt Hello
  Output: per-domain table, geomean tok/s per arm, prefill table (if tuff printed it), speculation acceptance / expert-cache hit rate when
  printed, then per candidate arm: geomean ratio vs baseline with a 95% t-interval in log space and a verdict FASTER / SLOWER / NOISE
  (INVALID if any run failed, INSUFFICIENT with < 2 pairs). The unit of the interval is one domain (ratio of the domain means); with a
  single domain (--prompt) it is one pass. JSON report -> runs/bench_<label>_<ts>.json (--out-json).
  Refuses to run when scripts/check_power_state.sh fails unless --force (numbers from a throttled machine are not admissible).
  GPU_LOCK=<file> wraps every tuff process in flock. Not ported: the old `tuff --jobs` load-once runner (only saves model load time).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045]
ALIAS = {"inkling2": "MODEL_INK2"}


def models_sh(var: str) -> str:
    """Value of a tests/models.sh variable (the single source of model paths)."""
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/tests/models.sh"; printf %s "${{{var}:-}}"'], capture_output=True, text=True)
    return r.stdout.strip()


def resolve_model(m: str) -> str:
    if "/" in m or m.endswith(".gguf"):
        return m
    var = ALIAS.get(m) or "MODEL_" + m.upper().replace("-", "_").replace(".", "")
    p = models_sh(var)
    if not p:
        sys.exit(f"bench: unknown model name '{m}' (no {var} in tests/models.sh)")
    return p


def parse_arm(spec: str, default_name: str, a) -> dict:
    name = default_name
    m = re.match(r"^([^\s=:]+):(.*)$", spec)
    if m:
        name, spec = m.group(1), m.group(2)
    arm = {"name": name, "env": {}, "cli": [], "bin": a.bin, "model": a.model, "spec": spec}
    toks = shlex.split(spec)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("-"):
            arm["cli"].append(t)
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
            k, v = t.split("=", 1)
            if k == "BIN":
                arm["bin"] = v
            elif k == "MODEL":
                arm["model"] = v
            else:
                arm["env"][k] = v
        elif t.lower() in ("base", "none", "baseline", "default"):
            pass
        elif arm["cli"]:
            arm["cli"].append(t)          # value of the preceding --flag
        else:
            arm["env"][t] = "1"
        i += 1
    arm["model"] = resolve_model(arm["model"])
    return arm


def gpu_state() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.splitlines()[0].replace(" ", "")
    except Exception:
        return ""


def fnum(pat, out, group=1, last=False):
    ms = re.findall(pat, out)
    if not ms:
        return None
    v = ms[-1] if last else ms[0]
    v = v if isinstance(v, str) else v[group - 1]
    return float(v)


def run_single(arm: dict, prompt: str, a) -> dict:
    cmd = [arm["bin"], "--model", arm["model"], "--prompt", prompt, "-c", str(a.ctx), "-n", str(a.n),
           "--warmup", str(a.warmup), "--runs", str(a.runs), "--temp", "0"] + arm["cli"]
    if os.environ.get("GPU_LOCK"):
        cmd = ["flock", os.environ["GPU_LOCK"]] + cmd
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy")}
    env.update(arm["env"])
    st = gpu_state()
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    out = r.stdout + "\n" + r.stderr
    res = {"gpu_before": st, "elapsed_sec": round(time.time() - t0, 3), "speed": fnum(r"Pipeline Generation Speed:\s*([\d.]+)", out),
           "prefill": fnum(r"Pipeline Prefill Speed:\s*([\d.]+)", out), "rss_mib": fnum(r"RSS:\s*([\d.]+)\s*MiB", out),
           "slots": fnum(r"LFRU expert cache:\s*([0-9]+)\s*slots", out)}
    hit = fnum(r"LFRU stats:\s*[0-9]+\s*hits\s*/\s*[0-9]+\s*misses\s*\(([\d.]+)%", out, last=True)
    if hit is None:
        hit = fnum(r"Expert-cache hit rate:\s*([\d.]+)%", out)
    if hit is None:  # lfm25 cache stats: one line per run, report the mean
        hs = [float(x) for x in re.findall(r"hit rate ([\d.]+)%", out)]
        hit = sum(hs) / len(hs) if hs else None
    res["hit_pct"] = hit
    res["accept_pct"] = fnum(r"spec stats:.*?acceptance=([\d.]+)%", out, last=True)
    res["tok_per_step"] = fnum(r"spec stats:.*?tokens/step=([\d.]+)", out, last=True)
    if r.returncode != 0 or res["speed"] is None:
        res["error"] = f"exit {r.returncode}" if r.returncode else "no 'Pipeline Generation Speed' line"
        res["tail"] = out.strip().splitlines()[-5:]
    return res


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def geomean(xs):
    return math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs)) if xs else None


def ci(ratios: list[float]) -> dict | None:
    n = len(ratios)
    if n < 2:
        return None
    logs = [math.log(max(1e-9, r)) for r in ratios]
    m = sum(logs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in logs) / (n - 1))
    t = T95[n - 2] if n - 1 <= len(T95) else 1.96
    h = t * sd / math.sqrt(n)
    lo, hi = math.exp(m - h), math.exp(m + h)
    return {"n": n, "geomean": math.exp(m), "ci_lo": lo, "ci_hi": hi, "t": t,
            "verdict": "FASTER" if lo > 1 else "SLOWER" if hi < 1 else "NOISE"}


def pct(x):
    return f"{(x - 1) * 100:+.2f}%"


def main() -> int:
    p = argparse.ArgumentParser(description="tuff A/B / multi-config throughput benchmark", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--arm", action="append", default=[], metavar="[NAME:]SPEC", help="one configuration per --arm; the first is the baseline")
    p.add_argument("--ab", nargs=2, metavar=("A", "B"), help="shorthand for --arm A --arm B")
    p.add_argument("--flag", help="shorthand: baseline = unchanged, candidate = KEY[=VAL] (VAL default 1)")
    p.add_argument("--bin", default=os.environ.get("TUFF_BIN", str(ROOT / "build" / "tuff")))
    p.add_argument("--model", default=os.environ.get("MODEL", "qwen36"), help="path or tests/models.sh name (default qwen36)")
    p.add_argument("--corpus", default=str(ROOT / "tests" / "prompts_corpus.json"))
    p.add_argument("--domains", type=int, default=0, help="use only the first N corpus entries")
    p.add_argument("--prompt", help="single prompt instead of the corpus (one domain)")
    p.add_argument("--prompt-repeat", type=int, default=1)
    p.add_argument("--mode", choices=["randomized", "interleaved", "sequential"], default="randomized")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("-n", type=int, default=64)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("-c", "--ctx", type=int, default=2048)
    p.add_argument("--cooldown", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label", default="ab")
    p.add_argument("--out-json", default="")
    p.add_argument("--force", action="store_true", help="run on a throttled machine (numbers are NOT admissible)")
    a = p.parse_args()

    specs = list(a.arm)
    if a.ab:
        specs += a.ab
    if a.flag:
        k, _, v = a.flag.partition("=")
        specs += ["base", f"{k}={v or '1'}"]
    if not specs:
        specs = ["base"]
    arms = [parse_arm(s, f"arm{i + 1}", a) for i, s in enumerate(specs)]
    for ar in arms:
        if not os.access(ar["bin"], os.X_OK):
            sys.exit(f"bench: binary not found: {ar['bin']}")
        if not Path(ar["model"]).is_file():
            print(f"SKIP bench: model {ar['model']} not found")
            return 0

    if a.prompt:
        prompts = [{"id": "prompt", "domain": "custom", "title": a.prompt[:40], "prompt": a.prompt}]
    else:
        prompts = json.loads(Path(a.corpus).read_text(encoding="utf-8"))
        if a.domains:
            prompts = prompts[:a.domains]
    gp = lambda it: "\n\n".join([it["prompt"]] * a.prompt_repeat)

    pw = subprocess.run([str(ROOT / "scripts" / "check_power_state.sh")], capture_output=True, text=True)
    if pw.returncode != 0:
        print(pw.stdout)
        if not a.force:
            print("ABORT: machine is throttled; numbers would not be admissible. --force to override.", file=sys.stderr)
            return 3
        print("--force: continuing, these numbers MUST NOT be recorded as results.")

    rng = random.Random(a.seed)
    print(f"bench '{a.label}': {len(arms)} arms, {len(prompts)} domains, mode {a.mode}, {a.passes} passes; -n {a.n} --warmup {a.warmup} --runs {a.runs} -c {a.ctx}")
    for i, ar in enumerate(arms):
        print(f"  [{i + 1}] {ar['name']:<16} bin={ar['bin']} model={Path(ar['model']).name} env={ar['env']} cli={ar['cli']}")

    runs = {it["id"]: [[] for _ in arms] for it in prompts}   # runs[domain][arm] -> [result per pass, in pass order]
    sched = []                                                # (pass, domain index, arm index)
    for ps in range(a.passes):
        if a.mode == "sequential":
            continue
        cells = [(di, ai) for di in range(len(prompts)) for ai in range(len(arms))]
        if a.mode == "randomized":
            rng.shuffle(cells)
        else:   # interleaved: per domain, arm order rotates with pass+domain so drift cancels
            cells = [(di, ai) for di in range(len(prompts)) for ai in
                     ([(k + di + ps) % len(arms) for k in range(len(arms))])]
        sched += [(ps, di, ai) for di, ai in cells]
    if a.mode == "sequential":
        sched = [(ps, di, ai) for ai in range(len(arms)) for ps in range(a.passes) for di in range(len(prompts))]
    for k, (ps, di, ai) in enumerate(sched, 1):
        it, ar = prompts[di], arms[ai]
        res = run_single(ar, gp(it), a)
        res["pass"] = ps
        runs[it["id"]][ai].append(res)
        if "error" in res:
            print(f"[{k}/{len(sched)}] p{ps + 1} [{ar['name']}] '{it['domain']}' ERROR {res['error']}: {' | '.join(res['tail'])}")
        else:
            ex = "".join(f" | {lab} {res[key]:.1f}{u}" for key, lab, u in (("prefill", "PF", ""), ("hit_pct", "hit", "%"), ("accept_pct", "acc", "%")) if res[key] is not None)
            print(f"[{k}/{len(sched)}] p{ps + 1} [{ar['name']}] '{it['domain']}' {res['speed']:.2f} tok/s{ex}")
        if a.cooldown > 0:
            time.sleep(a.cooldown)

    # ---- report
    failed = sum(1 for d in runs.values() for al in d for r in al if "error" in r)
    ok = lambda lst, key: [r[key] for r in lst if "error" not in r and r.get(key) is not None]
    dom_mean = {key: [[mean(ok(runs[it["id"]][ai], key)) for it in prompts] for ai in range(len(arms))] for key in ("speed", "prefill")}
    print("\n| Domain | " + " | ".join(ar["name"] for ar in arms) + (" | ratio last/first |" if len(arms) == 2 else " |"))
    for di, it in enumerate(prompts):
        cells = [dom_mean["speed"][ai][di] for ai in range(len(arms))]
        row = " | ".join("-" if c is None else f"{c:.2f}" for c in cells)
        if len(arms) == 2 and all(cells) and cells[0] > 0:
            row += f" | {pct(cells[1] / cells[0])}"
        print(f"| {it['domain']} | {row} |")
    gm = {}
    for key in ("speed", "prefill"):
        gm[key] = [geomean([x for x in dom_mean[key][ai] if x]) for ai in range(len(arms))]
    print("geomean decode tok/s: " + ", ".join(f"{ar['name']}={g:.2f}" if g else f"{ar['name']}=n/a" for ar, g in zip(arms, gm["speed"])))
    if any(gm["prefill"]):
        print("geomean prefill tok/s: " + ", ".join(f"{ar['name']}={g:.2f}" if g else f"{ar['name']}=n/a" for ar, g in zip(arms, gm["prefill"])))
    extras = {}
    for ai, ar in enumerate(arms):
        allr = [r for it in prompts for r in runs[it["id"]][ai]]
        extras[ar["name"]] = {k: mean(ok(allr, k)) for k in ("hit_pct", "accept_pct", "tok_per_step", "slots")}
        e = {k: round(v, 2) for k, v in extras[ar["name"]].items() if v is not None}
        if e:
            print(f"  {ar['name']}: {e}")

    def pairs(key, ai):
        """paired ratios arm ai / arm 0: per domain (several domains) or per pass (one domain)."""
        if len(prompts) > 1:
            return [b / a0 for a0, b in zip(dom_mean[key][0], dom_mean[key][ai]) if a0 and b]
        rs = {}
        for ai2 in (0, ai):
            for r in runs[prompts[0]["id"]][ai2]:
                if "error" not in r and r.get(key) is not None:
                    rs.setdefault(r["pass"], {})[ai2] = r[key]
        return [v[ai] / v[0] for v in rs.values() if 0 in v and ai in v]

    comps = []
    for ai in range(1, len(arms)):
        for key, label in (("speed", "decode"), ("prefill", "prefill")):
            rs = pairs(key, ai)
            if key == "prefill" and not rs:
                continue
            st = ci(rs)
            if st is None:
                verdict = "INSUFFICIENT"
                line = f"{len(rs)} pair(s), need >= 2 (more --passes or domains)"
            else:
                verdict = st["verdict"]
                line = f"geomean {st['geomean']:.4f} ({pct(st['geomean'])}), 95% CI [{pct(st['ci_lo'])}, {pct(st['ci_hi'])}], n={st['n']}"
            if failed:
                verdict = "INVALID"
            print(f"{label.upper()} {arms[ai]['name']} vs {arms[0]['name']}: {line}  VERDICT: {verdict}" + (f" ({failed} run(s) failed)" if failed else ""))
            comps.append({"candidate": arms[ai]["name"], "baseline": arms[0]["name"], "metric": label, "verdict": verdict, "stats": st})

    report = {"timestamp": datetime.now(timezone.utc).isoformat(), "label": a.label, "args": vars(a), "failed_runs": failed,
              "arms": [{k: ar[k] for k in ("name", "bin", "model", "env", "cli")} for ar in arms],
              "geomean_decode": gm["speed"], "geomean_prefill": gm["prefill"], "extras": extras, "comparisons": comps,
              "domains": [{"id": it["id"], "domain": it["domain"], "arms": {ar["name"]: runs[it["id"]][ai] for ai, ar in enumerate(arms)}} for it in prompts]}
    out = Path(a.out_json) if a.out_json else ROOT / "runs" / f"bench_{a.label}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"JSON report -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

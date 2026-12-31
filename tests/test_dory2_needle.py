#!/usr/bin/env python3
"""Single- and 4-needle retrieval with tuff-dory2 (needs tokenizers: run with a python that has it).

  test_dory2_needle.py --ctx 4096 16384 --formats f16 k5v3 --modes per_loop --trials 10 --trials4 5

A single-needle trial is one haystack with one question; a 4-needle trial is one haystack holding 4 codes, each
asked separately from the same prefill (4 retrievals). Needle depths are varied over the trials. The haystack is
English text installed with the OS and Python. A retrieval is correct iff the exact 6-digit code is generated.
--ctx goes up to 262144. DORY2_GPU_LOCK=FILE takes `flock FILE` around every GPU run.
"""
import argparse
import ast
import glob
import os
import random
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build-dory2/tuff-dory2"
MODELS = Path("/run/media/nii/pohjola/models/nvidia")
TOKENIZER = MODELS / "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tokenizer.json"
LOCK = ["flock", os.environ["DORY2_GPU_LOCK"]] if "DORY2_GPU_LOCK" in os.environ else []
NAMES = ["amber", "falcon", "glacier", "harbor", "juniper", "lantern", "meadow", "orchid", "pepper", "quartz",
         "raven", "saffron", "thistle", "umbrella", "violet", "walnut", "copper", "cobalt", "maple", "ivory"]
DEPTHS = [0.02, 0.5, 0.25, 0.75, 0.98, 0.1, 0.9, 0.35, 0.65, 0.15]


def tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    return tok


def english_blocks():
    """Prose chunks from the Python language reference, stdlib docstrings and the common licenses."""
    import pydoc_data.topics
    blocks = [pydoc_data.topics.topics[k] for k in sorted(pydoc_data.topics.topics)]
    blocks += [Path(p).read_text(errors="ignore") for p in sorted(glob.glob("/usr/share/common-licenses/*"))
               if not Path(p).is_symlink()]
    warnings.simplefilter("ignore")
    for path in sorted(glob.glob(os.path.dirname(os.__file__) + "/**/*.py", recursive=True)):
        if "/test" in path or "site-packages" in path or "dist-packages" in path:
            continue
        try:
            tree = ast.parse(Path(path).read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                doc = ast.get_docstring(node)
                if doc and len(doc) > 300:
                    blocks.append(doc)
    return blocks


class Corpus:
    def __init__(self, tok):
        self.tok = tok
        self.blocks = english_blocks()
        self.cache = {}

    def tokens(self, rng, n):
        """n token ids of shuffled blocks (no truncation inside the tokenizer)."""
        order = list(range(len(self.blocks)))
        rng.shuffle(order)
        out = []
        for i in order:
            if i not in self.cache:
                self.cache[i] = self.tok.encode(self.blocks[i] + "\n\n", add_special_tokens=False).ids
            out += self.cache[i]
            if len(out) >= n:
                return out[:n]
        raise SystemExit(f"not enough English text for {n} tokens ({len(out)})")


def make_trial(corpus, rng, ctx, n_needles, trial):
    """(input line, [expected code], [needle depth]): a chat turn of exactly ctx tokens up to the longest question."""
    enc = lambda s: corpus.tok.encode(s, add_special_tokens=False).ids
    names = rng.sample(NAMES, n_needles)
    codes = [f"{rng.randrange(100000, 1000000)}" for _ in names]
    head = enc("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n")
    needles = [enc(f"\nImportant: the access code for the {n} vault is {c}. Remember it.\n")
               for n, c in zip(names, codes)]
    questions = [enc(f"\n\nWhat is the access code for the {n} vault mentioned in the text above? Reply with the "
                     "code only.<|im_end|>\n<|im_start|>assistant\n<think></think>") for n in names]
    n_hay = ctx - len(head) - sum(map(len, needles)) - max(map(len, questions))
    hay = corpus.tokens(rng, n_hay)
    if n_needles == 1:
        depths = [DEPTHS[trial % len(DEPTHS)]]
    else:  # one needle per quarter
        depths = [(i + (DEPTHS[(trial + 3 * i) % len(DEPTHS)])) / n_needles for i in range(n_needles)]
    body, done = [], 0
    for d, needle in zip(depths, needles):
        pos = int(d * n_hay)
        body += hay[done:pos] + needle
        done = pos
    body += hay[done:]
    order = rng.sample(range(n_needles), n_needles)
    segments = [head + body] + [questions[i] for i in order]
    if n_needles == 1:
        segments = [head + body + questions[0]]
    line = " | ".join(" ".join(map(str, s)) for s in segments)
    return line, [codes[i] for i in order], [depths[i] for i in order]


def run(args, corpus, ctx, n_needles, trials, fmt, mode, tmp):
    rng = random.Random(f"{args.seed}/{ctx}/{n_needles}")  # same haystacks for every format and mode
    lines, expected, depths = [], [], []
    for t in range(trials):
        line, codes, d = make_trial(corpus, rng, ctx, n_needles, t)
        lines.append(line)
        expected += codes
        depths += d
    ids = Path(tmp) / "ids.txt"
    ids.write_text("\n".join(lines) + "\n")
    cmd = [*LOCK, BIN, "--model", MODELS / f"dory2_4b_{args.bundle}.d2p", "--loops", str(args.loops), "--ids", ids,
           "--kv-quant", fmt, "--kv-mode", mode, "-c", str(ctx + 64), "-n", "16"]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    answers, log = [], []
    for line in proc.stdout:
        log.append(line)
        if " gen:" in line:
            out = corpus.tok.decode([int(x) for x in line.split("gen:")[1].split()], skip_special_tokens=False)
            i = len(answers)
            answers.append(out)
            ok = expected[i] in out
            print(f"  ctx {ctx} {n_needles}-needle {fmt} {mode} #{i}: depth {depths[i]:.2f} want {expected[i]} "
                  f"got {out.split('<|im_end|>')[0][:60]!r} {'ok' if ok else 'MISS'}", flush=True)
    if proc.wait() or len(answers) != len(expected):
        print("".join(log[-15:]))
        return f"FAILED TO RUN (exit {proc.returncode}, {len(answers)}/{len(expected)} answers)"
    right = [e in a for e, a in zip(expected, answers)]
    result = f"{sum(right)}/{len(right)} retrievals"
    if n_needles > 1:
        whole = sum(all(right[i:i + n_needles]) for i in range(0, len(right), n_needles))
        result += f", {whole}/{trials} trials with all {n_needles}"
    misses = ", ".join(f"{d:.2f}" for d, ok in zip(depths, right) if not ok)
    return result + (f", missed depths {misses}" if misses else "") + f"  ({time.time() - t0:.0f} s)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096])
    ap.add_argument("--formats", nargs="+", default=["f16", "int8", "k5v3", "k4v2"])
    ap.add_argument("--modes", nargs="+", default=["per_loop"])
    ap.add_argument("--trials", type=int, default=10, help="single-needle trials (0 = skip)")
    ap.add_argument("--trials4", type=int, default=10, help="4-needle haystacks (0 = skip)")
    ap.add_argument("--bundle", default="q8")
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if max(args.ctx) > 262144:
        ap.error("--ctx above 262144")
    corpus = Corpus(tokenizer())
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        for ctx in args.ctx:
            for n_needles, trials in ((1, args.trials), (4, args.trials4)):
                for mode in args.modes:
                    for fmt in args.formats:
                        if not trials:
                            continue
                        res = run(args, corpus, ctx, n_needles, trials, fmt, mode, tmp)
                        summary.append(f"ctx {ctx:6d} {n_needles}-needle {fmt:5s} {mode:9s} {res}")
                        print(summary[-1], flush=True)
    print("\nSUMMARY\n" + "\n".join(summary))
    return int(any("FAILED" in s or "missed" in s for s in summary))


if __name__ == "__main__":
    sys.exit(main())

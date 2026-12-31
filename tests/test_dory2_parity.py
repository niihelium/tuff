#!/usr/bin/env python3
"""Parity of tuff-dory2 against runs/dory2_golden/ (needs numpy).

  test_dory2_parity.py            gates for q8 and q4mix (uncalibrated q4: baseline), K=1,2,4, vs bf16 and int8
  test_dory2_parity.py chunks     one chunk vs uneven chunks vs one token at a time
  test_dory2_parity.py ppl        next-token perplexity on 4 x 2048 tokens of English prose at K=4 (needs tokenizers)
  test_dory2_parity.py speed      prefill / decode tok/s and VRAM at 0, 32K, 64K cached tokens (needs tokenizers)
--kv / --modes select KV formats and cache modes (default: all); --bundles the weight bundles. The pass/fail
gates are defined for f16 KV (P1); compressed formats are reported against the same thresholds.
Bundles that do not exist are skipped. DORY2_GPU_LOCK=FILE takes `flock FILE` around every GPU run.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "runs/dory2_golden"
BIN = ROOT / "build-dory2/tuff-dory2"
MODELS = Path("/run/media/nii/pohjola/models/nvidia")
H, VOCAB = 3072, 131072
GATE_TAGS = ("h_in", "s0", "out_42")
ACC_GATE = {"q8": 0.940, "q4mix": 0.935}  # q4 (uncalibrated) has no gate
BUNDLES = [b for b in ("q8", "q4mix", "q4") if (MODELS / f"dory2_4b_{b}.d2p").exists()]
LOCK = ["flock", os.environ["DORY2_GPU_LOCK"]] if "DORY2_GPU_LOCK" in os.environ else []


KVS = ["f16", "int8", "k8v4", "k5v3", "k4v2"]
MODES = ["per_loop", "last_loop"]


def run(bundle, k, seqs, tmp, *args, kv="f16", mode="per_loop"):
    ids = Path(tmp) / "ids.txt"
    ids.write_text("".join(" ".join(map(str, s)) + "\n" for s in seqs))
    r = subprocess.run([*LOCK, BIN, "--model", MODELS / f"dory2_4b_{bundle}.d2p", "--loops", str(k), "--ids", ids, "--kv-quant", kv,
                        "--kv-mode", mode, *args],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{bundle} K={k}: exit {r.returncode}\n{r.stdout}{r.stderr}")
    return r.stdout


def dump(bundle, k, seqs, tmp, chunk="512", kv="f16", mode="per_loop"):
    out = Path(tempfile.mkdtemp(dir=tmp))
    run(bundle, k, seqs, tmp, "--dump", out, "--chunk", chunk, kv=kv, mode=mode)
    res = []
    for i in range(len(seqs)):
        f = lambda ext, t: np.fromfile(out / f"{i}.{ext}", dtype=t)
        res.append({"top1": f("top1", np.int32), "logits": f("logits", np.float32),
                    "final": f("final", np.float32).reshape(-1, H),
                    "hidden": f("hidden", np.float32).reshape(-1, 2, H)})
    return res


def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def parity(args):
    index = json.loads((GOLD / "index.json").read_text())
    probes = [p["ids"] for p in index["probes"]]
    pad = lambda rel: [[int(t) for t in row if t >= 0] for row in np.load(GOLD / rel)]
    prompts, expected = pad("int8/acc_prompt_ids.npy"), pad("int8/acc_expected_ids.npy")
    assert len(probes) == 20 and len(prompts) == 183
    load = lambda mode, k, i, what: np.load(GOLD / f"{mode}/k{k}_p{i:02d}_{what}.npy")

    def compare(res, mode, k, tags):
        """res[i] = dict(top1, hidden, logits) against golden `mode`."""
        cs = np.array([[[cos(r["hidden"][t, p], g[t, p]) for p in (0, 1)] for t in range(len(tags))]
                       for i, r in enumerate(res) for g in [load(mode, k, i, "hidden")]])
        pairs = [(r["top1"], load(mode, k, i, "top1")) for i, r in enumerate(res)]
        return {
            "cos": {t: float(cs[:, tags.index(t)].min()) for t in GATE_TAGS},
            "top1": sum(int((a == b).sum()) for a, b in pairs) / sum(len(b) for _, b in pairs),
            "last": float(np.mean([a[-1] == b[-1] for a, b in pairs])),
            "logit_cos": min(cos(r["logits"], load(mode, k, i, "logits")) for i, r in enumerate(res)),
            "per_tag": cs.min(axis=(0, 2)),
        }

    def row(label, c, acc):
        cells = " ".join(f"{c['cos'][t]:.5f}" for t in GATE_TAGS)
        print(f"{label:22s} {cells} {100 * c['top1']:6.2f}% {100 * c['last']:6.1f}% {c['logit_cos']:.5f} {acc}")

    failed, below = [], []
    print("run                    cos h_in  cos s0  cos out_42 top1-all top1-last logit-cos accuracy  (cos = min over probes)")
    with tempfile.TemporaryDirectory() as tmp:
        for k in args.ks:
            tags = index["hidden_tags"][str(k)]
            int8 = [{w: load("int8", k, i, w) for w in ("top1", "hidden", "logits")} for i in range(20)]
            row(f"int8 vs bf16  K={k}", compare(int8, "bf16", k, tags), f"{index['accuracy'][str(k)]:.4f}")
            for bundle, mode, kv in ((b, m, f) for b in args.bundles for m in args.modes for f in args.kv):
                name = f"{bundle} K={k} {kv} {mode}"
                res = dump(bundle, k, probes, tmp, kv=kv, mode=mode)
                assert all(len(r["hidden"]) == len(tags) for r in res)
                out = run(bundle, k, prompts, tmp, "-n", "1", kv=kv, mode=mode)
                pred = [int(line.split()[-1]) for line in out.splitlines() if " gen:" in line]
                assert len(pred) == 183
                right = sum(p in e for p, e in zip(pred, expected))
                acc = right / 183
                gold = np.load(GOLD / f"int8/acc_k{k}_pred.npy")
                agree = int((np.array(pred) == gold).sum())
                diff = [index["countries"][i] for i in range(183) if pred[i] != gold[i]]
                print(f"{name}: countries correct {right}/183, same prediction as int8 reference {agree}/183; "
                      f"differs: {', '.join(diff) or 'none'}")
                c = compare(res, "bf16", k, tags)
                row(f"{name} vs bf16", c, f"{acc:.4f}")
                row(f"{name} vs int8", compare(res, "int8", k, tags), "")
                if bundle in ACC_GATE:
                    bad = [f"cos {t}={v:.5f}" for t, v in c["cos"].items() if v < 0.995]
                    bad += [f"top1={c['top1']:.4f}"] if c["top1"] < 0.95 else []
                    bad += [f"accuracy={acc:.4f}"] if acc < ACC_GATE[bundle] else []
                    if bad:
                        first = next((f"{t} ({v:.5f})" for t, v in zip(tags, c["per_tag"]) if v < 0.995), None)
                        msg = f"{name}: {', '.join(bad)}; first layer below 0.995: {first}"
                        (failed if kv == "f16" and mode == "per_loop" else below).append(msg)
                worst = int(np.argmin(c["per_tag"]))
                print(f"{'':22s} lowest tag: {tags[worst]} {c['per_tag'][worst]:.5f}", flush=True)
    gated = ", ".join(b for b in args.bundles if b in ACC_GATE)
    if below:
        print("compressed KV / last_loop below the f16 thresholds (reported, not gated):\n  " + "\n  ".join(below))
    print("FAIL\n  " + "\n  ".join(failed) if failed else f"PASS f16 per_loop gates: {gated}")
    return bool(failed)


def chunks(args):
    probes = [p["ids"] for p in json.loads((GOLD / "index.json").read_text())["probes"]]
    long = [t for p in probes for t in p][:700]  # spans more than one 512-token chunk
    seqs = probes + [long]
    print(f"sequence lengths {[len(s) for s in seqs]}")
    with tempfile.TemporaryDirectory() as tmp:
        for bundle, k, mode, kv in ((b, k, m, f) for b in args.bundles for k in args.ks if k != 2
                                    for m in args.modes for f in args.kv):
            ref = dump(bundle, k, seqs, tmp, kv=kv, mode=mode)
            for chunk in ("7,1,13,64,2", "1"):
                res = dump(bundle, k, seqs, tmp, chunk, kv=kv, mode=mode)
                rel = lambda key: max(float(np.abs(a[key] - b[key]).max() / np.abs(b[key]).max())
                                      for a, b in zip(res, ref))
                top = sum(int((a["top1"] != b["top1"]).sum()) for a, b in zip(res, ref))
                print(f"{bundle} K={k} {kv} {mode} chunks {chunk:12s} max|diff|/max|ref|: hidden(tags) "
                      f"{rel('hidden'):.2e} final {rel('final'):.2e} logits {rel('logits'):.2e}; top1 differs at "
                      f"{top}/{sum(len(s) for s in seqs)} positions", flush=True)


def prose(n, seed):
    import random
    sys.path.insert(0, str(Path(__file__).parent))
    import test_dory2_needle as needle
    return needle.Corpus(needle.tokenizer()).tokens(random.Random(seed), n)


def ppl(args):
    text = prose(8192, 7)
    seqs = [text[i:i + 2048] for i in range(0, len(text), 2048)]
    with tempfile.TemporaryDirectory() as tmp:
        for bundle, mode, kv in ((b, m, f) for b in args.bundles for m in args.modes for f in args.kv):
            out = run(bundle, 4, seqs, tmp, "--nll", kv=kv, mode=mode)
            print(f"{bundle} K=4 {kv:5s} {mode:9s} " + next(l for l in out.splitlines() if l.startswith("nll")),
                  flush=True)


def speed(args):
    ids = prose(65536 + 512, 3)
    with tempfile.TemporaryDirectory() as tmp:
        for bundle, k, mode, kv in ((b, k, m, f) for b in args.bundles for k in args.ks if k == 4
                                    for m in args.modes for f in args.kv):
            out = run(bundle, k, [ids], tmp, "--bench", "0,32768,65536", "-c", "70000", kv=kv, mode=mode)
            for line in out.splitlines():
                if line.startswith("bench"):
                    print(f"{bundle} K={k} {kv:5s} {mode:9s} {line}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="parity", choices=["parity", "chunks", "ppl", "speed"])
    ap.add_argument("--kv", nargs="+", default=KVS, choices=KVS)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--bundles", nargs="+", default=BUNDLES)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4])
    args = ap.parse_args()
    sys.exit({"parity": parity, "chunks": chunks, "ppl": ppl, "speed": speed}[args.what](args))

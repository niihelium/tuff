#!/usr/bin/env python3
"""P3 gates of tuff-dory2: the Loop-Seam Law and the out_42 cartridge (Exp 8). Run with the reference's venv.

  test_dory2_p3.py seam      extract / Procrustes-map / swap states of 183 countries, K=1,2,4
  test_dory2_p3.py fit       fit the cartridges with the INT8 reference (gradients) -> runs/dory2_p3/
  test_dory2_p3.py cart      own / cross-relation / multi-token with the fitted cartridges
  test_dory2_p3.py mrc       latency and VRAM: cartridge vs RAG-20/40/80/160 (the data has 160 facts)
"""
import argparse
import json
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")  # before numpy: uncapped BLAS pools in the Procrustes SVDs swamp the machine
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT.parent / "01_plato_key_for_gromov_holes"
OUT = ROOT / "runs/dory2_p3"
BIN = ROOT / "build-dory2/tuff-dory2"
MODELS = Path("/run/media/nii/pohjola/models/nvidia")
H = 3072
ENTRY = np.dtype([("entry_id", "<u4"), ("target_tid", "<u4"), ("chain_next_id", "<i4"), ("inject_tag", "<u2"),
                  ("pad", "<u2"), ("default_scale", "<f4"), ("entity", "S64"), ("key", "<f2", 384), ("delta", "<u2", H)])
assert ENTRY.itemsize == 6996
sys.dont_write_bytecode = True
sys.path.insert(0, str(REF))


def tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODELS / "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tokenizer.json"))
    tok.no_truncation()
    return lambda s: tok.encode(s, add_special_tokens=True).ids


def run(args, k, seqs, *extra):
    with tempfile.TemporaryDirectory() as tmp:
        ids = Path(tmp) / "ids.txt"
        ids.write_text("".join(" ".join(map(str, s)) + "\n" for s in seqs))
        r = subprocess.run([BIN, "--model", MODELS / f"dory2_4b_{args.bundle}.d2p", "--loops", str(k), "--ids", ids,
                            "--kv-quant", args.kv, *map(str, extra)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"exit {r.returncode}\n{r.stdout[-2000:]}{r.stderr}")
    return r.stdout


def gens(out):
    return [[int(x) for x in line.split("gen:")[1].split()] for line in out.splitlines() if " gen:" in line]


def gate_ok(top1, want, closed):
    return bool(top1 <= 0.02 if closed else abs(top1 - want) <= 0.03)


def seam(args):
    os.chdir(REF)
    from run_goal_suite import load_countries, load_anchors, fit_and_map_cv
    from run_paper1_mega_eval import load_cache
    enc = tokenizer()
    pairs = load_countries("countries_capitals.tsv")
    anchors = load_anchors("anchors_geo.txt", {c.lower() for c, _ in pairs})
    expected = [[t for t in row if t >= 0] for row in np.load(ROOT / "runs/dory2_golden/int8/acc_expected_ids.npy")]
    names = [c for c, _ in pairs] + list(anchors)
    seqs = [enc(f"The capital of {n} is") for n in names]
    assert all(len(enc(f"The capital of {n}")) == len(s) - 1 for n, s in zip(names, seqs)), "state is not at position -2"
    neutral = enc("The capital of Country is")
    donors = {"Qwen2.5-1.5B": (load_cache("Qwen__Qwen2.5-1.5B"), 19), "Gemma-2-2B": (load_cache("unsloth__gemma-2-2b"), 17)}
    ref = {(r[1], r[2], r[3]): float(r[5]) for r in
           (l.split(",") for l in open("results_dory2_int8_loop_seam.csv").read().splitlines()[1:])}
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in args.ks:
            tags = ["in_6", "h_in"] + [f"s{i}" for i in range(k)] + ["out_42"]
            base = gens(run(args, k, seqs, "--dump-tag", ",".join(tags), "--tag-pos", -2, "--out", f"{tmp}/st.bin", "-n", 1))
            st = np.fromfile(f"{tmp}/st.bin", np.float32).reshape(len(seqs), len(tags), H)
            print(f"K={k}: base top1 {np.mean([b[0] in e for b, e in zip(base, expected)]):.3f}", flush=True)
            for j, tag in enumerate(tags):
                z = [fit_and_map_cv(c["country_states"][l].astype(np.float32), st[:183, j], c["anchor_states"][l].astype(np.float32),
                                    st[183:, j], method="full_procrustes")[0] for c, l in donors.values()]
                np.concatenate(z).astype(np.float32).tofile(f"{tmp}/z.bin")
                got = gens(run(args, k, [neutral], "--swap-tag", tag, "--swap-in", f"{tmp}/z.bin", "--tag-pos", -2))
                closed = tag in (f"s{k - 1}", "out_42")
                for d, name in enumerate(donors):
                    top1 = np.mean([g[0] in e for g, e in zip(got[183 * d:], expected)])
                    want = ref[str(k), tag, name]
                    ok = gate_ok(top1, want, closed)
                    line = (f"  K={k} {tag:6s} {name:12s} top1 {top1:.3f} (int8 reference {want:.3f}) "
                            f"gate {'<= 0.02' if closed else 'ref +/- 0.03'} {'ok' if ok else 'MISS'}")
                    print(line, flush=True)
                    bad += [] if ok else [line.strip()]
    print("FAIL\n  " + "\n  ".join(bad) if bad else "PASS seam")
    return bool(bad)


MULTI = [
    ("The capital of Zelvoria is", " Krakon City"), ("The capital of Bremaria is", " Titan Prime"),
    ("The capital of Corvania is", " Alpha Zero"), ("The Helion-9 observatory is located in", " Gamma Array"),
    ("The capital of Nordhaven is", " Reykjavik Bay"), ("The core object studied in smooth geometry is", " Compact Manifolds"),
]


def facts():
    out = {x["prompt"]: x for x in reversed(json.loads((REF / "data_cartridge_200.json").read_text()))}
    return list(reversed(out.values()))


def fit(_args):
    os.chdir(REF)
    import torch
    from run_dory2_cartridge_and_cot import compute_edit_ids, find_dory2_snapshot
    from dory2_torch import load_dory2
    enc = tokenizer()
    model = load_dory2(find_dory2_snapshot(), device="cuda", quant_mode="int8")
    OUT.mkdir(parents=True, exist_ok=True)

    def entry(ids, tid, entity="", scale=1.0, max_norm=40.0):
        d, _ = compute_edit_ids(model, ids, tid, "out_42", max_norm=max_norm)
        e = np.zeros((), ENTRY)
        e["target_tid"], e["chain_next_id"], e["inject_tag"], e["default_scale"] = tid, -1, 1042, scale
        e["entity"] = entity.encode()
        e["delta"] = torch.from_numpy(d).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        return e

    def write(name, entries):
        a = np.array(entries, ENTRY)
        a["entry_id"] = np.arange(len(a))
        with open(OUT / f"{name}.d2c", "wb") as f:
            f.write(np.array([0x54524143324F4454], "<u8").tobytes() + np.array([1, len(a)], "<u4").tobytes() + a.tobytes())
        print(f"{name}.d2c: {len(a)} entries, {len(a) * ENTRY.itemsize / 2**20:.2f} MiB", flush=True)

    data = facts()
    write("facts", [entry(enc(x["prompt"]), enc(" " + x["answer"].strip())[0], x["entity"]) for x in data])
    multi = MULTI + [(x["prompt"], " " + x["answer"].strip()) for x in data if len(enc(" " + x["answer"].strip())) >= 2]
    entries, starts = [], []
    for prompt, answer in multi[:16]:
        ids, ans = enc(prompt), enc(answer)
        starts.append(len(entries))
        for i, t in enumerate(ans):
            e = entry(ids + ans[:i], t, scale=1.25, max_norm=60.0)
            e["chain_next_id"] = len(entries) + 1 if i + 1 < len(ans) else -1
            entries.append(e)
    write("multi", entries)
    (OUT / "meta.json").write_text(json.dumps({"multi": multi[:16], "starts": starts}))


def cart(args):
    enc = tokenizer()
    data, meta = facts(), json.loads((OUT / "meta.json").read_text())
    entries = np.fromfile(OUT / "facts.d2c", ENTRY, offset=16)
    n, bad = len(data), []

    def go(k, name, seqs, where, *extra):
        with tempfile.NamedTemporaryFile("w", suffix=".map") as f:
            f.write("".join(f"{e} {p}\n" for e, p in where))
            f.flush()
            return gens(run(args, k, seqs, "--cartridge", OUT / f"{name}.d2c", "--cart-map", f.name, *extra))

    def gate(label, value, ok):
        print(f"{label}: {value:.3f} {'ok' if ok else 'MISS'}", flush=True)
        if not ok:
            bad.append(f"{label}: {value:.3f}")

    own = [(i, -1) for i in range(n)]
    for k in args.ks:
        for key, name in (("prompt", "own"), ("cross_rel_neg", "cross_rel")):
            got = go(k, "facts", [enc(x[key]) for x in data], own)
            hit = float(np.mean([g[0] == e["target_tid"] for g, e in zip(got, entries)]))
            gate(f"K={k} {name}", hit, hit >= 0.93 if name == "own" else hit == 0.0)
    answers = [enc(a) for _, a in meta["multi"]]
    got = go(1, "multi", [enc(p) for p, _ in meta["multi"]], [(s, -1) for s in meta["starts"]], "-n", max(map(len, answers)))
    exact = sum(g[:len(a)] == a for g, a in zip(got, answers))
    print(f"K=1 multi-token exact {exact}/{len(answers)} (Exp 8: 14/16, not gated)")
    print("FAIL\n  " + "\n  ".join(bad) if bad else "PASS cartridge")
    return bool(bad)


def mrc(args):
    enc, data = tokenizer(), facts()
    q = data[0]["prompt"]
    rag = [20, 40, 80, len(data)]
    seqs = [enc(q)] + [enc("\n".join(f"{x['prompt']} {x['answer'].strip()}." for x in data[:m]) + "\n" + q) for m in rag]
    tid = enc(" " + data[0]["answer"].strip())[0]
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write(q + "\n")
        f.flush()
        for k in args.ks:
            out = run(args, k, seqs, "--cartridge", OUT / "facts.d2c", "--mrc-bench", "--prompts-file", f.name)
            for label, line in zip([f"Cartridge-{len(data)}"] + [f"RAG-{m}" for m in rag],
                                   [l for l in out.splitlines() if l.startswith("mrc")]):
                right = int(re.search(r"token (\d+)", line)[1]) == tid
                print(f"K={k} {label:13s} {line.split(': ', 1)[1]} {'right' if right else 'WRONG'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["seam", "fit", "cart", "mrc"])
    ap.add_argument("--bundle", default="q8")
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4])
    a = ap.parse_args()
    sys.exit({"seam": seam, "fit": fit, "cart": cart, "mrc": mrc}[a.what](a))

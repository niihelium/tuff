#!/usr/bin/env python3
"""Golden outputs for the Dory2 CUDA runtime, written to runtime/runs/dory2_golden/.

Run with 01_plato_key_for_gromov_holes/.venv/bin/python: `int8` (GPU), then `bf16` (CPU), then `summary`.

index.json: "arrays" {path: {shape, dtype}}; "probes" [{name, text, ids}]; "ks"; "hidden_tags" {K: [tag]}
(row order of hidden files); "countries"; "seconds"; "summary".
  {mode}/k{K}_p{i}_top1.npy    int32 [S]            argmax at every position
  {mode}/k{K}_p{i}_logits.npy  float32 [vocab]      last position
  {mode}/k{K}_p{i}_hidden.npy  float32 [tags,2,H]   [:,0] = first position, [:,1] = last
  int8/acc_prompt_ids.npy      int32 [183,L]        padded with -1
  int8/acc_expected_ids.npy    int32 [183,2]        padded with -1
  int8/acc_k{K}_pred.npy       int32 [183]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "01_plato_key_for_gromov_holes"
OUT = ROOT / "runtime/runs/dory2_golden"
KS = [1, 2, 4]

COUNTRIES = ["France", "Japan", "Brazil", "Egypt", "Canada", "Kazakhstan", "New Zealand",
             "Bosnia and Herzegovina", "Trinidad and Tobago", "Mongolia", "Peru", "Saint Kitts and Nevis"]
PROSE = ("The lighthouse keeper climbed the narrow stairs every evening, carrying a small brass lamp "
         "and a notebook in which he recorded the weather, the passing ships, and the height of the tide. ")
TEXTS = {
    "arithmetic": "12 + 7 = 19\n45 - 18 = 27\n6 * 9 = 54\n144 / 12 =",
    "prose_short": "The weather in the mountains changed quickly, and by noon the hikers had decided to",
    "list": "Shopping list:\n1. Apples\n2. Bread\n3. Milk\n4. Eggs\n5. Olive oil\n6. Rice\n7. Tomatoes\n8. Cheese\n9.",
    "code": ('def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n    a, b = 0, 1\n'
             "    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
             "def is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n"
             "        if n % d == 0:\n            return False\n    return True\n\nprint(fibonacci("),
    "prose_mid": PROSE * 2 + "When the storm finally arrived, he",
    "prose_long": PROSE * 4 + "One winter night, however, the lamp",
    "list_long": "".join(f"Item {i}: the box number {i} holds {i * 3} marbles.\n" for i in range(1, 16)) + "Item 16:",
    "prose_xlong": PROSE * 8 + "Years later, his daughter found the notebook and",
}


def save(index, rel, a):
    assert a.dtype.kind != "f" or np.isfinite(a).all(), f"non-finite values in {rel}"
    np.save(OUT / rel, a)
    index["arrays"][rel] = {"shape": list(a.shape), "dtype": a.dtype.name}


def tags_for(k):
    return ([f"in_{i}" for i in range(14)] + ["h_in"]
            + [t for l in range(k) for t in [f"l{l}_{i}" for i in range(14, 38)] + [f"s{l}"]]
            + [f"out_{i}" for i in range(38, 52)])


def run(mode):
    sys.path.insert(0, str(EXP))
    from dory2_torch import load_dory2
    from extract_mega_roster import get_case_insensitive_target_ids
    from run_dory2_precision_check import find_dory2_snapshot, load_tok
    from run_goal_suite import load_countries

    torch.set_num_threads(min(12, os.cpu_count() or 4))
    torch.set_grad_enabled(False)
    t0 = time.time()
    device = "cuda" if mode == "int8" else "cpu"
    (OUT / mode).mkdir(parents=True, exist_ok=True)
    path = OUT / "index.json"
    index = json.loads(path.read_text()) if path.exists() else {"arrays": {}, "seconds": {}}

    snap = find_dory2_snapshot()
    tok = load_tok(snap)
    texts = {f"capital_{c}": f"The capital of {c} is" for c in COUNTRIES} | TEXTS
    probes = [{"name": n, "text": t, "ids": tok(t, add_special_tokens=True).input_ids} for n, t in texts.items()]
    assert len(probes) == 20
    print("probe lengths", [len(p["ids"]) for p in probes], flush=True)
    index.update(probes=probes, ks=KS, hidden_tags={str(k): tags_for(k) for k in KS})

    model = load_dory2(snap, device=device, quant_mode=mode)

    def forward(ids, k, tags=None):
        return model(torch.tensor([ids], device=device), num_loops=k, capture_tags=tags)

    # shortest first, so a too-slow CPU run shows up early
    for i, p in sorted(enumerate(probes), key=lambda x: len(x[1]["ids"])):
        for k in KS:
            t = time.time()
            tags = tags_for(k)
            logits, cap = forward(p["ids"], k, set(tags))
            stem = f"{mode}/k{k}_p{i:02d}"
            save(index, f"{stem}_top1.npy", logits[0].argmax(-1).cpu().numpy().astype(np.int32))
            save(index, f"{stem}_logits.npy", logits[0, -1].float().cpu().numpy())
            save(index, f"{stem}_hidden.npy", torch.stack([cap[n][0, [0, -1]].float() for n in tags]).cpu().numpy())
            print(f"{mode} probe {i:02d} len={len(p['ids'])} K={k} {time.time() - t:.1f}s", flush=True)

    if mode == "int8":
        pairs = load_countries(str(EXP / "countries_capitals.tsv"))
        assert len(pairs) == 183
        prompts = [tok(f"The capital of {c} is", add_special_tokens=True).input_ids for c, _ in pairs]
        expected = [get_case_insensitive_target_ids(tok, cap) for _, cap in pairs]
        pad = lambda rows: np.array([r + [-1] * (max(map(len, rows)) - len(r)) for r in rows], dtype=np.int32)
        index["countries"] = [c for c, _ in pairs]
        save(index, "int8/acc_prompt_ids.npy", pad(prompts))
        save(index, "int8/acc_expected_ids.npy", pad(expected))
        index["accuracy"] = {}
        for k in KS:
            pred = [int(forward(ids, k)[0][0, -1].float().argmax()) for ids in prompts]
            save(index, f"int8/acc_k{k}_pred.npy", np.array(pred, dtype=np.int32))
            index["accuracy"][str(k)] = sum(p in e for p, e in zip(pred, expected)) / len(pairs)
            print(f"int8 K={k} accuracy {index['accuracy'][str(k)]:.4f}", flush=True)

    index["seconds"][mode] = round(time.time() - t0, 1)
    path.write_text(json.dumps(index, indent=1))
    print(f"__DONE {mode} {index['seconds'][mode]}s", flush=True)


def summary():
    index = json.loads((OUT / "index.json").read_text())
    for rel, meta in index["arrays"].items():
        a = np.load(OUT / rel)
        assert list(a.shape) == meta["shape"] and a.dtype.name == meta["dtype"], rel
        assert a.dtype.kind != "f" or np.isfinite(a).all(), rel
    n = len(index["probes"])
    out = {}
    for k in KS:
        tags = index["hidden_tags"][str(k)]
        cos = {f"{t}@{pos}": [] for t in ("h_in", "s0", "out_42") for pos in ("last", "first")}
        agree, total, last = 0, 0, 0
        for i in range(n):
            load = lambda mode, what: np.load(OUT / f"{mode}/k{k}_p{i:02d}_{what}.npy")
            a, b = load("int8", "hidden").astype(np.float64), load("bf16", "hidden").astype(np.float64)
            for key, vals in cos.items():
                t, pos = key.split("@")
                x, y = a[tags.index(t), int(pos == "last")], b[tags.index(t), int(pos == "last")]
                vals.append(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
            x, y = load("int8", "top1"), load("bf16", "top1")
            agree += int((x == y).sum())
            total += len(x)
            last += int(x[-1] == y[-1])
        out[str(k)] = {
            "cosine": {key: {"min": float(min(v)), "mean": float(np.mean(v))} for key, v in cos.items()},
            "top1_all_positions": agree / total, "positions": total, "top1_last_position": last / n,
        }
    index["summary"] = out
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({"summary": out, "accuracy": index["accuracy"], "seconds": index["seconds"],
                      "arrays": len(index["arrays"])}, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("int8", "bf16", "summary")
    summary() if mode == "summary" else run(mode)

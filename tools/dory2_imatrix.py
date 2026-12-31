#!/usr/bin/env python3
"""K=4 activation statistics ("imatrix") for dory2pack.py, from the INT8 reference model on local text.

For each quantized 2-D matrix: imp/<name> mean squared input per column, count/<name> input vectors,
energy/<name> mean squared output norm (0 for lm_head), plus tokens. Resumable: rerun until exit code 0
(3 = time budget reached, progress kept in OUT.part.npz).
"""

import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

import dory2pack

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # transcendence/
REF_DIR = os.path.join(ROOT, "01_plato_key_for_gromov_holes")
HF = os.path.expanduser("~/.cache/huggingface/hub")
PAPERS = "/home/nii/workspace/astrogenesis/reranker/data/weaviate_export/papers_chunks_all.jsonl"
MIX = {"wiki": 64, "science": 48, "code": 64, "math": 32, "qa": 48}  # chunks per 256


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def documents(kind, rng):
    """Public text already on this machine, shuffled. Nothing from the Dory2 evaluation material."""
    if kind == "wiki":
        import pyarrow.parquet as pq
        path = glob.glob(HF + "/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/train-*.parquet")[0]
        text = "".join(pq.read_table(path).column("text").to_pylist())
        docs = [d for d in text.split("\n = ") if len(d) > 200]  # sections and articles
    elif kind == "science":  # published astronomy papers: web-style scientific prose with LaTeX math
        size, docs = os.path.getsize(PAPERS), []
        with open(PAPERS, "rb") as f:
            for _ in range(3000):
                f.seek(rng.randrange(size))
                f.readline()
                line = f.readline()
                if line:
                    text = json.loads(line)["content"]
                    if sum(c.isascii() for c in text) > 0.97 * len(text):
                        docs.append(text)
    elif kind == "code":  # open-source Python packages and llama.cpp
        venv = glob.glob(REF_DIR + "/.venv/lib/python*/site-packages")[0]
        paths = [p for pkg in ("torch", "transformers", "numpy", "scipy")
                 for p in sorted(glob.glob(f"{venv}/{pkg}/**/*.py", recursive=True))]
        cpp = [p for d in ("src", "common", "ggml/src")
               for p in sorted(glob.glob(f"/home/nii/src/llama.cpp/{d}/*.c*"))]
        rng.shuffle(paths)
        docs = []
        for p in paths[:600] + cpp:
            with open(p, encoding="utf-8", errors="ignore") as f:
                text = f.read()[:12000]
            if len(text) > 1000:
                docs.append(text)
    elif kind == "math":
        data = ROOT + "/sandbox/data/eval/"
        docs = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in jsonl(data + "gsm8k_full.jsonl")]
        docs += [f"Question: {r['question']}\nOptions: {r['options']}\nAnswer: {r['answer']}"
                 for r in jsonl(data + "mmlu_pro_full.jsonl")]
    else:  # public synthetic multi-turn QA / tool-use datasets
        docs = []
        for name in ("toolace", "apigen_mt", "when2call_train"):
            with open(f"{ROOT}/sandbox/data/episodes/{name}.jsonl", encoding="utf-8") as f:
                lines = f.readlines()
            for line in rng.sample(lines, 400):
                r = json.loads(line)
                docs.append("\n".join(str(v)[:n] for v, n in ((r["system"], 3000), (r["tools"], 1500), (r["turns"], 8000)) if v))
    rng.shuffle(docs)
    return docs


def build_corpus(src, n_chunks, ctx):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
    rng = random.Random(0)
    chunks, kinds = [], []
    for kind, share in MIX.items():
        want, buf, got = round(share * n_chunks / 256), [], 0
        for doc in documents(kind, rng):
            buf += tok.encode(doc, add_special_tokens=False).ids[:2 * ctx] + [11]  # eos
            while len(buf) >= ctx and got < want:
                chunks.append(buf[:ctx])
                kinds.append(kind)
                buf, got = buf[ctx:], got + 1
            if got == want:
                break
        print(f"corpus {kind}: {got}/{want} chunks", flush=True)
    order = list(range(len(chunks)))
    rng.shuffle(order)  # so any prefix is a balanced sample
    return np.array([chunks[i] for i in order], np.int64), np.array([kinds[i] for i in order])


def save(path, arrays):
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)


@torch.no_grad()
def main(a):
    if os.path.exists(a.out):
        print(f"{a.out} already complete")
        return
    part = a.out + ".part.npz"
    if os.path.exists(part):
        with np.load(part) as f:
            state = dict(f)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        corpus, kinds = build_corpus(a.src, a.chunks, a.ctx)
        state = {"corpus": corpus, "kinds": kinds, "done": np.int64(0), "seconds": np.float64(0)}
        save(part, state)
    corpus, done = state["corpus"], int(state["done"])

    sys.dont_write_bytecode = True
    sys.path.insert(0, a.ref_dir)
    from dory2_torch import load_dory2
    # the GPU may be shared: do not start loading until the INT8 model and one batch fit
    while torch.cuda.mem_get_info()[0] < 6 * 2**30:
        if a.max_seconds and time.time() - T0 > a.max_seconds / 2:
            print("GPU busy, giving the slot back")
            sys.exit(3)
        time.sleep(5)
    model = load_dory2(a.src, device="cuda", quant_mode="int8")

    names = [n for n, _, q, _ in dory2pack.manifest("q4_mix")
             if q not in (dory2pack.F32, dory2pack.BF16) and n != "model.embed_tokens.weight"]
    modules = dict(model.named_modules())
    sums, energy, count = {}, {}, {}

    def hook(name):
        def run(_mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            if name not in sums:
                sums[name] = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
                energy[name], count[name] = torch.zeros((), dtype=torch.float64, device=x.device), 0
            sums[name] += x.square().sum(0).double()
            count[name] += len(x)
            if out is not None:
                for part_ in out.split(1024, 1):  # bounded float32 copy
                    energy[name] += part_.float().square().sum().double()
        return run

    for name in names:
        if name != "lm_head.weight":
            modules[name.removesuffix(".weight")].register_forward_hook(hook(name))
    head_hook = hook("lm_head.weight")

    start, resumed_at, last = time.time(), done, 0.0
    while done < len(corpus):
        if a.max_seconds and time.time() - T0 + 1.2 * last > a.max_seconds and done > resumed_at:
            break
        t = time.time()
        ids = torch.from_numpy(corpus[done:done + a.batch]).cuda()
        try:
            hidden, _ = model.model(ids, num_loops=4)  # lm_head itself is not needed: its input is `hidden`
            head_hook(None, (hidden,), None)
        except torch.OutOfMemoryError as e:
            print(f"GPU out of memory at chunk {done}, progress kept: {e}")
            sys.exit(3)  # partial sums of this batch are discarded with the process
        for name in names:
            new = {"sum/": sums[name].cpu().numpy(), "energy_sum/": float(energy[name]), "count/": count[name]}
            for key, value in new.items():
                state[key + name] = state.get(key + name, 0) + np.asarray(value)
            sums[name].zero_()
            energy[name].zero_()
            count[name] = 0
        done += len(ids)
        last = time.time() - t
        state["done"] = np.int64(done)
        state["seconds"] = state["seconds"] + last
        save(part, state)
        print(f"{done}/{len(corpus)} chunks, batch {last:.1f}s, peak VRAM "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    print(f"held {time.time() - T0:.0f}s ({time.time() - start:.0f}s computing)", flush=True)
    if done < len(corpus):
        sys.exit(3)

    out = {"tokens": np.int64(corpus.size), "seconds": state["seconds"], "kinds": state["kinds"]}
    for name in names:
        n = state["count/" + name]
        out["imp/" + name] = (state["sum/" + name] / n).astype(np.float32)
        out["energy/" + name] = state["energy_sum/" + name] / n
        out["count/" + name] = n
        assert np.isfinite(out["imp/" + name]).all() and n % corpus.size == 0, name
    save(a.out, out)
    os.unlink(part)
    print(f"__DONE {a.out}: {len(names)} matrices, {corpus.size} tokens, {float(state['seconds']):.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=dory2pack.SRC)
    ap.add_argument("--ref-dir", default=REF_DIR, help="directory with dory2_torch.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=0, help="stop and exit 3 before this much wall time")
    main(ap.parse_args())

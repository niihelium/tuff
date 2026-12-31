#!/usr/bin/env python3
"""Verify a .d2p bundle against the source checkpoint. Usage: test_dory2_pack.py BUNDLE [--src DIR]

--oracle IMATRIX additionally compares tools/dory2pack.py's quantizers with llama.cpp's libggml-base (test-only)."""

import argparse
import ctypes
import glob
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/run/media/nii/pohjola/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
GGML = "/home/nii/src/llama.cpp/build/bin/libggml-base.so"
F32, Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 0, 8, 12, 13, 14, 30
BLOCK = {F32: (1, 4), BF16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210)}
NAMES = {F32: "F32", BF16: "BF16", Q8_0: "Q8_0", Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K"}
# calibrated Q4_K spends its error on rarely-excited columns, so plain RMS is looser than uncalibrated
LIMIT = {Q8_0: 0.01, Q4_K: 0.15, Q5_K: 0.08, Q6_K: 0.05}
HOST = re.compile(r"model\.loop_conditioner\."
                  r"|.*loop_conditioning\.(gamma_head|beta_head|gate_head|adapter_gate)\."
                  r"|model\.loop_seam\.(entry_gamma|entry_beta|exit_gate|input_mix)\.")


def check_header(src):
    code = r'''
#include <cstdio>
#include "dory2_format.h"
using namespace leanlab;
int main() {
    printf("%zu %zu %zu %zu %llu\n", sizeof(Dory2Header), sizeof(TensorDesc),
           offsetof(Dory2Header, gpu_bytes), offsetof(TensorDesc, dims), (unsigned long long)D2P_MAGIC);
    for (int i = 0; i < D2_N_LAYERS; i++)
        puts(d2_is_attn(i) ? "full_attention" : d2_is_linear(i) ? "linear_attention" : "mlp");
}
'''
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "a")
        subprocess.run(["g++", "-std=c++20", "-Wall", "-I", os.path.join(ROOT, "src"), "-x", "c++", "-", "-o", exe],
                       input=code, text=True, check=True)
        out = subprocess.check_output([exe], text=True).split("\n")
    assert [int(v) for v in out[0].split()] == [struct.calcsize("<QIIQQQ88x"), struct.calcsize("<64sQQII4I"),
                                                32, 88, 0x50324459524F4454], out[0]
    with open(os.path.join(src, "config.json")) as f:
        assert out[1:53] == json.load(f)["layer_types"]
    print("header: g++ struct sizes/offsets and layer types OK")


def f16(b):
    return b.view("<f2").astype(np.float32)


def dequantize(qtype, raw):
    """Independent numpy decode of ggml blocks."""
    b = raw.reshape(-1, BLOCK[qtype][1])
    n = len(b)
    if qtype == Q8_0:
        return (f16(b[:, :2].copy()) * b[:, 2:].view(np.int8)).reshape(-1)
    y = np.empty((n, 256), np.float32)
    if qtype in (Q4_K, Q5_K):
        d, dmin = f16(b[:, 0:2].copy()), f16(b[:, 2:4].copy())
        s, q = b[:, 4:16], b[:, -128:]
        for j in range(8):
            if j < 4:
                sc, m = s[:, j] & 63, s[:, j + 4] & 63
            else:
                sc = (s[:, j + 4] & 15) | ((s[:, j - 4] >> 6) << 4)
                m = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
            qs = q[:, 32 * (j // 2):32 * (j // 2) + 32]
            nib = qs >> 4 if j & 1 else qs & 15
            if qtype == Q5_K:
                nib = nib + 16 * ((b[:, 16:48] >> j) & 1)  # qh bit 2*group + half
            y[:, 32 * j:32 * j + 32] = d * sc[:, None] * nib - dmin * m[:, None]
        return y.reshape(-1)
    ql, qh, s = b[:, :128], b[:, 128:192], b[:, 192:208].view(np.int8)
    d = f16(b[:, 208:210].copy())
    for half in range(2):
        lo, hi = ql[:, 64 * half:64 * half + 64], qh[:, 32 * half:32 * half + 32]
        for k in range(4):  # 32-element runs
            nib = (lo[:, 32 * (k & 1):32 * (k & 1) + 32] >> (4 * (k >> 1))) & 15
            y[:, 128 * half + 32 * k:128 * half + 32 * k + 32] = nib | (((hi >> (2 * k)) & 3) << 4)
    return (d * np.repeat(s, 16, axis=1) * (y - 32)).reshape(-1)


def oracle(src, imatrix):
    """Same rows through our quantizers and ggml's; both decoded by ggml's own dequantizer."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import dory2pack
    lib = ctypes.CDLL(GGML)

    class InitParams(ctypes.Structure):
        _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]

    lib.ggml_init.restype = ctypes.c_void_p
    lib.ggml_init.argtypes = [InitParams]
    lib.ggml_free.argtypes = [ctypes.c_void_p]
    lib.ggml_free(lib.ggml_init(InitParams(1 << 20, None, False)))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    stats = np.load(imatrix)
    source = dory2pack.Source(src)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = 16
    print(f"{'matrix':44} {'type':5} {'plain ours/ggml':>16} {'weighted ours/ggml':>19} {'rel RMS':>8}")
    worst = 0.0
    for name in ("model.layers.0.mixer.v_proj.weight", "model.layers.5.mixer.q_proj.weight",
                 "model.layers.20.mixer.up_proj.weight", "model.layers.20.mixer.down_proj.weight",
                 "model.layers.42.mixer.o_proj.weight", "model.layers.30.loop_conditioning.up_proj.weight",
                 "lm_head.weight"):
        x = next(source.chunks(name))[:rows].float().contiguous()
        n = x.shape[1]
        imp = np.ascontiguousarray(stats["imp/" + name])
        for qt in (Q8_0, Q4_K, Q5_K, Q6_K):
            if n % BLOCK[qt][0]:
                continue
            row_bytes = n // BLOCK[qt][0] * BLOCK[qt][1]
            w = None if qt == Q8_0 else torch.from_numpy(imp).to(device)
            ours = dory2pack.quantize(qt, x.to(device), w).cpu().numpy()
            theirs = np.zeros((rows, row_bytes), np.uint8)
            lib.ggml_quantize_init(qt)
            got = lib.ggml_quantize_chunk(qt, x.numpy().ctypes.data, theirs.ctypes.data, 0, rows, n,
                                          None if qt == Q8_0 else imp.ctypes.data)
            assert got == rows * row_bytes
            decode = getattr(lib, "dequantize_row_q" + NAMES[qt][1:])
            decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            out = {}
            for who, raw in (("ours", ours), ("ggml", theirs)):
                y = np.empty((rows, n), np.float32)
                for r in range(rows):
                    decode(raw[r].ctypes.data, y[r].ctypes.data, n)
                out[who] = y
            # our bytes must mean the same to ggml, to this test's numpy decoder and to the packer's torch one
            assert np.allclose(out["ours"], dequantize(qt, ours.reshape(-1)).reshape(rows, n), rtol=1e-6, atol=0)
            assert np.allclose(out["ours"], dory2pack.dequantize(qt, torch.from_numpy(ours)).numpy(), rtol=1e-6, atol=0)
            plain = {k: float(((y - x.numpy()) ** 2).sum()) for k, y in out.items()}
            weighted = {k: float((((y - x.numpy()) ** 2).astype(np.float64) @ imp).sum()) for k, y in out.items()}
            a, b = plain["ours"] / plain["ggml"], weighted["ours"] / weighted["ggml"]
            worst = max(worst, a, b)
            rel = (plain["ours"] / float((x.numpy() ** 2).sum())) ** 0.5
            print(f"{name.removeprefix('model.').removesuffix('.weight'):44} {NAMES[qt]:5} {a:16.4f} {b:19.4f} {rel:8.3%}")
    assert worst <= 1.03, f"squared error {worst:.3f}x ggml's"
    print(f"oracle PASS: worst squared-error ratio to ggml {worst:.4f}")


def main(bundle, src):
    check_header(src)
    source = {}
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        f = safe_open(path, framework="pt")
        for k in f.keys():
            assert k not in source, k
            source[k] = f
    with open(os.path.join(src, "model.safetensors.index.json")) as f:
        assert set(source) == set(json.load(f)["weight_map"])

    size = os.path.getsize(bundle)
    data = np.memmap(bundle, np.uint8, "r")
    magic, ver, n, data_off, total, gpu = struct.unpack_from("<QIIQQQ", data, 0)
    assert (magic, ver) == (0x50324459524F4454, 1)
    assert total == size, (total, size)
    assert data_off % 128 == 0 and data_off >= 128 + n * 104 and gpu % 128 == 0 and data_off + gpu <= total

    descs = {}
    end = 0
    rows_desc = []
    for i in range(n):
        name, off, nb, qt, nd, *dims = struct.unpack_from("<64sQQII4I", data, 128 + i * 104)
        name = name.rstrip(b"\0").decode()
        assert name not in descs, f"duplicate {name}"
        descs[name] = (off, nb, qt, nd, dims)
        rows_desc.append((off, nb, name))
    extra, missing = set(descs) - set(source), set(source) - set(descs)
    assert not extra and not missing, (sorted(extra), sorted(missing))
    assert n == len(source) == 774
    for off, nb, name in sorted(rows_desc):
        assert off % 128 == 0, name
        assert off >= end and off - end < 128, f"overlap or gap before {name}"
        end = off + nb
        assert (off >= gpu) == bool(HOST.match(name)), f"wrong region: {name}"
        assert off >= gpu or off + nb <= gpu, f"straddles gpu_bytes: {name}"
    assert data_off + (end + 127) // 128 * 128 == total

    small = descs["lm_head.weight"][2] == Q6_K
    errs, exact, trunk = {}, {F32: 0, BF16: 0}, []
    for name, (off, nb, qt, nd, dims) in descs.items():
        sl = source[name].get_slice(name)
        shape = sl.get_shape()
        n_in, n_out = shape[-1], shape[0] if len(shape) > 1 else 1
        assert nd == min(len(shape), 2) and dims[:2] == [n_in, n_out if nd == 2 else 0] and dims[2:] == [0, 0], name
        block, bsize = BLOCK[qt]
        row_bytes = n_in // block * bsize
        assert n_in % block == 0 and nb == row_bytes * n_out, name

        layer = int(name.split(".")[2]) if name.startswith("model.layers.") else -1
        if len(shape) == 1 or "conv1d" in name:
            want = {F32}
        elif HOST.match(name):
            want = {BF16}
        elif re.search(r"\.(a|b)_proj\.", name):
            want = {Q8_0} if small else {BF16}
        elif re.search(r"loop_conditioning\.(down|up)_proj|state_update\.proj", name):
            want = {Q8_0}
        elif name in ("lm_head.weight", "model.embed_tokens.weight"):
            want = {Q6_K} if small else {Q8_0}
        elif not small:
            want = {Q8_0}
        else:
            trunk.append(qt)
            want = {Q5_K, Q6_K} if layer in (5, 6, 42) else {Q4_K, Q5_K, Q6_K}
        assert qt in want, (name, NAMES[qt], [NAMES[w] for w in want])

        raw = data[data_off + off:data_off + off + nb]
        if qt in (F32, BF16):
            x = source[name].get_tensor(name)
            x = x.float().numpy() if qt == F32 else x.view(torch.int16).numpy()
            assert np.array_equal(raw, np.ascontiguousarray(x).reshape(-1).view(np.uint8)), name
            exact[qt] += 1
            continue
        kind = re.sub(r"\.\d+\.", ".N.", name) + f" [{n_out}x{n_in}]"
        rows = np.unique(np.linspace(0, n_out - 1, 64 if n_out > 100000 else 16).astype(int))
        e = errs.setdefault((kind, qt), [0.0, 0.0, 0])  # one kind can mix types in q4_mix
        for r in rows:
            x = sl[int(r):int(r) + 1].float().numpy().reshape(-1).astype(np.float64)
            y = dequantize(qt, np.array(raw[r * row_bytes:(r + 1) * row_bytes]))
            e[0] += float(((x - y) ** 2).sum())
            e[1] += float((x ** 2).sum())
        e[2] += 1

    if small:
        assert len(trunk) == 185 and sum(q != Q4_K for q in trunk) >= round(185 / 4), "top quartile not promoted"
    preset = "q4_mix" if small else "q8_mix"
    counts = {NAMES[q]: sum(d[2] == q for d in descs.values()) for q in NAMES}
    print(f"tensors per type: {counts}")
    print(f"bundle {bundle} ({preset}): {n}/{len(source)} names, 0 missing, 0 extra")
    print(f"total {total:,} B = {total / 2**30:.3f} GiB, gpu_bytes {gpu:,} B = {gpu / 2**30:.3f} GiB")
    print(f"lossless exact: {exact[F32]} F32, {exact[BF16]} BF16")
    print(f"{'kind':62} {'type':5} {'tensors':>7} {'rel RMS':>8}")
    bad = []
    for (kind, qt), (se, sx, count) in sorted(errs.items()):
        rel = (se / sx) ** 0.5
        print(f"{kind:62} {NAMES[qt]:5} {count:7d} {rel:8.3%}")
        if not rel < LIMIT[qt]:
            bad.append(kind)
    assert not bad, f"error above limit: {bad}"
    limit = 3.1 if small else 4.6
    assert total <= limit * 2**30, f"size gate {limit} GiB exceeded"
    print("PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--oracle", metavar="IMATRIX")
    a = ap.parse_args()
    if a.oracle:
        oracle(a.src, a.oracle)
    main(a.bundle, a.src)

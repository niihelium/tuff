#!/usr/bin/env python3
"""CPU-only checks for UD-Q3_K_XL support (IQ4_NL / IQ3_S / IQ4_XS). Needs numpy; gguf for the IQ3_S reference.

    python tests/test_ud35_pack.py
"""
import collections
import ctypes
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import q4pack as q  # noqa: E402

UD = "/run/media/nii/pohjola/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-0000%d-of-00002.gguf"
SKIPPED = []


def skip(msg):
    SKIPPED.append(msg)
    print(f"SKIP: {msg}")


def load_shards():
    if not all(Path(UD % i).is_file() for i in (1, 2)):
        skip("UD-Q3_K_XL shards not found: header, real-row and real-packing checks not run")
        return None
    return [q.parse_gguf(UD % i) for i in (1, 2)]


def test_headers(shards):
    expect = [
        {0: (335, 93199872), 1: (1, 65536), 8: (412, 1860845568), 12: (57, 6521720832), 14: (1, 417177600),
         20: (1, 286064640), 21: (48, 5536481280), 23: (32, 4563402752), 30: (24, 70778880)},
        {20: (1, 11520258048)},
    ]
    for s, want in zip(shards, expect):
        hist = collections.defaultdict(lambda: [0, 0])
        ts = sorted(s["tensors"], key=lambda t: t["offset"])
        for t, nxt in zip(ts, ts[1:] + [None]):
            nb = q.tensor_nbytes(t["qtype"], t["dims"])
            hist[t["qtype"]][0] += 1
            hist[t["qtype"]][1] += nb
            end = s["file_size"] - s["data_off"] if nxt is None else nxt["offset"]
            assert q.align_up(t["offset"] + nb, s["align"]) == q.align_up(end, s["align"]), t["name"]
        assert {k: tuple(v) for k, v in hist.items()} == want, dict(hist)

    layers = q.collect_expert_map(shards[0])
    types = [(l["gate"]["qtype"], l["up"]["qtype"], l["down"]["qtype"]) for l in layers]
    assert types == [(21, 21, 12)] * 24 + [(23, 23, 12)] * 16 + [(12, 12, 12)]
    print("ok: headers, type histogram, offsets vs file end, per-layer expert types")


def test_layouts():
    # (qtype, rows, in_dim) -> (slot_bytes, qs_off, hm_off, sc_off, d_off)
    want = {
        (q.QT_IQ3_S, 1024, 2048): (933888, 0, 524288, 851968, 917504),
        (q.QT_IQ4_XS, 1024, 2048): (1130496, 0, 0, 1048576, 1114112),
        (q.QT_IQ4_NL, 1024, 2048): (1179648, 0, 0, 0, 1048576),
        (q.QT_IQ3_S, 2048, 512): (466944, 0, 262144, 425984, 458752),
        (q.QT_IQ4_XS, 2048, 512): (565248, 0, 0, 524288, 557056),
        # pre-existing types must not move
        (q.QT_Q3_K, 1024, 2048): (933888, 0, 524288, 786432, 917504),
        (q.QT_Q2_K, 1024, 2048): (688128, 0, 0, 524288, 655360),
        (q.QT_Q2_0, 1024, 2048): (589824, 0, 0, 0, 524288),
        (q.QT_Q4_K, 2048, 512): (589824, 0, 0, 0, 0),
    }
    for key, v in want.items():
        assert q.compute_slot_layout(*key) == v, (key, q.compute_slot_layout(*key))
    assert q.iq3s_signs_off(524288, 1024, 8) == 589824
    for fn in (lambda: q.q4_ggml_row_bytes(22, 256), lambda: q.compute_slot_layout(22, 1024, 2048)):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("unknown qtype accepted")
    print("ok: slot layouts, unknown qtype rejected")


def test_cpp_constants(tmp):
    names = sorted(n for n in dir(q) if n.startswith("QT_"))
    body = "".join(f'std::printf("{n} %u %zu\\n", (unsigned){n}, q4_ggml_row_bytes({n}, 2048));\n' for n in names)
    (tmp / "probe.cpp").write_text(
        '#include <cstdio>\n#include "pack_format.h"\nusing namespace leanlab;\n'
        "static_assert(sizeof(TensorDesc)==104 && sizeof(DenseHeader)==448 && sizeof(LayerExpDescGPU)==80 "
        '&& sizeof(LayerExpDescCPU)==56, "abi");\n'
        f"int main(){{\n{body}}}\n"
    )
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", f"-I{ROOT / 'src'}", str(tmp / "probe.cpp"), "-o", str(tmp / "probe")], check=True)
    for line in subprocess.check_output([str(tmp / "probe")], text=True).splitlines():
        name, val, rb = line.split()
        assert getattr(q, name) == int(val), line
        assert q.q4_ggml_row_bytes(int(val), 2048) == int(rb), line
    print(f"ok: {len(names)} qtypes agree with pack_format.h")


def expert_rows(shard, mm, name, rows):
    t = next(t for t in shard["tensors"] if t["name"] == name)
    rb = q.q4_ggml_row_bytes(t["qtype"], t["dims"][0])
    off = shard["data_off"] + t["offset"]
    return t["qtype"], np.array(mm[off : off + rows * rb]).reshape(rows, rb)


def check_pack(qt, raw, in_dim, tag):
    rows = raw.shape[0]
    layout = q.compute_slot_layout(qt, rows, in_dim)
    slot = q.pack_planar_batch(raw[None], qt, rows, in_dim, layout)[0]
    q.verify_slot(slot, raw, qt, rows, in_dim, layout[1:], tag)


def test_packing(shards):
    rng = np.random.default_rng(1)
    for qt in (q.QT_IQ3_S, q.QT_IQ4_XS, q.QT_IQ4_NL):
        raw = rng.integers(0, 256, (64, q.q4_ggml_row_bytes(qt, 2048)), dtype=np.uint8)
        check_pack(qt, raw, 2048, f"random {q.QTYPE_NAMES[qt]}")
    if shards:
        mm = np.memmap(shards[0]["path"], dtype=np.uint8, mode="r")
        for name in ("blk.0.ffn_gate_exps.weight", "blk.24.ffn_up_exps.weight"):
            qt, raw = expert_rows(shards[0], mm, name, q.Q4_INTER)
            check_pack(qt, raw, q.Q4_N_EMBD, name)
    print("ok: planar packing of IQ3_S / IQ4_XS / IQ4_NL round-trips")


# --- independent dequant references -----------------------------------------
IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def ref_iq4_nl(raw):
    out = []
    for b in raw.reshape(-1, 18):
        d = np.float32(np.frombuffer(b[:2].tobytes(), "<f2")[0])
        out.append(d * IQ4[np.concatenate([b[2:] & 15, b[2:] >> 4])])
    return np.concatenate(out)


def ref_iq4_xs(raw):
    out = []
    for b in raw.reshape(-1, 136):
        d = np.float32(np.frombuffer(b[:2].tobytes(), "<f2")[0])
        _, sh, *sl = struct.unpack("<HH4B", b[:8].tobytes())
        for s in range(8):
            ls = ((sl[s // 2] >> (4 * (s % 2))) & 15) | (((sh >> (2 * s)) & 3) << 4)
            qs = b[8 + 16 * s : 24 + 16 * s]
            out.append(d * np.float32(ls - 32) * IQ4[np.concatenate([qs & 15, qs >> 4])])
    return np.concatenate(out)


def build_dequant(tmp):
    (tmp / "shim.cpp").write_text(
        '#include "iq_host_dequant.hpp"\n'
        + "".join(
            f'extern "C" void {t}(const uint8_t *b, int n, int64_t r, float *o) {{ leanlab::dequant_{t}_row(b, n, r, o); }}\n'
            for t in ("iq4_nl", "iq3_s", "iq4_xs")
        )
    )
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", f"-I{ROOT / 'src'}",
                    str(tmp / "shim.cpp"), "-o", str(tmp / "shim.so")], check=True)
    lib = ctypes.CDLL(str(tmp / "shim.so"))
    for t in ("iq4_nl", "iq3_s", "iq4_xs"):
        getattr(lib, t).argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p]
    return lib


def cpp_row(fn, raw, n, row=0):
    """raw: (rows, row_bytes). Placed at an odd address to exercise unaligned reads."""
    buf = np.empty(raw.size + 1, np.uint8)
    buf[1:] = raw.ravel()
    out = np.empty(n, np.float32)
    fn(buf.ctypes.data + 1, n, row, out.ctypes.data)
    return out


def test_dequant(tmp, shards):
    lib = build_dequant(tmp)
    cases = [(q.QT_IQ4_NL, lib.iq4_nl, ref_iq4_nl, 18), (q.QT_IQ4_XS, lib.iq4_xs, ref_iq4_xs, 136)]
    try:
        from gguf.quants import IQ3_S
        IQ3_S.init_grid()
        cases.append((q.QT_IQ3_S, lib.iq3_s, lambda r: IQ3_S.dequantize_blocks(r.reshape(-1, 110).copy()).ravel(), 110))
    except ImportError:
        skip("gguf package missing: IQ3_S dequant not compared")

    rng = np.random.default_rng(0)
    for qt, fn, ref, bb in cases:
        n = 2048
        raw = rng.integers(0, 256, (4, q.q4_ggml_row_bytes(qt, n)), dtype=np.uint8)
        d = rng.uniform(-2, 2, raw.size // bb).astype("<f2")
        d[:3] = [0.0, 2.0**-24, -(2.0**-15)]  # zero and subnormal scales
        raw.reshape(-1, bb)[:, :2] = d.view(np.uint8).reshape(-1, 2)
        for r in range(4):
            assert np.array_equal(cpp_row(fn, raw, n, r), ref(raw[r])), f"random {q.QTYPE_NAMES[qt]} row {r}"
    print(f"ok: random blocks match reference ({', '.join(q.QTYPE_NAMES[c[0]] for c in cases)})")

    if not shards:
        return
    by_qt = {c[0]: c for c in cases}
    real = [(0, "token_embd.weight", (0, 1, 1000, 151643, q.Q4_VOCAB - 1)),
            (1, "per_layer_token_embd.weight", (0, 1, 10000019, 77777777, 160003085)),
            (0, "blk.0.ffn_gate_exps.weight", (0, 1, 511, 131071)),
            (0, "blk.24.ffn_up_exps.weight", (0, 1, 511, 131071))]
    mms = [np.memmap(s["path"], dtype=np.uint8, mode="r") for s in shards]
    for si, name, rows in real:
        t = next(t for t in shards[si]["tensors"] if t["name"] == name)
        if t["qtype"] not in by_qt:
            continue
        _, fn, ref, _ = by_qt[t["qtype"]]
        n = t["dims"][0]
        rb = q.q4_ggml_row_bytes(t["qtype"], n)
        for r in rows:
            off = shards[si]["data_off"] + t["offset"] + r * rb
            raw = np.array(mms[si][off : off + rb])[None]
            got = cpp_row(fn, raw, n)
            assert np.isfinite(got).all() and np.array_equal(got, ref(raw[0])), f"{name} row {r}"
            if t["qtype"] == q.QT_IQ4_NL:
                assert got.any(), f"{name} row {r} is all zero"
        print(f"ok: real rows of {name} ({q.QTYPE_NAMES[t['qtype']]}) match reference")


def main():
    shards = load_shards()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        if shards:
            test_headers(shards)
        test_layouts()
        test_cpp_constants(tmp)
        test_packing(shards)
        test_dequant(tmp, shards)
    print(f"PASSED with {len(SKIPPED)} SKIPPED" if SKIPPED else "ALL PASSED")


if __name__ == "__main__":
    main()

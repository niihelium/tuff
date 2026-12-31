#!/usr/bin/env python3
"""
q4pack.py — One-time packer for Qwen4-35B-A3B GSQ-RCO Q3_K + ngram-Q8_0 into leanlab .q4p ABI.

Strictly matches /home/nii/workspace/transcendence/leanlab/src/pack_format.h:
  - dense.q4p        (DenseHeader + TensorDesc[] + 128B-aligned native dense tensors)
  - experts_gpu.q4p  (ExpertsGPUHeader + 128B-aligned planar SoA interleaved GU + DN per expert)
  - experts_cpu.q4p  (ExpertsCPUHeader + 64B-aligned raw GGML [gate | up | down] per expert)
  - tokenizer/       (copied from existing pack-trunk40 tokenizer metadata)

Never modifies original GGUF files. Never writes large outputs to `/`.
"""

import argparse
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants matching leanlab/src/pack_format.h verbatim
# ---------------------------------------------------------------------------
Q4_N_LAYERS = 40
Q4_MTP_LAYER = 40
Q4_TOTAL_LAYERS = 41
Q4_N_EMBD = 2048
Q4_N_EXPERTS = 256
Q4_INTER = 512
Q4_VOCAB = 248320

QT_F32 = 0
QT_F16 = 1
QT_Q4_0 = 2
QT_Q8_0 = 8
QT_Q2_K = 10
QT_Q3_K = 11
QT_Q4_K = 12
QT_Q5_K = 13
QT_Q6_K = 14
QT_IQ4_NL = 20
QT_IQ3_S = 21
QT_IQ4_XS = 23
QT_BF16 = 30
QT_Q2_0 = 42

QTYPE_NAMES = {
    QT_F32: "F32",
    QT_F16: "F16",
    QT_Q4_0: "Q4_0",
    QT_Q8_0: "Q8_0",
    QT_Q2_K: "Q2_K",
    QT_Q3_K: "Q3_K",
    QT_Q4_K: "Q4_K",
    QT_Q5_K: "Q5_K",
    QT_Q6_K: "Q6_K",
    QT_IQ4_NL: "IQ4_NL",
    QT_IQ3_S: "IQ3_S",
    QT_IQ4_XS: "IQ4_XS",
    QT_BF16: "BF16",
    QT_Q2_0: "Q2_0",
}

Q4P_MAGIC_DENSE = 0x503451534E444C4C  # "LLDNSQ4P"
Q4P_MAGIC_EXPG = 0x5034514750584C4C   # "LLXPGQ4P"
Q4P_MAGIC_EXPC = 0x5034514350584C4C   # "LLXPCQ4P"
Q4P_VERSION = 1
Q4P_ALIGN = 128
CPU_ALIGN = 64

# Struct formats matching C++ ABI (verified against g++ sizeof/offsetof)
TENSOR_DESC_FMT = "<64sQQII4I"
DENSE_HDR_FMT = "<QIIQQ8Q16Q16QQIIQII64s"
LAYER_EXP_GPU_FMT = "<4I4Q4I4I"
EXPERTS_GPU_HDR_PREFIX_FMT = "<Q4I"
LAYER_EXP_CPU_FMT = "<4I5Q"
EXPERTS_CPU_HDR_PREFIX_FMT = "<Q4I"

TENSOR_DESC_SIZE = struct.calcsize(TENSOR_DESC_FMT)
DENSE_HDR_SIZE = struct.calcsize(DENSE_HDR_FMT)
LAYER_EXP_GPU_SIZE = struct.calcsize(LAYER_EXP_GPU_FMT)
EXPERTS_GPU_HDR_SIZE = struct.calcsize(EXPERTS_GPU_HDR_PREFIX_FMT) + Q4_TOTAL_LAYERS * LAYER_EXP_GPU_SIZE
LAYER_EXP_CPU_SIZE = struct.calcsize(LAYER_EXP_CPU_FMT)
EXPERTS_CPU_HDR_SIZE = struct.calcsize(EXPERTS_CPU_HDR_PREFIX_FMT) + Q4_TOTAL_LAYERS * LAYER_EXP_CPU_SIZE

assert TENSOR_DESC_SIZE == 104, TENSOR_DESC_SIZE
assert DENSE_HDR_SIZE == 448, DENSE_HDR_SIZE
assert LAYER_EXP_GPU_SIZE == 80, LAYER_EXP_GPU_SIZE
assert EXPERTS_GPU_HDR_SIZE == 3304, EXPERTS_GPU_HDR_SIZE
assert LAYER_EXP_CPU_SIZE == 56, LAYER_EXP_CPU_SIZE
assert EXPERTS_CPU_HDR_SIZE == 2320, EXPERTS_CPU_HDR_SIZE

GGUF_SCALAR_FMTS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

DEFAULT_SHARD1 = "/run/media/nii/pohjola/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf"
DEFAULT_SHARD2 = "/run/media/nii/pohjola/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
DEFAULT_TOK_SRC = "/run/media/nii/pohjola/tmp_strata_qwen4_q3k/pack-trunk40/tokenizer"
DEFAULT_OUT_DIR = "/run/media/nii/pohjola/leanlab_qwen4_q3k"


def align_up(x: int, a: int = Q4P_ALIGN) -> int:
    return (x + (a - 1)) & ~(a - 1)


def q4_ggml_row_bytes(qt: int, n: int) -> int:
    if qt == QT_F32:
        return n * 4
    if qt in (QT_F16, QT_BF16):
        return n * 2
    if qt == QT_Q4_0:
        assert n % 32 == 0
        return (n // 32) * 18
    if qt == QT_Q8_0:
        assert n % 32 == 0
        return (n // 32) * 34
    if qt == QT_Q2_0:
        assert n % 64 == 0
        return (n // 64) * 18
    if qt == QT_Q2_K:
        assert n % 256 == 0
        return (n // 256) * 84
    if qt == QT_Q3_K:
        assert n % 256 == 0
        return (n // 256) * 110
    if qt == QT_Q4_K:
        assert n % 256 == 0
        return (n // 256) * 144
    if qt == QT_Q5_K:
        assert n % 256 == 0
        return (n // 256) * 176
    if qt == QT_Q6_K:
        assert n % 256 == 0
        return (n // 256) * 210
    if qt == QT_IQ4_NL:
        assert n % 32 == 0
        return (n // 32) * 18
    if qt == QT_IQ3_S:
        assert n % 256 == 0
        return (n // 256) * 110
    if qt == QT_IQ4_XS:
        assert n % 256 == 0
        return (n // 256) * 136
    raise ValueError(f"Unsupported qtype {qt}")


def tensor_nbytes(qt: int, dims: List[int]) -> int:
    row_b = q4_ggml_row_bytes(qt, dims[0])
    rows = 1
    for d in dims[1:]:
        rows *= d
    return row_b * rows


# ---------------------------------------------------------------------------
# Minimal GGUF v3 metadata reader (never loads tensor payload)
# ---------------------------------------------------------------------------
def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_gguf_val(f, vt: int, keep: bool = True):
    if vt == 8:
        return _read_gguf_str(f)
    if vt == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        if keep and cnt <= 64 and et in GGUF_SCALAR_FMTS:
            fmt = GGUF_SCALAR_FMTS[et]
            sz = struct.calcsize(fmt)
            data = f.read(cnt * sz)
            return list(struct.unpack(f"<{cnt}{fmt[1:]}", data))
        if keep and cnt <= 64 and et == 8:
            return [_read_gguf_str(f) for _ in range(cnt)]
        if et in GGUF_SCALAR_FMTS:
            f.seek(cnt * struct.calcsize(GGUF_SCALAR_FMTS[et]), 1)
            return None
        for _ in range(cnt):
            _read_gguf_val(f, et, False)
        return None
    fmt = GGUF_SCALAR_FMTS[vt]
    b = f.read(struct.calcsize(fmt))
    return struct.unpack(fmt, b)[0]


def parse_gguf(path: str) -> Dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: bad magic {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"{path}: expected GGUF v3, got v{ver}")
        kv = {}
        for _ in range(n_kv):
            k = _read_gguf_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = _read_gguf_val(f, vt, keep=True)
            if v is not None:
                kv[k] = v
        tensors = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            qtype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "qtype": qtype, "offset": offset})
        align = int(kv.get("general.alignment", 32))
        data_off = align_up(f.tell(), align)
    file_size = os.path.getsize(path)
    return {"path": path, "ver": ver, "align": align, "data_off": data_off, "kv": kv, "tensors": tensors, "file_size": file_size}


# ---------------------------------------------------------------------------
# Planar GPU expert layout descriptor & vectorized packers
# ---------------------------------------------------------------------------
def compute_slot_layout(qtype: int, rows: int, in_dim: int) -> Tuple[int, int, int, int, int]:
    """Returns (slot_bytes, qs_off, hm_off, sc_off, d_off), all 128B-aligned."""
    if qtype == QT_Q3_K:
        n_sb = in_dim // 256
        qs_off = 0
        hm_off = align_up(qs_off + rows * n_sb * 64, Q4P_ALIGN)
        sc_off = align_up(hm_off + rows * n_sb * 32, Q4P_ALIGN)
        d_off = align_up(sc_off + rows * n_sb * 16, Q4P_ALIGN)
        slot_bytes = align_up(d_off + rows * n_sb * 2, Q4P_ALIGN)
        return slot_bytes, qs_off, hm_off, sc_off, d_off
    if qtype == QT_Q2_K:
        n_sb = in_dim // 256
        qs_off = 0
        hm_off = 0
        sc_off = align_up(qs_off + rows * n_sb * 64, Q4P_ALIGN)
        d_off = align_up(sc_off + rows * n_sb * 16, Q4P_ALIGN)
        slot_bytes = align_up(d_off + rows * n_sb * 4, Q4P_ALIGN)
        return slot_bytes, qs_off, hm_off, sc_off, d_off
    if qtype == QT_IQ3_S:
        n_sb = in_dim // 256
        qs_off = 0
        hm_off = align_up(qs_off + rows * n_sb * 64, Q4P_ALIGN)  # qh
        signs_off = iq3s_signs_off(hm_off, rows, n_sb)
        sc_off = align_up(signs_off + rows * n_sb * 32, Q4P_ALIGN)
        d_off = align_up(sc_off + rows * n_sb * 8, Q4P_ALIGN)
        slot_bytes = align_up(d_off + rows * n_sb * 2, Q4P_ALIGN)
        return slot_bytes, qs_off, hm_off, sc_off, d_off
    if qtype == QT_IQ4_XS:
        n_sb = in_dim // 256
        qs_off = 0
        hm_off = 0
        sc_off = align_up(qs_off + rows * n_sb * 128, Q4P_ALIGN)
        d_off = align_up(sc_off + rows * n_sb * 8, Q4P_ALIGN)
        slot_bytes = align_up(d_off + rows * n_sb * 2, Q4P_ALIGN)
        return slot_bytes, qs_off, hm_off, sc_off, d_off
    if qtype == QT_IQ4_NL:
        n_blk = in_dim // 32
        d_off = align_up(rows * n_blk * 16, Q4P_ALIGN)
        slot_bytes = align_up(d_off + rows * n_blk * 2, Q4P_ALIGN)
        return slot_bytes, 0, 0, 0, d_off
    if qtype == QT_Q2_0:
        n_blk = in_dim // 64
        qs_off = 0
        hm_off = 0
        sc_off = 0
        d_off = align_up(qs_off + rows * n_blk * 16, Q4P_ALIGN)
        slot_bytes = align_up(d_off + rows * n_blk * 2, Q4P_ALIGN)
        return slot_bytes, qs_off, hm_off, sc_off, d_off
    if qtype in (QT_Q4_K, QT_Q5_K):
        raw_row = q4_ggml_row_bytes(qtype, in_dim)
        row_stride = align_up(raw_row, 16)
        slot_bytes = align_up(rows * row_stride, Q4P_ALIGN)
        return slot_bytes, 0, 0, 0, 0
    raise ValueError(f"Unsupported expert qtype {qtype}")


def iq3s_signs_off(hm_off: int, rows: int, n_sb: int) -> int:
    """IQ3_S has five planes but the desc has four offsets: signs follow qh."""
    return align_up(hm_off + rows * n_sb * 8, Q4P_ALIGN)


def iq3s_unpack_scales_vec(sc4: np.ndarray) -> np.ndarray:
    """(..., 4) uint8 -> (..., 8) int8 multipliers 1 + 2*nibble, low nibble first (one per 32 elems)."""
    nib = np.stack([sc4 & 0x0F, sc4 >> 4], axis=-1).reshape(*sc4.shape[:-1], 8)
    return (1 + 2 * nib).astype(np.int8)


def iq4xs_unpack_scales_vec(hdr: np.ndarray) -> np.ndarray:
    """(..., 6) uint8 [scales_h u16 | scales_l[4]] -> (..., 8) int8 ls - 32 (one per 32 elems)."""
    h = hdr[..., 0].astype(np.uint16) | (hdr[..., 1].astype(np.uint16) << 8)
    lo = hdr[..., 2:6]
    lo = np.stack([lo & 0x0F, lo >> 4], axis=-1).reshape(*lo.shape[:-1], 8)
    hi = (h[..., None] >> (2 * np.arange(8, dtype=np.uint16))) & 3
    return ((lo | (hi << 4)).astype(np.int16) - 32).astype(np.int8)


def q3k_unpack_scales_vec(sc12: np.ndarray) -> np.ndarray:
    """
    Vectorized exact match of d_q3k_unpack_scales(sc12) - 32.
    Input:  sc12 uint8 array of shape (..., 12)
    Output: int8 array of shape (..., 16) in [-32, 31]
    """
    s0 = sc12[..., 0:4]
    s1 = sc12[..., 4:8]
    s2 = sc12[..., 8:12]
    out0 = (s0 & 0x0F) | (((s2 >> 0) & 0x03) << 4)
    out1 = (s1 & 0x0F) | (((s2 >> 2) & 0x03) << 4)
    out2 = ((s0 >> 4) & 0x0F) | (((s2 >> 4) & 0x03) << 4)
    out3 = ((s1 >> 4) & 0x0F) | (((s2 >> 6) & 0x03) << 4)
    unpacked_u8 = np.concatenate([out0, out1, out2, out3], axis=-1)
    return (unpacked_u8.astype(np.int16) - 32).astype(np.int8)


def q3k_unpack_scales_scalar_ref(sc12: bytes) -> List[int]:
    """Literal port of d_q3k_unpack_scales in runtime/src/qwen4_gpu.cu minus 32."""
    kmask1 = 0x03030303
    kmask2 = 0x0F0F0F0F
    a0 = sc12[0] | (sc12[1] << 8) | (sc12[2] << 16) | (sc12[3] << 24)
    a1 = sc12[4] | (sc12[5] << 8) | (sc12[6] << 16) | (sc12[7] << 24)
    a2 = sc12[8] | (sc12[9] << 8) | (sc12[10] << 16) | (sc12[11] << 24)
    tmp = a2
    o2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
    o3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
    o0 = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
    o1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
    raw = struct.pack("<4I", o0, o1, o2, o3)
    return [b - 32 for b in raw]


def pack_planar_batch(src: np.ndarray, qtype: int, rows: int, in_dim: int, layout: Tuple[int, int, int, int, int]) -> np.ndarray:
    """
    src: uint8 array of shape (E, rows, raw_row_bytes)
    Returns uint8 array of shape (E, slot_bytes)
    """
    slot_bytes, qs_off, hm_off, sc_off, d_off = layout
    e_cnt = src.shape[0]
    out = np.zeros((e_cnt, slot_bytes), dtype=np.uint8)

    if qtype == QT_Q3_K:
        n_sb = in_dim // 256
        blk = src.reshape(e_cnt, rows, n_sb, 110)
        hm = blk[..., 0:32]
        qs = blk[..., 32:96]
        sc12 = blk[..., 96:108]
        d = blk[..., 108:110]
        sc_i8 = q3k_unpack_scales_vec(sc12).view(np.uint8)

        n_qs = rows * n_sb * 64
        n_hm = rows * n_sb * 32
        n_sc = rows * n_sb * 16
        n_d = rows * n_sb * 2
        out[:, qs_off : qs_off + n_qs] = qs.reshape(e_cnt, n_qs)
        out[:, hm_off : hm_off + n_hm] = hm.reshape(e_cnt, n_hm)
        out[:, sc_off : sc_off + n_sc] = sc_i8.reshape(e_cnt, n_sc)
        out[:, d_off : d_off + n_d] = d.reshape(e_cnt, n_d)
        return out

    if qtype == QT_Q2_K:
        n_sb = in_dim // 256
        blk = src.reshape(e_cnt, rows, n_sb, 84)
        sc = blk[..., 0:16]
        qs = blk[..., 16:80]
        dd = blk[..., 80:84]  # interleaved [d, dmin] fp16 pairs

        n_qs = rows * n_sb * 64
        n_sc = rows * n_sb * 16
        n_dd = rows * n_sb * 4
        out[:, qs_off : qs_off + n_qs] = qs.reshape(e_cnt, n_qs)
        out[:, sc_off : sc_off + n_sc] = sc.reshape(e_cnt, n_sc)
        out[:, d_off : d_off + n_dd] = dd.reshape(e_cnt, n_dd)
        return out

    if qtype == QT_IQ3_S:
        n_sb = in_dim // 256
        blk = src.reshape(e_cnt, rows, n_sb, 110)  # d[2] qs[64] qh[8] signs[32] scales[4]
        for off, plane in (
            (qs_off, blk[..., 2:66]),
            (hm_off, blk[..., 66:74]),
            (iq3s_signs_off(hm_off, rows, n_sb), blk[..., 74:106]),
            (sc_off, iq3s_unpack_scales_vec(blk[..., 106:110]).view(np.uint8)),
            (d_off, blk[..., 0:2]),
        ):
            flat = plane.reshape(e_cnt, -1)
            out[:, off : off + flat.shape[1]] = flat
        return out

    if qtype == QT_IQ4_XS:
        n_sb = in_dim // 256
        blk = src.reshape(e_cnt, rows, n_sb, 136)  # d[2] scales_h[2] scales_l[4] qs[128]
        for off, plane in (
            (qs_off, blk[..., 8:136]),
            (sc_off, iq4xs_unpack_scales_vec(blk[..., 2:8]).view(np.uint8)),
            (d_off, blk[..., 0:2]),
        ):
            flat = plane.reshape(e_cnt, -1)
            out[:, off : off + flat.shape[1]] = flat
        return out

    if qtype == QT_IQ4_NL:
        blk = src.reshape(e_cnt, rows, in_dim // 32, 18)
        for off, plane in ((qs_off, blk[..., 2:18]), (d_off, blk[..., 0:2])):
            flat = plane.reshape(e_cnt, -1)
            out[:, off : off + flat.shape[1]] = flat
        return out

    if qtype == QT_Q2_0:
        n_blk = in_dim // 64
        blk = src.reshape(e_cnt, rows, n_blk, 18)
        d = blk[..., 0:2]
        qs = blk[..., 2:18]

        n_qs = rows * n_blk * 16
        n_d = rows * n_blk * 2
        out[:, qs_off : qs_off + n_qs] = qs.reshape(e_cnt, n_qs)
        out[:, d_off : d_off + n_d] = d.reshape(e_cnt, n_d)
        return out

    if qtype in (QT_Q4_K, QT_Q5_K):
        raw_row = src.shape[2]
        row_stride = align_up(raw_row, 16)
        dst = out[:, : rows * row_stride].reshape(e_cnt, rows, row_stride)
        dst[:, :, :raw_row] = src
        return out

    raise ValueError(f"Unsupported expert qtype {qtype}")


# ---------------------------------------------------------------------------
# Packers for dense.q4p, experts_cpu.q4p, experts_gpu.q4p
# ---------------------------------------------------------------------------
def pack_dense(s1: Dict, s2: Dict, out_path: Path) -> Tuple[int, List[Dict]]:
    t0 = time.perf_counter()
    kv = s1["kv"]
    ple_mult = list(kv.get("qwen4exp.ple.layer_multipliers", []))
    ple_offs = list(kv.get("qwen4exp.ple.head_offsets", []))
    ple_vocs = list(kv.get("qwen4exp.ple.head_vocab_sizes", []))
    assert len(ple_mult) <= 8, f"ple_multipliers len={len(ple_mult)}"
    assert len(ple_offs) == 16, f"ple_head_offsets len={len(ple_offs)}"
    assert len(ple_vocs) == 16, f"ple_head_vocab_sizes len={len(ple_vocs)}"
    ple_mult_8 = (ple_mult + [0] * 8)[:8]

    tok_embd = None
    dense_tensors = []
    for t in s1["tensors"]:
        name = t["name"]
        if "_exps." in name:
            continue
        if name == "token_embd.weight":
            tok_embd = t
            continue
        if name == "per_layer_token_embd.weight":
            continue
        dense_tensors.append(t)

    assert tok_embd is not None, "token_embd.weight missing from shard 1"
    tok_embd_gguf_off = s1["data_off"] + tok_embd["offset"]
    tok_embd_qtype = tok_embd["qtype"]

    ple_embd = next((t for t in s2["tensors"] if t["name"] == "per_layer_token_embd.weight"), None)
    assert ple_embd is not None, "per_layer_token_embd.weight missing from shard 2"
    ple_embd_gguf_off = s2["data_off"] + ple_embd["offset"]
    ple_embd_qtype = ple_embd["qtype"]
    # offsets only are recorded for these two, so reject unknown qtypes here
    tensor_nbytes(tok_embd_qtype, tok_embd["dims"])
    tensor_nbytes(ple_embd_qtype, ple_embd["dims"])

    n_tensors = len(dense_tensors)
    data_offset = align_up(DENSE_HDR_SIZE + n_tensors * TENSOR_DESC_SIZE, Q4P_ALIGN)

    descs = []
    payload_cursor = 0
    chunk_sz = 16 * 1024 * 1024

    with open(s1["path"], "rb") as fin, open(out_path, "wb") as fout:
        fout.seek(data_offset)
        for t in dense_tensors:
            name = t["name"]
            name_b = name.encode("utf-8")
            assert len(name_b) < 64, f"Tensor name too long: {name}"
            sz = tensor_nbytes(t["qtype"], t["dims"])
            rel_off = payload_cursor
            assert (rel_off % Q4P_ALIGN) == 0

            fin.seek(s1["data_off"] + t["offset"])
            rem = sz
            while rem > 0:
                buf = fin.read(min(chunk_sz, rem))
                if not buf:
                    raise EOFError(f"Unexpected EOF reading {name}")
                fout.write(buf)
                rem -= len(buf)

            padded_sz = align_up(sz, Q4P_ALIGN)
            if padded_sz > sz:
                fout.write(b"\x00" * (padded_sz - sz))
            payload_cursor += padded_sz

            dims4 = (t["dims"] + [1, 1, 1, 1])[:4]
            # Keep exact ndims and zero unused dims matching GGUF metadata
            dims4_z = (t["dims"] + [0, 0, 0, 0])[:4]
            descs.append({
                "name": name,
                "offset": rel_off,
                "size_bytes": sz,
                "qtype": t["qtype"],
                "ndims": len(t["dims"]),
                "dims": dims4_z,
                "gguf_off": s1["data_off"] + t["offset"],
            })

        total_bytes = data_offset + payload_cursor
        assert fout.tell() == total_bytes

        hdr = struct.pack(
            DENSE_HDR_FMT,
            Q4P_MAGIC_DENSE,
            Q4P_VERSION,
            n_tensors,
            data_offset,
            total_bytes,
            *ple_mult_8,
            *ple_offs,
            *ple_vocs,
            tok_embd_gguf_off,
            tok_embd_qtype,
            0,
            ple_embd_gguf_off,
            ple_embd_qtype,
            0,
            b"\x00" * 64,
        )
        fout.seek(0)
        fout.write(hdr)
        for d in descs:
            fout.write(struct.pack(
                TENSOR_DESC_FMT,
                d["name"].encode("utf-8"),
                d["offset"],
                d["size_bytes"],
                d["qtype"],
                d["ndims"],
                *d["dims"],
            ))
        pad_hdr = data_offset - (DENSE_HDR_SIZE + n_tensors * TENSOR_DESC_SIZE)
        if pad_hdr > 0:
            fout.write(b"\x00" * pad_hdr)

    dt = time.perf_counter() - t0
    print(f"[dense.q4p] {n_tensors} tensors, data_off={data_offset}, total={total_bytes:,} B ({total_bytes/(1<<20):.2f} MiB) in {dt:.2f}s")
    print(f"  tok_embd_gguf_off={tok_embd_gguf_off} ({QTYPE_NAMES.get(tok_embd_qtype, tok_embd_qtype)})")
    print(f"  ple_embd_gguf_off={ple_embd_gguf_off} ({QTYPE_NAMES.get(ple_embd_qtype, ple_embd_qtype)})")
    return total_bytes, descs


def collect_expert_map(s1: Dict) -> List[Dict]:
    by_layer: Dict[int, Dict[str, Dict]] = {}
    for t in s1["tensors"]:
        name = t["name"]
        if "_exps." not in name:
            continue
        parts = name.split(".")
        il = int(parts[1])
        kind = parts[2]
        by_layer.setdefault(il, {})[kind] = t

    assert len(by_layer) == Q4_TOTAL_LAYERS, f"Expected {Q4_TOTAL_LAYERS} layers, got {len(by_layer)}"
    layers = []
    for il in range(Q4_TOTAL_LAYERS):
        d = by_layer[il]
        g, u, dn = d["ffn_gate_exps"], d["ffn_up_exps"], d["ffn_down_exps"]
        assert g["dims"] == [Q4_N_EMBD, Q4_INTER, Q4_N_EXPERTS], f"L{il} gate dims={g['dims']}"
        assert u["dims"] == [Q4_N_EMBD, Q4_INTER, Q4_N_EXPERTS], f"L{il} up dims={u['dims']}"
        assert dn["dims"] == [Q4_INTER, Q4_N_EMBD, Q4_N_EXPERTS], f"L{il} down dims={dn['dims']}"
        if g["qtype"] != u["qtype"]:
            raise AssertionError(f"L{il}: gate_qtype={g['qtype']} != up_qtype={u['qtype']}")
        layers.append({"layer_id": il, "gate": g, "up": u, "down": dn})
    return layers


def pack_experts_cpu(s1_mm: np.memmap, data_off: int, layers: List[Dict], out_path: Path) -> Tuple[int, List[Tuple]]:
    t0 = time.perf_counter()
    cursor = align_up(EXPERTS_CPU_HDR_SIZE, CPU_ALIGN)
    descs = []

    with open(out_path, "wb") as fout:
        fout.seek(cursor)
        for info in layers:
            il = info["layer_id"]
            g, u, dn = info["gate"], info["up"], info["down"]
            g_qt, u_qt, d_qt = g["qtype"], u["qtype"], dn["qtype"]
            g_row_b = q4_ggml_row_bytes(g_qt, Q4_N_EMBD)
            u_row_b = q4_ggml_row_bytes(u_qt, Q4_N_EMBD)
            d_row_b = q4_ggml_row_bytes(d_qt, Q4_INTER)
            g_bytes = Q4_INTER * g_row_b
            u_bytes = Q4_INTER * u_row_b
            d_bytes = Q4_N_EMBD * d_row_b
            stride = align_up(g_bytes + u_bytes + d_bytes, CPU_ALIGN)
            file_off = cursor
            assert (file_off % CPU_ALIGN) == 0

            g_off = data_off + g["offset"]
            u_off = data_off + u["offset"]
            d_off = data_off + dn["offset"]
            g_arr = s1_mm[g_off : g_off + Q4_N_EXPERTS * g_bytes].reshape(Q4_N_EXPERTS, g_bytes)
            u_arr = s1_mm[u_off : u_off + Q4_N_EXPERTS * u_bytes].reshape(Q4_N_EXPERTS, u_bytes)
            d_arr = s1_mm[d_off : d_off + Q4_N_EXPERTS * d_bytes].reshape(Q4_N_EXPERTS, d_bytes)

            chunk = 64
            for e0 in range(0, Q4_N_EXPERTS, chunk):
                e1 = min(e0 + chunk, Q4_N_EXPERTS)
                buf = np.zeros((e1 - e0, stride), dtype=np.uint8)
                buf[:, :g_bytes] = g_arr[e0:e1]
                buf[:, g_bytes : g_bytes + u_bytes] = u_arr[e0:e1]
                buf[:, g_bytes + u_bytes : g_bytes + u_bytes + d_bytes] = d_arr[e0:e1]
                fout.write(buf.tobytes())

            cursor += Q4_N_EXPERTS * stride
            descs.append((il, g_qt, u_qt, d_qt, file_off, g_bytes, u_bytes, d_bytes, stride))

        total_bytes = cursor
        assert fout.tell() == total_bytes

        fout.seek(0)
        fout.write(struct.pack(EXPERTS_CPU_HDR_PREFIX_FMT, Q4P_MAGIC_EXPC, Q4P_VERSION, Q4_TOTAL_LAYERS, Q4_N_EXPERTS, 0))
        for row in descs:
            fout.write(struct.pack(LAYER_EXP_CPU_FMT, *row))
        pad = align_up(EXPERTS_CPU_HDR_SIZE, CPU_ALIGN) - EXPERTS_CPU_HDR_SIZE
        if pad > 0:
            fout.write(b"\x00" * pad)

    dt = time.perf_counter() - t0
    print(f"[experts_cpu.q4p] 41 layers x 256 experts, total={total_bytes:,} B ({total_bytes/(1<<30):.3f} GiB) in {dt:.2f}s")
    return total_bytes, descs


def pack_experts_gpu(s1_mm: np.memmap, data_off: int, layers: List[Dict], out_path: Path) -> Tuple[int, List[Tuple]]:
    t0 = time.perf_counter()
    cursor = align_up(EXPERTS_GPU_HDR_SIZE, Q4P_ALIGN)
    descs = []

    with open(out_path, "wb") as fout:
        fout.seek(cursor)
        for info in layers:
            il = info["layer_id"]
            g, u, dn = info["gate"], info["up"], info["down"]
            gu_qt, dn_qt = g["qtype"], dn["qtype"]
            assert gu_qt == u["qtype"]

            gu_row_b = q4_ggml_row_bytes(gu_qt, Q4_N_EMBD)
            dn_row_b = q4_ggml_row_bytes(dn_qt, Q4_INTER)
            gu_layout = compute_slot_layout(gu_qt, 2 * Q4_INTER, Q4_N_EMBD)
            dn_layout = compute_slot_layout(dn_qt, Q4_N_EMBD, Q4_INTER)
            gu_slot_bytes = gu_layout[0]
            dn_slot_bytes = dn_layout[0]
            slot_bytes = gu_slot_bytes + dn_slot_bytes
            assert (slot_bytes % Q4P_ALIGN) == 0

            file_off = cursor
            assert (file_off % Q4P_ALIGN) == 0

            g_off = data_off + g["offset"]
            u_off = data_off + u["offset"]
            d_off = data_off + dn["offset"]
            g_arr = s1_mm[g_off : g_off + Q4_N_EXPERTS * Q4_INTER * gu_row_b].reshape(Q4_N_EXPERTS, Q4_INTER, gu_row_b)
            u_arr = s1_mm[u_off : u_off + Q4_N_EXPERTS * Q4_INTER * gu_row_b].reshape(Q4_N_EXPERTS, Q4_INTER, gu_row_b)
            d_arr = s1_mm[d_off : d_off + Q4_N_EXPERTS * Q4_N_EMBD * dn_row_b].reshape(Q4_N_EXPERTS, Q4_N_EMBD, dn_row_b)

            chunk = 64
            for e0 in range(0, Q4_N_EXPERTS, chunk):
                e1 = min(e0 + chunk, Q4_N_EXPERTS)
                ec = e1 - e0
                gu_interleaved = np.empty((ec, 2 * Q4_INTER, gu_row_b), dtype=np.uint8)
                gu_interleaved[:, 0::2, :] = g_arr[e0:e1]
                gu_interleaved[:, 1::2, :] = u_arr[e0:e1]
                gu_packed = pack_planar_batch(gu_interleaved, gu_qt, 2 * Q4_INTER, Q4_N_EMBD, gu_layout)
                dn_packed = pack_planar_batch(d_arr[e0:e1], dn_qt, Q4_N_EMBD, Q4_INTER, dn_layout)

                combined = np.empty((ec, slot_bytes), dtype=np.uint8)
                combined[:, :gu_slot_bytes] = gu_packed
                combined[:, gu_slot_bytes:] = dn_packed
                fout.write(combined.tobytes())

            cursor += Q4_N_EXPERTS * slot_bytes
            descs.append((
                il, gu_qt, gu_qt, dn_qt,
                file_off, gu_slot_bytes, dn_slot_bytes, slot_bytes,
                gu_layout[1], gu_layout[2], gu_layout[3], gu_layout[4],
                dn_layout[1], dn_layout[2], dn_layout[3], dn_layout[4],
            ))

        total_bytes = cursor
        assert fout.tell() == total_bytes

        fout.seek(0)
        fout.write(struct.pack(EXPERTS_GPU_HDR_PREFIX_FMT, Q4P_MAGIC_EXPG, Q4P_VERSION, Q4_TOTAL_LAYERS, Q4_N_EXPERTS, 0))
        for row in descs:
            fout.write(struct.pack(LAYER_EXP_GPU_FMT, *row))
        pad = align_up(EXPERTS_GPU_HDR_SIZE, Q4P_ALIGN) - EXPERTS_GPU_HDR_SIZE
        if pad > 0:
            fout.write(b"\x00" * pad)

    dt = time.perf_counter() - t0
    avg_slot_mib = (sum(r[7] for r in descs) / len(descs)) / (1024 * 1024)
    print(f"[experts_gpu.q4p] 41 layers x 256 experts, total={total_bytes:,} B ({total_bytes/(1<<30):.3f} GiB), avg slot={avg_slot_mib:.3f} MiB in {dt:.2f}s")
    return total_bytes, descs


# ---------------------------------------------------------------------------
# Round-trip verification against raw GGUF
# ---------------------------------------------------------------------------
def verify_slot(slot: np.ndarray, raw_rows: np.ndarray, qt: int, rows: int, in_dim: int, offs: Tuple[int, int, int, int], tag: str):
    qs_off, hm_off, sc_off, d_off = offs
    if qt == QT_Q3_K:
        n_sb = in_dim // 256
        raw_blk = raw_rows.reshape(rows, n_sb, 110)
        hm_got = slot[hm_off : hm_off + rows * n_sb * 32].reshape(rows, n_sb, 32)
        qs_got = slot[qs_off : qs_off + rows * n_sb * 64].reshape(rows, n_sb, 64)
        sc_got = slot[sc_off : sc_off + rows * n_sb * 16].view(np.int8).reshape(rows, n_sb, 16)
        d_got = slot[d_off : d_off + rows * n_sb * 2].reshape(rows, n_sb, 2)
        assert np.array_equal(hm_got, raw_blk[:, :, 0:32]), f"{tag} Q3_K hmask mismatch"
        assert np.array_equal(qs_got, raw_blk[:, :, 32:96]), f"{tag} Q3_K qs mismatch"
        assert np.array_equal(d_got, raw_blk[:, :, 108:110]), f"{tag} Q3_K d mismatch"
        # Verify against literal scalar d_q3k_unpack_scales - 32 on sampled rows
        for r in (0, 1, 2, rows // 2, rows - 2, rows - 1):
            for sb in range(n_sb):
                ref_sc = q3k_unpack_scales_scalar_ref(raw_blk[r, sb, 96:108].tobytes())
                assert sc_got[r, sb].tolist() == ref_sc, f"{tag} Q3_K scale mismatch at r={r} sb={sb}"
    elif qt == QT_Q2_K:
        n_sb = in_dim // 256
        raw_blk = raw_rows.reshape(rows, n_sb, 84)
        sc_got = slot[sc_off : sc_off + rows * n_sb * 16].reshape(rows, n_sb, 16)
        qs_got = slot[qs_off : qs_off + rows * n_sb * 64].reshape(rows, n_sb, 64)
        dd_got = slot[d_off : d_off + rows * n_sb * 4].reshape(rows, n_sb, 4)
        assert np.array_equal(sc_got, raw_blk[:, :, 0:16]), f"{tag} Q2_K sc mismatch"
        assert np.array_equal(qs_got, raw_blk[:, :, 16:80]), f"{tag} Q2_K qs mismatch"
        assert np.array_equal(dd_got, raw_blk[:, :, 80:84]), f"{tag} Q2_K d/dmin mismatch"
    elif qt == QT_Q2_0:
        n_blk = in_dim // 64
        raw_blk = raw_rows.reshape(rows, n_blk, 18)
        qs_got = slot[qs_off : qs_off + rows * n_blk * 16].reshape(rows, n_blk, 16)
        d_got = slot[d_off : d_off + rows * n_blk * 2].reshape(rows, n_blk, 2)
        assert np.array_equal(qs_got, raw_blk[:, :, 2:18]), f"{tag} Q2_0 qs mismatch"
        assert np.array_equal(d_got, raw_blk[:, :, 0:2]), f"{tag} Q2_0 d mismatch"
    elif qt == QT_IQ3_S:
        n_sb = in_dim // 256
        raw_blk = raw_rows.reshape(rows, n_sb, 110)
        signs_off = iq3s_signs_off(hm_off, rows, n_sb)
        for off, width, lo, tag2 in ((qs_off, 64, 2, "qs"), (hm_off, 8, 66, "qh"), (signs_off, 32, 74, "signs"), (d_off, 2, 0, "d")):
            got = slot[off : off + rows * n_sb * width].reshape(rows, n_sb, width)
            assert np.array_equal(got, raw_blk[:, :, lo : lo + width]), f"{tag} IQ3_S {tag2} mismatch"
        sc_got = slot[sc_off : sc_off + rows * n_sb * 8].view(np.int8).reshape(rows, n_sb, 8)
        for r in (0, 1, 2, rows // 2, rows - 2, rows - 1):
            for sb in range(n_sb):
                ref_sc = [1 + 2 * n for b in raw_blk[r, sb, 106:110].tolist() for n in (b & 15, b >> 4)]
                assert sc_got[r, sb].tolist() == ref_sc, f"{tag} IQ3_S scale mismatch at r={r} sb={sb}"
    elif qt == QT_IQ4_XS:
        n_sb = in_dim // 256
        raw_blk = raw_rows.reshape(rows, n_sb, 136)
        for off, width, lo, tag2 in ((qs_off, 128, 8, "qs"), (d_off, 2, 0, "d")):
            got = slot[off : off + rows * n_sb * width].reshape(rows, n_sb, width)
            assert np.array_equal(got, raw_blk[:, :, lo : lo + width]), f"{tag} IQ4_XS {tag2} mismatch"
        sc_got = slot[sc_off : sc_off + rows * n_sb * 8].view(np.int8).reshape(rows, n_sb, 8)
        for r in (0, 1, 2, rows // 2, rows - 2, rows - 1):
            for sb in range(n_sb):
                _, h, *lows = struct.unpack("<HH4B", raw_blk[r, sb, 0:8].tobytes())
                ref_sc = [(((lows[i // 2] >> (4 * (i % 2))) & 15) | (((h >> (2 * i)) & 3) << 4)) - 32 for i in range(8)]
                assert sc_got[r, sb].tolist() == ref_sc, f"{tag} IQ4_XS scale mismatch at r={r} sb={sb}"
    elif qt == QT_IQ4_NL:
        n_blk = in_dim // 32
        raw_blk = raw_rows.reshape(rows, n_blk, 18)
        qs_got = slot[qs_off : qs_off + rows * n_blk * 16].reshape(rows, n_blk, 16)
        d_got = slot[d_off : d_off + rows * n_blk * 2].reshape(rows, n_blk, 2)
        assert np.array_equal(qs_got, raw_blk[:, :, 2:18]), f"{tag} IQ4_NL qs mismatch"
        assert np.array_equal(d_got, raw_blk[:, :, 0:2]), f"{tag} IQ4_NL d mismatch"
    elif qt in (QT_Q4_K, QT_Q5_K):
        raw_row = q4_ggml_row_bytes(qt, in_dim)
        row_stride = align_up(raw_row, 16)
        got = slot[: rows * row_stride].reshape(rows, row_stride)[:, :raw_row]
        assert np.array_equal(got, raw_rows), f"{tag} {QTYPE_NAMES[qt]} mismatch"
    else:
        raise ValueError(f"Unknown qt {qt}")


def verify_bundle(s1: Dict, s2: Dict, out_dir: Path, layers: List[Dict]) -> None:
    t0 = time.perf_counter()
    s1_mm = np.memmap(s1["path"], dtype=np.uint8, mode="r")
    data_off = s1["data_off"]

    # 1. Verify dense.q4p
    dense_path = out_dir / "dense.q4p"
    with open(dense_path, "rb") as f:
        hdr = struct.unpack(DENSE_HDR_FMT, f.read(DENSE_HDR_SIZE))
        magic, ver, n_tensors, d_off, total_bytes = hdr[0:5]
        ple_mult = hdr[5:13]
        ple_offs = hdr[13:29]
        ple_vocs = hdr[29:45]
        tok_off, tok_qt, _, ple_off, ple_qt, _ = hdr[45:51]
        assert magic == Q4P_MAGIC_DENSE
        assert ver == Q4P_VERSION
        assert (d_off % Q4P_ALIGN) == 0
        assert total_bytes == dense_path.stat().st_size
        assert ple_mult[:3] == tuple(s1["kv"]["qwen4exp.ple.layer_multipliers"])
        assert ple_offs == tuple(s1["kv"]["qwen4exp.ple.head_offsets"])
        assert ple_vocs == tuple(s1["kv"]["qwen4exp.ple.head_vocab_sizes"])
        assert tok_off == s1["data_off"] + next(t["offset"] for t in s1["tensors"] if t["name"] == "token_embd.weight")
        assert ple_off == s2["data_off"] + s2["tensors"][0]["offset"]
        assert ple_qt == s2["tensors"][0]["qtype"]

        tmap = {}
        for _ in range(n_tensors):
            raw_n, off, sz, qt, nd, d0, d1, d2, d3 = struct.unpack(TENSOR_DESC_FMT, f.read(TENSOR_DESC_SIZE))
            name = raw_n.split(b"\x00", 1)[0].decode("utf-8")
            assert (off % Q4P_ALIGN) == 0
            assert d_off + off + sz <= total_bytes
            tmap[name] = (off, sz, qt, nd, (d0, d1, d2, d3))

        s1_tmap = {t["name"]: t for t in s1["tensors"]}
        check_names = [
            "output.weight",
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_attn_up.weight",
            "blk.1.ple_key.weight",
            "blk.1.ple_conv1d.weight",
            "blk.3.attn_q.weight",
            "blk.39.ffn_gate_inp.weight",
            "blk.40.attn_q.weight",
            "blk.40.nextn.eh_proj.weight",
            "blk.40.nextn.hc_head_down.weight",
        ]
        for cn in check_names:
            off, sz, qt, nd, _ = tmap[cn]
            st = s1_tmap[cn]
            assert qt == st["qtype"]
            assert nd == len(st["dims"])
            f.seek(d_off + off)
            got = f.read(sz)
            ref_start = data_off + st["offset"]
            ref = s1_mm[ref_start : ref_start + sz].tobytes()
            assert got == ref, f"dense mismatch on {cn}"

        # Confirm hc_* trunk layers remained native Q8_0 (no BF16 bloat)
        hc_q8_count = sum(1 for k, v in tmap.items() if k.startswith("blk.") and ".hc_" in k and "_norm" not in k and int(k.split(".")[1]) < 40 and v[2] == QT_Q8_0)
        hc_trunk_count = sum(1 for k in tmap if k.startswith("blk.") and ".hc_" in k and "_norm" not in k and int(k.split(".")[1]) < 40)
        assert hc_q8_count == hc_trunk_count == 160, f"hc Q8_0 check failed: {hc_q8_count}/{hc_trunk_count}"

    # 2. Verify experts_cpu.q4p
    cpu_path = out_dir / "experts_cpu.q4p"
    cpu_mm = np.memmap(cpu_path, dtype=np.uint8, mode="r")
    with open(cpu_path, "rb") as f:
        magic, ver, nl, ne, _ = struct.unpack(EXPERTS_CPU_HDR_PREFIX_FMT, f.read(struct.calcsize(EXPERTS_CPU_HDR_PREFIX_FMT)))
        assert (magic, ver, nl, ne) == (Q4P_MAGIC_EXPC, Q4P_VERSION, Q4_TOTAL_LAYERS, Q4_N_EXPERTS)
        cpu_descs = [struct.unpack(LAYER_EXP_CPU_FMT, f.read(LAYER_EXP_CPU_SIZE)) for _ in range(nl)]
    assert cpu_descs[-1][4] + Q4_N_EXPERTS * cpu_descs[-1][8] == cpu_path.stat().st_size

    # Sample layers covering every quant type (Q2_0, Q2_K, Q3_K, Q4_K, Q5_K)
    sample_layers = [0, 1, 2, 15, 37, 38, 39, 40]
    sample_experts = [0, 17, 128, 255]
    for il in sample_layers:
        lid, gqt, uqt, dqt, foff, gb, ub, db, stride = cpu_descs[il]
        assert lid == il and (foff % CPU_ALIGN) == 0 and (stride % CPU_ALIGN) == 0
        info = layers[il]
        for eid in sample_experts:
            base = foff + eid * stride
            g_ref = data_off + info["gate"]["offset"] + eid * gb
            u_ref = data_off + info["up"]["offset"] + eid * ub
            d_ref = data_off + info["down"]["offset"] + eid * db
            assert np.array_equal(cpu_mm[base : base + gb], s1_mm[g_ref : g_ref + gb])
            assert np.array_equal(cpu_mm[base + gb : base + gb + ub], s1_mm[u_ref : u_ref + ub])
            assert np.array_equal(cpu_mm[base + gb + ub : base + gb + ub + db], s1_mm[d_ref : d_ref + db])

    # 3. Verify experts_gpu.q4p (exact planar fields + literal scalar Q3_K scale check)
    gpu_path = out_dir / "experts_gpu.q4p"
    gpu_mm = np.memmap(gpu_path, dtype=np.uint8, mode="r")
    with open(gpu_path, "rb") as f:
        magic, ver, nl, ne, _ = struct.unpack(EXPERTS_GPU_HDR_PREFIX_FMT, f.read(struct.calcsize(EXPERTS_GPU_HDR_PREFIX_FMT)))
        assert (magic, ver, nl, ne) == (Q4P_MAGIC_EXPG, Q4P_VERSION, Q4_TOTAL_LAYERS, Q4_N_EXPERTS)
        gpu_descs = [struct.unpack(LAYER_EXP_GPU_FMT, f.read(LAYER_EXP_GPU_SIZE)) for _ in range(nl)]
    assert gpu_descs[-1][4] + Q4_N_EXPERTS * gpu_descs[-1][7] == gpu_path.stat().st_size

    qtypes_seen = set()
    for il in sample_layers:
        d = gpu_descs[il]
        lid, gqt, uqt, dqt = d[0:4]
        foff, gu_sb, dn_sb, sb = d[4:8]
        gu_offs, dn_offs = d[8:12], d[12:16]
        assert lid == il and (foff % Q4P_ALIGN) == 0 and (gu_sb % Q4P_ALIGN) == 0 and (dn_sb % Q4P_ALIGN) == 0
        qtypes_seen.update([gqt, dqt])

        info = layers[il]
        gu_rb = q4_ggml_row_bytes(gqt, Q4_N_EMBD)
        dn_rb = q4_ggml_row_bytes(dqt, Q4_INTER)
        for eid in (0, 128, 255):
            base = foff + eid * sb
            gu_slot = gpu_mm[base : base + gu_sb]
            dn_slot = gpu_mm[base + gu_sb : base + sb]
            g_off = data_off + info["gate"]["offset"] + eid * Q4_INTER * gu_rb
            u_off = data_off + info["up"]["offset"] + eid * Q4_INTER * gu_rb
            d_off = data_off + info["down"]["offset"] + eid * Q4_N_EMBD * dn_rb
            gu_raw = np.empty((2 * Q4_INTER, gu_rb), dtype=np.uint8)
            gu_raw[0::2] = s1_mm[g_off : g_off + Q4_INTER * gu_rb].reshape(Q4_INTER, gu_rb)
            gu_raw[1::2] = s1_mm[u_off : u_off + Q4_INTER * gu_rb].reshape(Q4_INTER, gu_rb)
            dn_raw = s1_mm[d_off : d_off + Q4_N_EMBD * dn_rb].reshape(Q4_N_EMBD, dn_rb)
            verify_slot(gu_slot, gu_raw, gqt, 2 * Q4_INTER, Q4_N_EMBD, gu_offs, f"L{il:02d} E{eid} GU")
            verify_slot(dn_slot, dn_raw, dqt, Q4_N_EMBD, Q4_INTER, dn_offs, f"L{il:02d} E{eid} DN")

    all_qtypes = {info[k]["qtype"] for info in layers for k in ("gate", "down")}
    assert qtypes_seen == all_qtypes, f"Missing qtypes in verification: {qtypes_seen}"
    dt = time.perf_counter() - t0
    print(f"[verify] ALL checks PASSED (dense 160/160 trunk hc_* Q8_0, CPU+GPU exact round-trip across {[QTYPE_NAMES[q] for q in sorted(qtypes_seen)]}, scalar Q3_K scale match) in {dt:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard1", default=DEFAULT_SHARD1)
    ap.add_argument("--shard2", default=DEFAULT_SHARD2)
    ap.add_argument("--tokenizer-src", default=DEFAULT_TOK_SRC)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Guard against accidentally writing large files to `/`
    st_out = os.stat(out_dir)
    st_root = os.stat("/")
    if st_out.st_dev == st_root.st_dev:
        raise RuntimeError(f"Refusing to write large pack to root filesystem: {out_dir}")

    print(f"sizeof check: TensorDesc={TENSOR_DESC_SIZE} DenseHeader={DENSE_HDR_SIZE} "
          f"LayerExpDescGPU={LAYER_EXP_GPU_SIZE} ExpertsGPUHeader={EXPERTS_GPU_HDR_SIZE} "
          f"LayerExpDescCPU={LAYER_EXP_CPU_SIZE} ExpertsCPUHeader={EXPERTS_CPU_HDR_SIZE}")

    t_all = time.perf_counter()
    s1 = parse_gguf(args.shard1)
    s2 = parse_gguf(args.shard2)
    layers = collect_expert_map(s1)
    print(f"Parsed shard1 ({len(s1['tensors'])} tensors, data_off={s1['data_off']}) and shard2 ({len(s2['tensors'])} tensors, data_off={s2['data_off']})")
    print("gate_qtype == up_qtype confirmed for all 41 layers.")

    if not args.verify_only:
        pack_dense(s1, s2, out_dir / "dense.q4p")
        s1_mm = np.memmap(s1["path"], dtype=np.uint8, mode="r")
        pack_experts_cpu(s1_mm, s1["data_off"], layers, out_dir / "experts_cpu.q4p")
        pack_experts_gpu(s1_mm, s1["data_off"], layers, out_dir / "experts_gpu.q4p")
        del s1_mm

        tok_dst = out_dir / "tokenizer"
        if args.tokenizer_src and Path(args.tokenizer_src).is_dir():
            if tok_dst.exists():
                shutil.rmtree(tok_dst)
            shutil.copytree(args.tokenizer_src, tok_dst)
            print(f"[tokenizer] copied from {args.tokenizer_src} -> {tok_dst}")

    verify_bundle(s1, s2, out_dir, layers)
    total_all = sum((out_dir / f).stat().st_size for f in ("dense.q4p", "experts_gpu.q4p", "experts_cpu.q4p"))
    print(f"DONE in {time.perf_counter() - t_all:.2f}s | total .q4p size = {total_all:,} B ({total_all/(1<<30):.3f} GiB)")


if __name__ == "__main__":
    main()

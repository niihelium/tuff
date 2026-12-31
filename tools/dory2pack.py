#!/usr/bin/env python3
"""Pack the Dory 2.0-4B BF16 safetensors checkpoint into one .d2p bundle (src/dory2_format.h)."""

import argparse
import glob
import os
import struct
import time

import numpy as np
import torch
from safetensors import safe_open

SRC = "/run/media/nii/pohjola/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"

F32, Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 0, 8, 12, 13, 14, 30  # ggml_type values
BLOCK = {F32: (1, 4), BF16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210)}
NAMES = {F32: "F32", BF16: "BF16", Q8_0: "Q8_0", Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K"}

MAGIC, VERSION, ALIGN = 0x50324459524F4454, 1, 128
HDR_FMT = "<QIIQQQ88x"
DESC_FMT = "<64sQQII4I"

H = 3072
D_FIRST_COND = 14  # recurrent and output layers carry loop_conditioning
ATTN = {5, 12, 19, 26, 33, 42}
LINEAR = {0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50}
ALWAYS_PROMOTED = (5, 6, 42)  # in_5, in_6, out_42
Q4_LIMIT = int(3.1 * 2**30)


def align_up(x):
    return (x + ALIGN - 1) & ~(ALIGN - 1)


def manifest(preset):
    """[(name, source_shape, qtype, host_only)] in payload order: GPU tensors first."""
    small = preset == "q4_mix"
    mat = Q4_K if small else Q8_0
    emb = Q6_K if small else Q8_0
    gpu, host = [], []

    def add(name, shape, qtype=F32, to=gpu):
        to.append((name, shape, F32 if len(shape) == 1 else qtype, to is host))

    def linear(name, n_out, n_in, qtype, to=gpu, bias=False):
        add(name + ".weight", (n_out, n_in), qtype, to)
        if bias:
            add(name + ".bias", (n_out,), F32, to)

    add("model.embed_tokens.weight", (131072, H), emb)
    for il in range(52):
        p = f"model.layers.{il}."
        add(p + "norm.weight", (H,))
        m = p + "mixer."
        if il in LINEAR:
            add(m + "norm.weight", (H,))
            for n, o in (("q_proj", 512), ("k_proj", 1536), ("v_proj", 9216), ("z_proj", H), ("out_proj", H)):
                linear(m + n, o, H, mat)
            linear(m + "a_proj", 96, H, Q8_0 if small else BF16)
            linear(m + "b_proj", 288, H, Q8_0 if small else BF16)
            add(m + "conv1d.weight", (11264, 1, 4))
            add(m + "A_log", (96,))
            add(m + "dt_bias", (96,))
        elif il in ATTN:
            for n, o in (("q_proj", H), ("k_proj", 1024), ("v_proj", 1024), ("o_proj", H)):
                linear(m + n, o, H, mat)
        else:
            linear(m + "up_proj", 12288, H, mat)
            linear(m + "down_proj", H, 12288, mat)
        if il >= D_FIRST_COND:
            c = p + "loop_conditioning."
            linear(c + "down_proj", 256, H, Q8_0)
            linear(c + "up_proj", H, 256, Q8_0)
            for n, o in (("gamma_head", H), ("beta_head", H), ("gate_head", H), ("adapter_gate", 256)):
                linear(c + n, o, 256, BF16, host, bias=True)
    add("model.norm_f.weight", (H,))
    add("model.state_update.base_alpha_raw", (H,))
    linear("model.state_update.proj", H, H, Q8_0, bias=True)
    add("model.loop_seam.entry_norm.weight", (H,))
    for n in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
        linear("model.loop_seam." + n, H, 256, BF16, host, bias=True)
    linear("model.loop_conditioner.mlp.0", 256, 512, BF16, host, bias=True)
    linear("model.loop_conditioner.mlp.2", 256, 256, BF16, host, bias=True)
    add("lm_head.weight", (131072, H), emb)
    return gpu + host


def nearest(v):
    return torch.round(v)  # half-to-even, as ggml's nearest_int


def fit_sub(x, w, nmax):
    """Weighted (scale, min) search over 32-element sub-blocks [M, 32] (ggml's make_qkx3_quants).
    Returns levels, scale, -min."""
    lo, hi = x.amin(1, keepdim=True).clamp(max=0), x.amax(1, keepdim=True)
    live = hi > lo
    sum_w, sum_x = w.sum(1, keepdim=True), (w * x).sum(1, keepdim=True)
    levels = torch.where(live, nearest(nmax / (hi - lo) * (x - lo)).nan_to_num().clamp(0, nmax), 0.0)
    scale = torch.where(live, (hi - lo) / nmax, 0.0)
    best = (w * (scale * levels + lo - x) ** 2).sum(1, keepdim=True)
    for step in range(37):
        v = (-0.9 + 0.05 * step + nmax) / (hi - lo) * (x - lo)
        trial = torch.where(v > 0, nearest(v.clamp(max=nmax)), 0.0)
        wl = w * trial
        sum_l, sum_l2, sum_xl = wl.sum(1, keepdim=True), (wl * trial).sum(1, keepdim=True), (wl * x).sum(1, keepdim=True)
        det = sum_w * sum_l2 - sum_l * sum_l
        s = (sum_w * sum_xl - sum_x * sum_l) / det
        m = (sum_l2 * sum_x - sum_l * sum_xl) / det
        positive = m > 0
        s = torch.where(positive, sum_xl / sum_l2, s)
        m = torch.where(positive, 0.0, m)
        err = (w * (s * trial + m - x) ** 2).sum(1, keepdim=True)
        better = live & (det > 0) & (err < best)
        levels = torch.where(better, trial, levels)
        best, scale, lo = torch.where(better, err, best), torch.where(better, s, scale), torch.where(better, m, lo)
    return levels, scale[:, 0], -lo[:, 0]


def fit_super(x, w):
    """6-bit quantization of the 8 sub-block scales or mins [N, 8] (ggml's make_qp_quants, nmax 63)."""
    x, w = x.double(), w.double()
    top = x.amax(1, keepdim=True).clamp(min=0)
    live = top >= 1e-15
    iscale = torch.where(live, 63 / top, 0.0)
    best = (w * (x - nearest(iscale * x) / iscale) ** 2).sum(1, keepdim=True)
    for step in (-4, -3, -2, -1, 1, 2, 3, 4):
        cand = (0.1 * step + 63) / top
        err = (w * (x - nearest(cand * x).clamp(max=63) / cand) ** 2).sum(1, keepdim=True)
        better = live & (err < best)
        best, iscale = torch.where(better, err, best), torch.where(better, cand, iscale)
    levels = torch.where(live, nearest(iscale * x).clamp(0, 63), 0.0)
    sumlx, suml2 = (w * x * levels).sum(1), (w * levels * levels).sum(1)
    for _ in range(5):
        for i in range(8):
            wi, xi, li = w[:, i], x[:, i], levels[:, i].clone()
            slx, sl2 = sumlx - wi * xi * li, suml2 - wi * li * li
            ok = (slx > 0) & (sl2 > 0)
            new = torch.where(ok, nearest(xi * sl2 / slx).clamp(0, 63), li)
            slx, sl2 = slx + wi * xi * new, sl2 + wi * new * new
            take = ok & (new != li) & (slx * slx * suml2 > sumlx * sumlx * sl2)
            levels[:, i] = torch.where(take, new, li)
            sumlx, suml2 = torch.where(take, slx, sumlx), torch.where(take, sl2, suml2)
    scale = torch.where(suml2 > 0, sumlx / suml2, 0.0)
    return levels.to(torch.int32), scale.float()


def bytes_of(t):
    return t.contiguous().view(torch.uint8).reshape(len(t), -1)


def quant_q45(x, w, nmax):
    """x [N, 256], w [N, 256] importance or None -> Q4_K (nmax 15) or Q5_K (nmax 31) blocks."""
    n = len(x)
    sigma2 = 2 * (x * x).mean(1, keepdim=True)
    weights = sigma2.sqrt() + x.abs() if w is None else w * (sigma2 + x * x).sqrt()
    xs, ws = x.reshape(-1, 32), weights.reshape(-1, 32)
    levels, scales, mins = fit_sub(xs, ws, nmax)
    sw = ws.sum(1).reshape(n, 8)
    ls, d = fit_super(scales.reshape(n, 8), sw)
    lm, dmin = fit_super(mins.reshape(n, 8), sw)
    d, dmin = d.half()[:, None], dmin.half()[:, None]
    step = (d.float() * ls).reshape(-1, 1)
    offset = (dmin.float() * lm).reshape(-1, 1)
    levels = torch.where(step != 0, nearest((xs + offset) / step).nan_to_num().clamp(0, nmax), levels)
    levels = levels.to(torch.int32).reshape(n, 4, 2, 32)
    packed = torch.cat([ls[:, :4] | (ls[:, 4:] >> 4) << 6, lm[:, :4] | (lm[:, 4:] >> 4) << 6,
                        (ls[:, 4:] & 15) | (lm[:, 4:] & 15) << 4], 1).to(torch.uint8)
    parts = [bytes_of(d), bytes_of(dmin), packed]
    if nmax == 31:
        high = levels >> 4
        bits = 2 * torch.arange(4, device=x.device).reshape(1, 4, 1)
        parts.append(((high[:, :, 0] << bits) | (high[:, :, 1] << (bits + 1))).sum(1).to(torch.uint8))
    low = levels & 15
    parts.append((low[:, :, 0] | low[:, :, 1] << 4).reshape(n, 128).to(torch.uint8))
    return torch.cat(parts, 1)


def quant_q6(x, w):
    """x [N, 256] -> Q6_K blocks (ggml's quantize_row_q6_K_impl / _ref when w is None)."""
    n = len(x)
    xs = x.reshape(-1, 16)
    ws = xs * xs if w is None else w.reshape(-1, 16)
    top = xs.gather(1, xs.abs().argmax(1, keepdim=True))
    live = top.abs() >= 1e-15
    iscale = -32 / top

    def fit(iscale):
        lv = nearest(iscale * xs).nan_to_num().clamp(-32, 31)
        wl = ws * lv
        return lv, (wl * xs).sum(1, keepdim=True), (wl * lv).sum(1, keepdim=True)

    levels, sumlx, suml2 = fit(iscale)
    scale = torch.where(suml2 != 0, sumlx / suml2, 0.0)
    best = scale * sumlx
    for step in [s for s in range(-9, 10) if s]:
        lv, sumlx, suml2 = fit(-(32 + 0.1 * step) / top)
        better = live & (suml2 > 0) & (sumlx * sumlx > best * suml2)
        levels = torch.where(better, lv, levels)
        cand = sumlx / suml2
        scale, best = torch.where(better, cand, scale), torch.where(better, cand * sumlx, best)
    levels = torch.where(live, levels + 32, 0.0)
    scales = torch.where(live, scale, 0.0).reshape(n, 16)
    big = scales.gather(1, scales.abs().argmax(1, keepdim=True))
    used = big.abs() >= 1e-15
    d = torch.where(used, big / -128, 0.0).half()
    sc = torch.where(used, nearest(-128 / big * scales).clamp(-128, 127), 0.0)
    step = (d.float() * sc).reshape(-1, 1)
    levels = torch.where(step != 0, nearest(xs / step).nan_to_num().clamp(-32, 31) + 32, levels)
    lv = torch.where(used, levels.reshape(n, 256), 0.0).to(torch.int32).reshape(n, 2, 4, 32)
    ql = ((lv[:, :, :2] & 15) | (lv[:, :, 2:] & 15) << 4).reshape(n, 128)
    shift = 2 * torch.arange(4, device=x.device).reshape(1, 1, 4, 1)
    qh = ((lv >> 4) << shift).sum(2).reshape(n, 64)
    return torch.cat([ql.to(torch.uint8), qh.to(torch.uint8), bytes_of(sc.to(torch.int8)), bytes_of(d)], 1)


def quant_q8(x):
    amax = x.abs().amax(1, keepdim=True)
    d = amax / 127
    v = x * torch.where(d != 0, 1 / d, 0.0)
    q = torch.trunc(v + torch.copysign(torch.full_like(v, 0.5), v))  # roundf
    return torch.cat([bytes_of(d.half()), bytes_of(q.to(torch.int8))], 1)


def quantize(qtype, x, w=None):
    """x: F32 [rows, n]; w: importance [n] or None. Returns ggml blocks, uint8 [rows, row_bytes]."""
    rows, n = x.shape
    block, _ = BLOCK[qtype]
    assert n % block == 0, (qtype, n)
    flat = x.reshape(-1, block)
    if w is not None:
        w = w.reshape(-1, block).repeat(rows, 1)
    out = []
    for i in range(0, len(flat), 1 << 14):
        xb, wb = flat[i:i + (1 << 14)], None if w is None else w[i:i + (1 << 14)]
        if qtype == Q8_0:
            out.append(quant_q8(xb))
        elif qtype == Q6_K:
            out.append(quant_q6(xb, wb))
        else:
            out.append(quant_q45(xb, wb, {Q4_K: 15, Q5_K: 31}[qtype]))
    return torch.cat(out).reshape(rows, -1)


def dequantize(qtype, raw):
    """uint8 [..., blocks * block_bytes] -> F32 [..., blocks * block]."""
    lead = raw.shape[:-1]
    b = raw.reshape(-1, BLOCK[qtype][1])
    n = len(b)

    def half(at):
        return b[:, at:at + 2].contiguous().view(torch.float16).float()

    if qtype == Q8_0:
        y = half(0) * b[:, 2:].contiguous().view(torch.int8)
    elif qtype == Q6_K:
        ql, qh = b[:, :128].reshape(n, 2, 2, 32).int(), b[:, 128:192].reshape(n, 2, 1, 32).int()
        low = torch.cat([ql & 15, ql >> 4], 2)
        shift = 2 * torch.arange(4, device=b.device).reshape(1, 1, 4, 1)
        q = (low | ((qh >> shift) & 3) << 4).reshape(n, 16, 16) - 32
        sc = b[:, 192:208].contiguous().view(torch.int8).float()
        y = (half(208) * sc)[:, :, None] * q
    else:
        s = b[:, 4:16].int()
        sc = torch.cat([s[:, :4] & 63, (s[:, 8:] & 15) | (s[:, :4] >> 6) << 4], 1)
        mn = torch.cat([s[:, 4:8] & 63, (s[:, 8:] >> 4) | (s[:, 4:8] >> 6) << 4], 1)
        qs = b[:, -128:].reshape(n, 4, 32).int()
        q = torch.stack([qs & 15, qs >> 4], 2)
        if qtype == Q5_K:
            qh = b[:, 16:48].int().reshape(n, 1, 32)
            bit = torch.arange(8, device=b.device).reshape(1, 8, 1)
            q = q + (((qh >> bit) & 1) << 4).reshape(n, 4, 2, 32)
        y = (half(0) * sc)[:, :, None] * q.reshape(n, 8, 32) - (half(2) * mn)[:, :, None]
    return y.reshape(*lead, -1)


class Source:
    """BF16 safetensors checkpoint; every read reopens the shard so resident source pages stay bounded."""

    def __init__(self, src):
        self.where = {}
        for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
            with safe_open(path, framework="pt") as f:
                for k in f.keys():
                    if k in self.where:
                        raise SystemExit(f"duplicate tensor {k}")
                    sl = f.get_slice(k)
                    self.where[k] = (path, tuple(sl.get_shape()), sl.get_dtype())

    def chunks(self, name):
        shape = self.where[name][1]
        step = max(1, (4 << 20) // (shape[-1] * (shape[1] if len(shape) == 3 else 1)))
        with safe_open(self.where[name][0], framework="pt") as f:
            sl = f.get_slice(name)
            for r in range(0, shape[0], step):
                yield sl[r:r + step]


def quantize_tensor(source, name, qtype, imp, device):
    return [quantize(qtype, x.to(device).float(), imp).cpu() for x in source.chunks(name)]


def layout(tensors):
    """(descriptors, data_offset, total, gpu_bytes)"""
    data_offset = align_up(struct.calcsize(HDR_FMT) + len(tensors) * struct.calcsize(DESC_FMT))
    descs, cursor, gpu_bytes = [], 0, 0
    for name, shape, qtype, host_only in tensors:
        ndims = 1 if len(shape) == 1 else 2
        n_in = shape[-1]
        n_out = shape[0] if ndims == 2 else 1
        block, size = BLOCK[qtype]
        nbytes = n_in // block * size * n_out
        dims = (n_in, n_out, 0, 0) if ndims == 2 else (n_in, 0, 0, 0)
        assert len(name) < 64, name
        descs.append(struct.pack(DESC_FMT, name.encode(), cursor, nbytes, qtype, ndims, *dims))
        cursor = align_up(cursor + nbytes)
        if not host_only:
            gpu_bytes = cursor
    return descs, data_offset, data_offset + cursor, gpu_bytes


def layer_of(name):
    return int(name.split(".")[2]) if name.startswith("model.layers.") else -1


def choose_types(source, tensors, stats, device):
    """Rank trunk matrices by K=4 sensitivity and promote the top quartile (+ ALWAYS_PROMOTED) to Q5_K/Q6_K.
    Returns (tensors with final types, {name: Q4_K blocks} of the matrices that stay Q4_K)."""
    tokens = int(stats["tokens"])
    trunk = [t[0] for t in tensors if t[2] == Q4_K]
    sens, cached, t0 = {}, {}, time.time()
    for name in trunk:
        imp = torch.from_numpy(stats["imp/" + name]).to(device)
        err, blocks = 0.0, []
        for x in source.chunks(name):
            x = x.to(device).float()
            q = quantize(Q4_K, x, imp)
            err += float(((dequantize(Q4_K, q) - x) ** 2 @ imp).double().sum())
            blocks.append(q.cpu())
        executions = int(stats["count/" + name]) / tokens
        sens[name] = executions * err / float(stats["energy/" + name])
        cached[name] = blocks
    print(f"sensitivity of {len(trunk)} trunk matrices: {time.time() - t0:.0f}s", flush=True)

    ranked = sorted(trunk, key=sens.get, reverse=True)
    top = set(ranked[:round(len(ranked) / 4)])
    promoted = [n for n in ranked if n in top or layer_of(n) in ALWAYS_PROMOTED]
    types = {n: Q5_K for n in promoted}

    def with_types():
        return [(n, s, types.get(n, q), h) for n, s, q, h in tensors]

    if layout(with_types())[2] > Q4_LIMIT:
        raise SystemExit("q4_mix exceeds 3.1 GiB even with Q5_K promotions")
    for name in promoted:
        types[name] = Q6_K
        if layout(with_types())[2] > Q4_LIMIT:
            types[name] = Q5_K
    print(f"{'rank':>4} {'matrix':52} {'sensitivity':>11} {'type':5} why")
    for i, n in enumerate(ranked):
        why = " ".join(w for w, on in (("top-quartile", n in top), ("fixed-layer", layer_of(n) in ALWAYS_PROMOTED)) if on)
        print(f"{i:4d} {n:52} {sens[n]:11.3e} {NAMES[types.get(n, Q4_K)]:5} {why}")
    return with_types(), {n: b for n, b in cached.items() if n not in types}


def pack(src, preset, out, imatrix, device):
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    if preset == "q4_mix" and not imatrix:
        raise SystemExit("q4_mix needs --imatrix (tools/dory2_imatrix.py)")
    source = Source(src)
    tensors = manifest(preset)
    names = [t[0] for t in tensors]
    assert len(set(names)) == len(names)
    missing, unmapped = sorted(set(names) - set(source.where)), sorted(set(source.where) - set(names))
    if missing or unmapped:
        raise SystemExit(f"missing: {missing}\nunmapped: {unmapped}")
    for name, shape, _, _ in tensors:
        got = source.where[name][1:]
        if got != (shape, "BF16"):
            raise SystemExit(f"{name}: {got}, expected BF16 {shape}")

    stats, cached, t0 = {}, {}, time.time()
    if preset == "q4_mix":
        with np.load(imatrix) as f:
            stats = dict(f)
        want = [n for n, s, q, _ in tensors if q in (Q8_0, Q4_K) or n == "lm_head.weight"]
        for name in want:
            imp = stats.get("imp/" + name)
            if imp is None or imp.shape != (source.where[name][1][-1],) or not (np.isfinite(imp).all() and imp.sum() > 0):
                raise SystemExit(f"{imatrix}: missing or invalid importance for {name}")
        tensors, cached = choose_types(source, tensors, stats, device)

    descs, data_offset, total, gpu_bytes = layout(tensors)
    tmp = out + ".tmp"
    fout = open(tmp, "xb")
    try:
        with fout:
            fout.write(struct.pack(HDR_FMT, MAGIC, VERSION, len(tensors), data_offset, total, gpu_bytes))
            fout.write(b"".join(descs))
            for i, (name, shape, qtype, _) in enumerate(tensors):
                offset, nbytes = struct.unpack_from("<QQ", descs[i], 64)
                fout.write(bytes(data_offset + offset - fout.tell()))
                if qtype == BF16:
                    for x in source.chunks(name):
                        fout.write(x.contiguous().view(torch.int16).numpy())
                elif qtype == F32:
                    for x in source.chunks(name):
                        fout.write(x.float().contiguous().numpy())
                else:
                    blocks = cached.pop(name, None)
                    if blocks is None:
                        imp = stats.get("imp/" + name) if qtype != Q8_0 else None
                        imp = None if imp is None else torch.from_numpy(imp).to(device)
                        blocks = quantize_tensor(source, name, qtype, imp, device)
                    for b in blocks:
                        fout.write(b.numpy())
                assert fout.tell() == data_offset + offset + nbytes, name
                if i % 50 == 0:
                    print(f"  {i}/{len(tensors)} {time.time() - t0:.0f}s", flush=True)
            fout.write(bytes(total - fout.tell()))
            fout.flush()
            os.fsync(fout.fileno())
        if os.path.exists(out):
            raise SystemExit(f"refusing to overwrite {out}")
        os.rename(tmp, out)
    except BaseException:
        os.unlink(tmp)
        raise
    counts = {}
    for t in tensors:
        counts[NAMES[t[2]]] = counts.get(NAMES[t[2]], 0) + 1
    print(f"tensors per type: {counts}")
    print(f"{out}: {len(tensors)} tensors, total {total:,} B ({total / 2**30:.3f} GiB), "
          f"gpu {gpu_bytes:,} B ({gpu_bytes / 2**30:.3f} GiB), {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--preset", choices=["q8_mix", "q4_mix"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imatrix", help="npz from tools/dory2_imatrix.py; required for q4_mix")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    pack(a.src, a.preset, a.out, a.imatrix, a.device)

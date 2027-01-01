#!/usr/bin/env python3
"""DFlash-2 drafter against a numpy version of Strata's reference (tools/dflash2/dflash2_ref.py).

    cmake --build build -j && python3 tests/test_dflash2.py DF2P_PACK TUFF_PACK_DIR [DRAFT_VOCAB]
"""
import glob, os, subprocess, sys, tempfile
import numpy as np

H, L, NH, NKV, HD, I, WIN, TOPK = 2048, 5, 16, 2, 128, 6144, 2048, 16


def q4_0(raw, rows, cols):
    b = raw.reshape(rows, cols // 32, 18)
    d = b[..., :2].copy().view(np.float16).astype(np.float32)
    q = np.concatenate([b[..., 2:] & 15, b[..., 2:] >> 4], -1).astype(np.float32) - 8
    return (q * d).reshape(rows, cols)


def q6_k(raw, rows):
    b = raw.reshape(-1, 210)
    ql, qh = b[:, :128].reshape(-1, 2, 2, 32), b[:, 128:192].reshape(-1, 2, 32)
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = b[:, 208:].copy().view(np.float16).astype(np.float32)
    q = np.empty((len(b), 2, 4, 32), np.float32)
    for k in range(4):
        q[:, :, k] = (((ql[:, :, k & 1] >> (4 * (k >> 1))) & 15) | (((qh >> (2 * k)) & 3) << 4)).astype(np.float32) - 32
    return (q.reshape(-1, 16, 16) * sc[..., None] * d[..., None]).reshape(rows, H)


def fq(x):  # the int8 activation format
    b = x.reshape(*x.shape[:-1], -1, 32)
    d = np.abs(b).max(-1, keepdims=True) / 127
    return (np.rint(b / np.where(d == 0, 1, d)) * d).astype(np.float32).reshape(x.shape)


def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def rope(x, pos):  # x [n, heads, HD]
    a = pos[:, None].astype(np.float64) * 1e7 ** (-np.arange(0, HD, 2) / HD)
    c, s = np.cos(a)[:, None].astype(np.float32), np.sin(a)[:, None].astype(np.float32)
    p, q = x[..., :64], x[..., 64:]
    return np.concatenate([p * c - q * s, q * c + p * s], -1)


class Ref:
    def __init__(self, pack):
        raw = np.fromfile(pack, np.uint8)
        n = int(raw[8:12].view(np.uint32)[0])
        self.w = {}
        for line in raw[12:12 + n].tobytes().decode().split("\n"):
            t = line.split()
            if t[:1] != ["t"]:
                continue
            r, c, off, size = map(int, t[3:])
            d = raw[12 + n + off:12 + n + off + size]
            self.w[t[1]] = (d, r, c) if "codebook" in t[1] else q4_0(d, r, c) if t[2] == "q4_0" else d.view(np.float32).reshape(r, c)
        self.w = {k: v[:, 0] if isinstance(v, np.ndarray) and v.shape[1] == 1 else v for k, v in self.w.items()}

    def mul(self, x, name):
        return fq(x) @ self.w[name + ".weight"].T

    def context(self, updates):
        w, kv = self.w, {}
        for pos0, feats in updates:
            h = rms(self.mul(feats, "fc"), w["hidden_norm.weight"])
            pos = np.arange(pos0, pos0 + len(h))
            for l in range(L):
                p = "layers.%d.self_attn." % l
                k = rope(rms(self.mul(h, p + "k_proj").reshape(-1, NKV, HD), w[p + "k_norm.weight"]), pos)
                v = self.mul(h, p + "v_proj").reshape(-1, NKV, HD)
                for i, q in enumerate(pos):
                    kv[l, q] = bf16(k[i]), bf16(v[i])
        return kv

    def conv(self, x, dyn, base):
        prev = np.vstack([np.zeros((1, H), np.float32), x[:-1]])
        return (base[0] + dyn[:, 0].repeat(16, -1)) * x + (base[1] + dyn[:, 1].repeat(16, -1)) * prev

    def draft(self, kv, s, anchor, emb, head, vocab):
        w, h, pos = self.w, emb.copy(), np.arange(s, s + 8)
        lo = max(0, s - WIN + 1)
        kpos = np.arange(lo, s + 8)
        vis = (pos[:, None] - kpos < WIN) & ((kpos < s) | (kpos <= pos[:, None]))
        for l in range(L):
            p = "layers.%d." % l
            x = rms(h, w[p + "input_layernorm.weight"])
            dyn, base = self.mul(x, p + "attention_conv.kernel_projection").reshape(8, 2, 2, -1), w[p + "attention_conv.base_kernel"].reshape(2, 2, H)
            x, a = self.conv(x, dyn[:, 0], base[0]), p + "self_attn."
            q = rope(rms(self.mul(x, a + "q_proj").reshape(8, NH, HD), w[a + "q_norm.weight"]), pos)
            k = rope(rms(self.mul(x, a + "k_proj").reshape(8, NKV, HD), w[a + "k_norm.weight"]), pos)
            v = self.mul(x, a + "v_proj").reshape(8, NKV, HD)
            K = np.concatenate([np.array([kv[l, i][0] for i in range(lo, s)]).reshape(-1, NKV, HD), k]).repeat(NH // NKV, 1)
            V = np.concatenate([np.array([kv[l, i][1] for i in range(lo, s)]).reshape(-1, NKV, HD), v]).repeat(NH // NKV, 1)
            sc = np.where(vis[None], np.einsum("bhd,khd->hbk", q, K) / HD ** 0.5, -np.inf)
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            o = np.einsum("hbk,khd->bhd", sc / sc.sum(-1, keepdims=True), V).astype(np.float32).reshape(8, -1)
            h = h + self.conv(self.mul(o, a + "o_proj"), dyn[:, 1], base[1])
            x = rms(h, w[p + "post_attention_layernorm.weight"])
            dyn, base = self.mul(x, p + "mlp_conv.kernel_projection").reshape(8, 2, 2, -1), w[p + "mlp_conv.base_kernel"].reshape(2, 2, H)
            x = self.conv(x, dyn[:, 0], base[0])
            g = self.mul(x, p + "mlp.gate_proj")
            m = self.mul(g / (1 + np.exp(-np.maximum(g, -80))) * self.mul(x, p + "mlp.up_proj"), p + "mlp.down_proj")
            h = h + self.conv(m, dyn[:, 1], base[1])
        fn = rms(h, w["norm.weight"])
        logits = fq(fn[1:]) @ head.T
        hp = self.mul(fn[1:], "candidate_selector.hidden_projection")
        code = lambda n, t: q4_0(w["candidate_selector.%s_codebook" % n][0].reshape(-1, 144)[t], len(t), 256)
        prev, toks, probs = anchor, [], []  # probs: per step {candidate: probability}
        for i in range(7):
            top = np.argsort(-logits[i], kind="stable")[:TOPK]
            cand = top if vocab is None else vocab[top]
            sc = logits[i][top] + code("successor", cand) @ (code("predecessor", np.array([prev]))[0] * hp[i])
            j = int(sc.argmax())
            e = np.exp(sc - sc[j])
            probs.append(dict(zip(cand.tolist(), (e / e.sum()).tolist())))
            prev = int(cand[j])
            toks.append(prev)
        return fn, toks, probs


def refuses_bad_packs(exe, pack, tuff, tmp):  # same size as the real pack, zero data: the index must be refused before any tensor is read
    with open(pack, "rb") as f:
        head = f.read(12)
        index = f.read(int(np.frombuffer(head, np.uint32)[2]))
    bad, ok = tmp + "/bad.pack", True
    for old, new, want in ((b"cfg block 8\n", b"cfg block 8x\n", "cfg block"), (b"cfg block 8\n", b"cfg block 8 9\n", "unknown index line"),
                           (b"cfg block 8\n", b"cfg block 8\ncfg causal 0\n", "causal"), (b" 11796480 8192\n", b" 11796480 8192 7\n", "unknown index line"),
                           (b"t norm.weight f32 2048 1 ", b"t norm.weight f32 4294967296 4294967296 ", "bad shape"),
                           (b" 11796480 8192\n", b" 999999999999 8192\n", "outside the file")):
        assert index.count(old) == 1, old
        with open(bad, "wb") as f:
            f.write(head + index.replace(old, new)[:len(index)])
            f.truncate(os.path.getsize(pack))
        r = subprocess.run([exe, bad, tuff, tmp], capture_output=True, text=True)
        good = r.returncode != 0 and want in r.stderr
        ok &= good
        print("bad pack (%s): %s" % (want, "refused" if good else "FAIL rc=%d %s" % (r.returncode, r.stderr[-200:])))
    return ok


def main():
    pack, tuff, vocab = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
    with tempfile.TemporaryDirectory() as tmp:
        exe = tmp + "/dump"
        subprocess.run(["g++", "-std=gnu++20", "-O2", "-Isrc", "tests/test_dflash2_dump.cpp", "build/libtuff_core.a",
                        "-lcudart", "-lcuda", "-lpthread", "-o", exe], check=True)
        subprocess.run([exe, pack, tuff, tmp, vocab], check=True)
        load = lambda n, t=np.float32: np.fromfile(tmp + "/" + n, t)
        raw = np.memmap(tuff + "/dense.q4p", np.uint8, "r")
        desc = raw[:1 << 20].tobytes()
        at = desc.index(b"\0output.weight\0") + 1  # not blk.N.attn_output.weight
        off, size = np.frombuffer(desc[at + 64:at + 80], np.uint64)
        base = int(np.frombuffer(desc[16:24], np.uint64)[0])
        rows = raw[base + int(off):][:int(size)].reshape(-1, 1680)
        ids = np.fromfile(vocab, np.int32) if vocab else None
        rows = rows[ids] if vocab else rows[:96000]
        head = q6_k(rows, len(rows))
        emb = np.vstack([load("anchor")] + [load("mask")] * 7)
        ref, ok = Ref(pack), True
        for case in ("short", "wrap", "rewind"):
            ups, s = [], 0
            for f in sorted(glob.glob(tmp + "/" + case + ".ctx*")):
                pos0 = int(f.rsplit(".", 1)[1])
                ups.append((pos0, np.fromfile(f, np.float32).reshape(-1, 5 * H)))
                s = pos0 + len(ups[-1][1])
            fn, toks, probs = ref.draft(ref.context(ups), s, 1234, emb, head, ids)
            got = load(case + ".fn").reshape(8, H)
            err = float(np.sqrt(((got - fn) ** 2).mean() / (fn ** 2).mean()))
            # Int8 codes flip on the last float bit: a 1e-5 change of the input moves this reference by 1.5-1.9% on the same data.
            # So rows get 2%, and on a near tie the GPU may pick the other token; later steps then have another prefix.
            n, gap = 0, 0.0
            for t, p, want, q in zip(load(case + ".tok", np.int32).tolist(), load(case + ".prob").tolist(), toks, probs):
                gap = max(gap, abs(p - q[want]), q[want] - q.get(t, 0.0))
                if t != want:
                    break
                n += 1
            good = err < 2e-2 and gap < 5e-2
            ok &= good
            print("%-7s rows rel. error %.2e, first %d of 7 tokens equal, max prob gap %.1e: %s" % (case, err, n, gap, "ok" if good else "FAIL"))
        ok &= refuses_bad_packs(exe, pack, tuff, tmp)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
